<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Experimental top-down decorrelation

This experiment rewrites supported correlated subqueries into ordinary DataFusion
plans. The option defaults to `false`. Enable it for queries planned in the current
session with `SET datafusion.optimizer.enable_top_down_decorrelation = true`.
The experiment runs during analysis, after type coercion and before the logical
optimizer. If the rewrite encounters a shape it cannot safely handle, it can
return a `top-down decorrelation` planning error. Setting
`datafusion.optimizer.skip_failed_rules` does not suppress an analyzer error.

## Try a nested EXISTS

From this checkout, open a fresh SQL session with
`cargo run -p datafusion-cli --bin datafusion-cli` and run the SQL below.

```sql
SET datafusion.optimizer.enable_top_down_decorrelation = true;

CREATE TABLE outer_rows(g INT, cohort INT) AS
VALUES (1, 10), (1, 10), (2, 10), (3, 20), (NULL, 20), (4, 30);

CREATE TABLE parent_rows(p INT, cohort INT) AS
VALUES (101, 10), (202, 20), (303, 30);

CREATE TABLE leaf_rows(p INT, g INT) AS
VALUES (101, 1), (202, NULL), (303, 2);

SELECT o.g, o.cohort
FROM outer_rows o
WHERE EXISTS (
    SELECT 1
    FROM parent_rows m
    WHERE m.cohort = o.cohort
      AND EXISTS (
          SELECT 1
          FROM leaf_rows i
          WHERE i.p = m.p AND i.g IS NOT DISTINCT FROM o.g
      )
)
ORDER BY o.g NULLS LAST, o.cohort;
```

The result bag contains two copies of `(1, 10)` matched through parent `101`
and one `(NULL, 20)` matched through parent `202`. Replacing
`i.g IS NOT DISTINCT FROM o.g` with `i.g = o.g` drops the NULL row. SQL
equality evaluates to UNKNOWN for the two NULLs, so the leaf filter rejects
the match.

Prefix the same `SELECT` with `EXPLAIN VERBOSE`.

- **Analyzer output.** `logical_plan after decorrelate_subqueries` shows the
  rewrite before the logical optimizer runs. Both subqueries are represented by
  joins, and their outer references are ordinary column references.
- **Shared inputs and distinct tuples.** A `MaterializedCte` and its scans let
  the domain and the final join read the same outer rows. The domain projects the
  hidden binding columns and deduplicates them. Look for `Distinct` at the
  analyzer stage and a grouping aggregate in the optimized plan.
- **Reattachment.** A mark join records whether each outer occurrence has
  a match. The physical hash joins that reattach the two existence results
  use `NullsEqual: true`. The final projection returns only `g` and `cohort`.

While the option is enabled, this query fails with
`top-down decorrelation of a volatile EXISTS subquery`.

```sql
SELECT o.g
FROM outer_rows o
WHERE EXISTS (
    SELECT 1
    FROM leaf_rows i
    WHERE i.g = o.g AND random() > 0.5
);
```

## How the rewrite preserves correlation

A **binding** identifies an outer column by its resolved scope and field position,
with the analyzed type. The lowerer walks the analyzed query, including subqueries
inside expressions, and records parent and ancestor bindings before rewriting.
The innermost query above needs both the parent's `m.p` and the grandparent's
`o.g`.

A **domain** contains the evaluation keys and captured values needed by a
dependent subquery. Its rows come from the rewritten left input of the
dependent join, where local and ancestor values occur together. The rewrite
carries hidden keys through dependent operators, then uses them to attach
results to the original outer rows.

When captured values are safe to share, one evaluation key represents each
distinct binding tuple. Reattachment still returns a result for each original
row, including duplicates. If the captured value or the number of evaluations
can affect the result, a hidden occurrence key can give each outer row its own
evaluation.

Binding identity treats two NULL values as equal so a result can reconnect to
the row that supplied its NULL binding. Predicates in the query keep their SQL
three-valued logic. When the pass can prove that a simple correlated selection
can use an ordinary equijoin, the SQL equality keys do not match NULLs and the
plan can bypass domain construction. Aggregation and slices can still need a
domain.

A nullable membership mark can also bypass the domain. Its value key compares
the probe with the subquery value. The remaining keys restrict the scope of that
comparison, so a NULL produces UNKNOWN only within matching correlation keys.
If the same key pair would serve both purposes, the nullable mark uses the
domain path.

The two-phase approach follows Thomas Neumann's _Improving Unnesting of Complex
Queries_ and DuckDB's 2025 planner rewrite.
[Neumann, BTW 2025](https://15799.courses.cs.cmu.edu/spring2025/papers/11-unnesting/neumann-btw2025.pdf), [DuckDB #17294](https://github.com/duckdb/duckdb/pull/17294)

## Evaluate a subquery only where it is needed

Keep the option enabled from [the nested EXISTS example](#try-a-nested-exists).
For a supported `CASE`, the rewrite selects the outer rows that reach each arm
before collecting their bindings.

```sql
SELECT o.id,
       CASE WHEN o.needed THEN (
           SELECT i.label
           FROM (VALUES (1, 'first'), (2, 'second'), (2, 'another')) i(k, label)
           WHERE i.k = o.k
       ) END AS label
FROM (VALUES (1, 1, true), (2, 2, false), (3, 3, true)) o(id, k, needed)
ORDER BY o.id;
```

The result is `(1, 'first')`, `(2, NULL)`, and `(3, NULL)`. Row 2 skips the
subquery. Row 3 evaluates it over an empty result. Add `OR o.id = 2` to the
`WHEN` condition and the demanded subquery for row 2 raises
`Scalar subquery returned more than one row`.

The binding match can also protect a fallible inner expression. Here the
`CASE` selects row 1, then the inner equality limits the rows that reach the
cast.

```sql
SELECT o.id,
       CASE WHEN o.validate THEN EXISTS (
           SELECT 1
           FROM (VALUES (1, '12'), (2, 'invalid')) i(k, raw_value)
           WHERE i.k = o.id AND CAST(i.raw_value AS INT) > 0
       ) ELSE false END AS valid
FROM (VALUES (1, true), (2, false)) o(id, validate)
ORDER BY o.id;
```

The result is `(1, true)` and `(2, false)`. Set row 2's guard to `true` and
the query raises `Cannot cast string 'invalid' to value of Int32 type`.
This rewrite looks for the binding match among the leading conjuncts that
can run without error. The written order in this example puts the match
before the fallible cast, so the rewrite can evaluate the cast on matched
rows only.

The guarded path also supports multiple `CASE` arms and simple `CASE`.
Only `TRUE` selects a searched arm. In supported Boolean expressions,
`AND` skips its right subquery after `FALSE` and `OR` skips it after `TRUE`.
A NULL left operand can still require the right operand.

## Compare float keys and capture float values

A direct join can use the native analyzed comparison for supported identical
types. With `DOUBLE` keys, SQL equality matches negative zero and positive
zero. A dependent expression that reads a captured zero can observe its sign.

```sql
WITH probes(id, f) AS (VALUES (1, CAST('-0.0' AS DOUBLE)), (2, 0.0))
SELECT o.id,
       EXISTS (
           SELECT 1 FROM (VALUES (0.0)) i(f) WHERE i.f = o.f
       ) AS matches_zero,
       (
           SELECT MIN(CASE WHEN 1.0 / o.f > 0 THEN i.x ELSE -i.x END)
           FROM (VALUES (1), (2)) i(x)
       ) AS signed_value
FROM probes o
ORDER BY o.id;
```

The result is `(1, true, -2)` and `(2, true, 1)`. The equality comparison
matches both zeros. The scalar evaluation keeps each original float and
uses an occurrence key to keep the two results separate.

## Evaluate a volatile projection on matched rows

A selected scalar or quantified subquery can evaluate a volatile final
projection after the planner establishes its matching rows. The rewrite
materializes those rows and keeps separate outer occurrences from sharing
the volatile result.

```sql
WITH items(k) AS (VALUES (1), (2), (2))
SELECT o.id,
       CASE WHEN o.needed THEN (
           SELECT random() >= 0.0 FROM items i WHERE i.k = o.k
       ) ELSE false END AS observed
FROM (VALUES (1, 1, true), (2, 1, true), (3, 2, false), (4, 2, NULL), (5, 3, true))
    o(id, k, needed)
ORDER BY o.id;
```

Rows 1 and 2 return `true` and each evaluate `random()`. Rows 3 and 4 return
`false` and skip the projection. Row 5 returns NULL because it matches no
inner row. When a demanded scalar fails because it returned multiple rows,
the number of calls before the error can depend on the plan and batch layout.

## Keep duplicates in correlated EXCEPT ALL

```sql
WITH items(k, v) AS (VALUES (1, 7), (1, 7), (1, 7), (2, 7))
SELECT o.k, x.v
FROM (VALUES (1), (2)) o(k)
CROSS JOIN LATERAL (
    SELECT i.v FROM items i WHERE i.k = o.k
    EXCEPT ALL
    SELECT 7
) x
ORDER BY o.k, x.v;
```

The result is two copies of `(1, 7)`. The right input removes one copy from
each binding. Replace `EXCEPT ALL` with `INTERSECT ALL` and each binding
retains one copy, giving `(1, 7)` and `(2, 7)`.

Restore the default after the examples. On a normal build, `SHOW` reports
`false`.

```sql
RESET datafusion.optimizer.enable_top_down_decorrelation;
SHOW datafusion.optimizer.enable_top_down_decorrelation;
```

## Supported shapes and boundaries

- **Expression subqueries.** Filters and projections can use nested
  `EXISTS`, `NOT EXISTS`, single-column scalars, and single-value
  `IN`, `NOT IN`, `ANY`, and `ALL` comparisons. Supported tuple
  `IN` and `NOT IN` compare corresponding coerced fields. A definite
  mismatch in any field makes the pair false. Without a match, a pair
  that remains unknown can make the result NULL.

  For conditional evaluation, the planner must be able to select the
  demanded rows and keep fallible work within its binding. Unsupported
  combinations can report
  `top-down decorrelation of a conditionally evaluated` followed by the
  subquery kind. A volatile expression can also cause a planning error
  in a filter, sort key, aggregate input, quantified probe, or `EXISTS`
  body.

- **Binding and comparison types.** Shared domains support Boolean,
  signed and unsigned integers, Date32 (SQL `DATE`), identical timestamp
  types, fixed-scale Decimal128 and Decimal256, and Arrow `Utf8`,
  `LargeUtf8`, and `Utf8View`. The occurrence-key path also supports
  `Float64`, eligible string dictionaries, lists, and structs. Nested
  elements must have supported types.

  Native comparisons and binding keys have separate type checks.
  For example, a direct existence join can use an eligible `Float64`
  comparison. A quantified probe still needs a supported comparison
  type. Some run-end-encoded scalar probes are decoded before comparison
  so the mark can observe encoded NULLs.

- **Joins and LATERAL.** Correlated `LATERAL` is supported on the right of
  `CROSS`, `INNER`, and `LEFT` joins. A nested right-hand `LATERAL` can
  read a preceding comma-separated input when the join can supply its
  complete lexical binding. Ordinary inner, left, and right joins can
  carry bindings through a dependent body.

  An inner `JOIN ... ON` can supply columns from both inputs to a
  subquery. In `LEFT`, `RIGHT`, and `FULL` predicates, a supported
  subquery must depend on one input. The predicate and comparison must
  be safe to evaluate on that input. The boolean stays in the join
  condition so unmatched rows receive the usual NULL extension. A full
  join under an active binding is still unsupported.

- **ASOF joins.** Filters inside either input stay within that input. When
  the right input depends on an outer binding, ASOF chooses the nearest
  candidate within that binding's rows. A left row with no candidate still
  gets NULLs on the right. `MATCH_CONDITION`, `ON`, and `USING` retain their
  SQL comparison semantics. Direct outer references in `MATCH_CONDITION` or
  `ON` fail planning.
- **Aggregates and grouping sets.** Grouped and global aggregates, `HAVING`,
  and supported grouping sets operate per binding. Supported subqueries
  in group keys, aggregate arguments, and `FILTER` predicates run below
  the aggregate. The filter still controls whether a lifted argument
  subquery is evaluated.

  The pass rejects grouping shapes when it cannot preserve the original
  grouping ID encoding. For a supported grouping-set expression, a
  projected alias can name the grouping key. A separately written correlated
  expression in `GROUPING()` can fail to resolve that key.

  A global aggregate with no input rows returns zero for `COUNT(*)` and
  NULL for `MIN`. If `HAVING` removes that row, a `LEFT JOIN LATERAL` can
  supply a NULL-padded row with a NULL count. A SQL aggregate whose inputs
  reference only outer columns can fail during planning because it belongs
  to an outer query level.

- **Windows and slices.** User windows add binding columns to their SQL
  partition keys and keep their frame. Literal `LIMIT` and `OFFSET` slice
  each binding in its input ordering, including zero fetch and bindings with
  fewer rows than the offset. With no ordering, row choice is unspecified.
  A DataFrame sort with a fetch bound also slices per binding.

  Supported correlated `ORDER BY` keys are evaluated on the rows entering
  the sort. Their temporary columns stay internal to the plan. When a
  per-binding slice needs an input sort, the pass can reach that sort through
  column-only projections. An intervening filter or computed projection can
  produce the diagnostic
  `top-down decorrelation of LIMIT or OFFSET consuming ordering through`
  followed by the operator.

- **Distinct and set operations.** Full-row `DISTINCT`, `UNION ALL`,
  and `UNION DISTINCT` apply within each binding. `DISTINCT ON` under an
  active binding is unsupported. `INTERSECT` and `EXCEPT` use full-row
  comparison keys, including supported identity-preserving coercions.
  The `ALL` variants can number duplicates within each binding and
  compare those occurrence numbers along with the row values. The left
  comparison coercion must preserve the identity of each output value.

  SQL, enabled DataFrames, and the default enabled Substrait SetRel
  reader carry the set quantifier into analysis. Raw
  `LogicalPlanBuilder::intersect` and `except` still build membership
  joins. A raw full-row membership join in a dependent plan requires
  proof that its duplicate behavior is equivalent.

  The enabled standalone path can also use occurrence matching.
  Standalone inputs outside its type or coercion checks use the
  existing planner, which can return incorrect duplicate counts for
  `ALL` variants.
  [DataFusion #12956](https://github.com/apache/datafusion/issues/12956)

- **CTEs.** Repeated reads of `AS MATERIALIZED` CTEs share rows per producer
  evaluation key. Use `SET datafusion.sql_parser.dialect = 'PostgreSQL'` for
  that syntax. A scan that uses an occurrence domain must use the same
  domain as its producer.

  Dependent `WITH RECURSIVE` supports a single native work-table reference through
  projections, filters, aliases, and inner joins. The work table carries the
  binding columns, so `UNION` includes them when checking whether a row has
  already been visited. A recursive `LIMIT` on the work-table path fails with
  `top-down decorrelation through Limit` and `in a recursive work-table path`.
  A nested recursive CTE can reuse an enclosing CTE's SQL name. Each uses its
  own work table. A same-name reference in the nested CTE's seed is rejected
  if it would resolve to the enclosing work table.

## Data modification and plan roundtrips

`DELETE` and `UPDATE` pass predicates and assignments to the table provider,
whose subquery support determines what can run there. For `MERGE`, the
provider receives the `USING` relation and the `ON` and `WHEN` expressions
separately. The source relation is still planned as a query, and the target
alias remains visible to the provider's expressions.

A correlated set operation in a provider-owned DML expression fails
planning with `correlated set operation in a table provider's DML expression`.

Raw SQL plans can be unparsed with lexical captures and `LATERAL` intact.
Substrait can identify an outer field by lexical depth and position even
when another scope has the same name. SQL unparsing can reject an imported
reference if emitting its name would bind a different field.

DataFusion exports materialized CTEs with DataFusion-specific Substrait
extension relations. A consumer needs those extensions to import that plan.
The DataFusion physical Protobuf codec preserves materialized CTE producers,
their scans, and scalar cardinality checks. Decoding validates the producer
identities and scan schemas before execution.

## Reproduce correctness checks and a benchmark

From the repository root, run the SQL fixtures together. The dedicated
top-down fixtures enable the option in their sessions. The other files can
select mode-specific checks from the runner's starting configuration.
The Rust integration test compares
result bags with independently parameterized queries and checks plan structure.

```shell
cargo test --profile ci -p datafusion-sqllogictest --test sqllogictests -- \
  top_down_decorrelation top_down_decorrelation_issue_replay \
  subquery_decorrelation lateral_join asof_join
cargo test --profile ci -p datafusion --test top_down_decorrelation
```

The dedicated SQL fixtures live in `datafusion/sqllogictest/test_files`.
For a benchmark that runs from the checkout, use projected correlated
`EXISTS` (query 6) in `benchmarks/sql_benchmarks/projection_subquery`.
The runner validates against a checked-in CSV. Run it from `benchmarks`
so relative result paths resolve. Query 3 covers projected correlated `IN`.

```shell
cargo build --profile ci -p datafusion-benchmarks --bin benchmark_runner
(
  cd benchmarks
  for mode in false true; do
    DATAFUSION_OPTIMIZER_ENABLE_TOP_DOWN_DECORRELATION="$mode" \
      ../target/ci/benchmark_runner projection_subquery --query 6 \
      --result-mode validate --iterations 1
  done
)
```

## Historical release measurements

This comparison measured three earlier revisions in release builds. Pinned
main was `fe32da92be052`, the earlier experiment was `24a6e2aca660`, and
the measured experiment was `7606a4dcb389`.

Each process used four target partitions, a 512 MiB DataFusion memory pool,
32,768 outer rows, and 16,384 inner rows. It timed SQL through physical
planning separately from execution and reported the median of 21 samples
after five warmups.

The table takes the median across three serial paired runs. The workloads
used dense inputs and 32,768 distinct outer keys. Half the outer rows
matched an inner key.

| Query                       | Pinned main (ms) | Earlier experiment (ms) | Experiment (ms) |
| --------------------------- | ---------------- | ----------------------- | --------------- |
| Projected EXISTS            | 0.136 / 0.111    | 0.344 / 1.174           | 0.166 / 0.127   |
| Nested EXISTS               | Rejected         | 0.918 / 12.301          | 0.647 / 1.998   |
| Lateral COUNT               | 0.360 / 0.799    | 0.707 / 2.702           | 0.532 / 1.739   |
| Lateral ordered slice       | Rejected         | 0.738 / 7.172           | 0.723 / 7.118   |
| Uncorrelated filter control | 0.063 / 0.045    | 0.065 / 0.045           | 0.064 / 0.045   |

Cells give planning / execution. Rejected queries failed during planning.

The projected EXISTS can use a mark join without materializing a binding
domain. In the nested case the inner mark permits the optimizer to join
parent rows on the group key before processing the leaf comparison. The outer query
still uses a domain. Peak process RSS in that case fell from 78.672 MiB to
52.906 MiB, including table registration and result validation.

Lateral COUNT took about 2.2 times as long to execute as pinned main on the
high-cardinality dense input. It materializes outer rows, deduplicates binding
keys, builds an aggregate group per binding, and reattaches the counts. With
eight distinct keys, execution was 0.344 ms with the experiment and 0.803 ms
on pinned main. The ordered slice still materializes the outer rows,
repartitions and sorts for per-binding positions, and reattaches.
