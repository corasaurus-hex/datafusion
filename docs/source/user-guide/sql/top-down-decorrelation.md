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
optimizer. An unsupported shape reached by the pass fails planning with a
`top-down decorrelation` diagnostic, even when
`datafusion.optimizer.skip_failed_rules` is enabled.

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

Restore the default for subsequent statements. `SHOW` should report `false`.

```sql
RESET datafusion.optimizer.enable_top_down_decorrelation;
SHOW datafusion.optimizer.enable_top_down_decorrelation;
```

## How the rewrite preserves correlation

A **binding** identifies an outer column by its resolved scope and field position,
with the analyzed type. The lowerer walks the analyzed query, including subqueries
inside expressions, and records parent and ancestor bindings before rewriting.
The innermost query above needs both the parent's `m.p` and the grandparent's
`o.g`.

A **domain** is the set of distinct tuples of the bindings that a dependent
subquery reads. The inner domain comes from the rewritten left input of its own
dependent join. It therefore contains combinations of local and ancestor values
that occur together at that point in the plan. The rewrite carries the hidden
binding columns through dependent operators, then joins the results back to the
original outer bag. That last join preserves multiplicity even though the domain
deduplicates the inputs.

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

## Supported shapes and boundaries

- **Expression subqueries.** Filters and projections can use nested
  `EXISTS` and `NOT EXISTS`, single-column scalars, and single-value
  `IN`, `NOT IN`, `ANY`, and `ALL` comparisons. A scalar returns NULL
  for an empty result and raises `Scalar subquery returned more than one row`
  if evaluated with multiple rows. Row-valued quantified comparisons and
  conditionally evaluated correlated scalars are unsupported. Under `CASE`
  or a short-circuiting Boolean expression, correlated `EXISTS` and
  quantified comparisons require a body the planner can prove safe to
  evaluate eagerly. A quantified comparison also requires an eagerly
  evaluable probe and the same supported type for both coerced operands.
  Division in the body or probe can trigger a
  `top-down decorrelation of a conditionally evaluated` diagnostic even
  when the surrounding expression would skip the subquery.
- **Bindings and joins.** Supported binding and quantified probe types are
  Boolean, signed and unsigned integers, Date32 (SQL `DATE`), and Arrow
  `Utf8`, `LargeUtf8`, and `Utf8View`. Correlated `LATERAL` is supported
  on the right of `CROSS`, `INNER`, and `LEFT` joins. Ordinary inner, left,
  and right joins can carry bindings through a dependent body. A full outer
  join under an active binding and a correlated expression subquery in
  `JOIN ... ON` are unsupported. Inside an explicit join following a comma
  in `FROM`, its right-hand `LATERAL` may reference the immediate left input
  or an ancestor query. A reference to a preceding comma-separated item
  fails planning.
- **ASOF joins.** Filters inside either input stay within that input. When
  the right input depends on an outer binding, ASOF chooses the nearest
  candidate within that binding's rows. A left row with no candidate still
  gets NULLs on the right. `MATCH_CONDITION`, `ON`, and `USING` retain their
  SQL comparison semantics. Direct outer references in `MATCH_CONDITION` or
  `ON` fail planning.
- **Aggregates and grouping sets.** Grouped and global aggregates, `HAVING`,
  and supported grouping sets operate per binding. The pass rejects grouping
  shapes when it cannot preserve the original grouping ID encoding. A global
  aggregate with no input rows returns zero for `COUNT(*)` and NULL for `MIN`.
  If `HAVING` removes that row, a `LEFT JOIN LATERAL` can supply a NULL-padded
  row with a NULL count.
- **Windows and slices.** User windows add binding columns to their SQL
  partition keys and keep their frame. Literal `LIMIT` and `OFFSET` slice
  each binding in its input ordering, including zero fetch and bindings with
  fewer rows than the offset. With no ordering, row choice is unspecified.
  A DataFrame sort with a fetch bound also slices per binding.

  When the pass detects an input sort for a slice, it can reach that sort through column-only
  projections. An intervening filter or computed projection can produce the
  diagnostic `top-down decorrelation of LIMIT or OFFSET consuming ordering through`
  followed by the operator.

- **Distinct and set operations.** Full-row `DISTINCT`, `UNION ALL`,
  and `UNION DISTINCT` apply within each binding. `DISTINCT ON` under an
  active binding is unsupported. `INTERSECT` and `EXCEPT`
  require full-row `DISTINCT` on the analyzed left input and identical,
  supported row key types without join casts. An `ALL` variant without that
  left-side proof fails with a diagnostic such as
  `EXCEPT ALL without a DISTINCT left input requires occurrence matching`.
  Standalone uncorrelated set queries still use the ordinary planner, which has
  a known multiplicity issue for duplicate rows in these `ALL` variants.
  [DataFusion #12956](https://github.com/apache/datafusion/issues/12956)
- **CTEs.** Repeated reads of `AS MATERIALIZED` CTEs share rows per producer
  binding tuple. Use `SET datafusion.sql_parser.dialect = 'PostgreSQL'` for
  that syntax.

  Dependent `WITH RECURSIVE` supports a single native work-table reference through
  projections, filters, aliases, and inner joins. The work table carries the
  binding columns, so `UNION` includes them when checking whether a row has
  already been visited. A recursive `LIMIT` on the work-table path fails with
  `top-down decorrelation through Limit` and `in a recursive work-table path`.
  A nested recursive CTE can reuse an enclosing CTE's SQL name. Each uses its
  own work table. A same-name reference in the nested CTE's seed is rejected
  if it would resolve to the enclosing work table.

## Reproduce correctness checks and a benchmark

From the repository root, run the enabled SQL fixture alongside the existing
default-off subquery and lateral fixtures. The Rust integration test compares
result bags with independently parameterized queries and checks plan structure.

```shell
cargo test --profile ci -p datafusion-sqllogictest --test sqllogictests -- \
  top_down_decorrelation subquery_decorrelation lateral_join asof_join
cargo test --profile ci -p datafusion --test top_down_decorrelation
```

The SQL cases live in `datafusion/sqllogictest/test_files/top_down_decorrelation.slt`.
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

## Local release measurements

A separate local comparison used release builds on an Apple M4 Max, with four
target partitions, a 512 MiB DataFusion memory pool, 32,768 outer rows, and
16,384 inner rows. Each process measured SQL through physical planning and
execution separately. Each reported the median of 21 samples after five
warmups. The table takes the median across three serial paired runs. The workloads
shown used dense inputs and 32,768 distinct outer keys. Half the outer rows
matched an inner key.

| Query                       | Pinned main (ms) | Earlier experiment (ms) | Experiment (ms) |
| --------------------------- | ---------------- | ----------------------- | --------------- |
| Projected EXISTS            | 0.136 / 0.111    | 0.344 / 1.174           | 0.166 / 0.127   |
| Nested EXISTS               | Rejected         | 0.918 / 12.301          | 0.647 / 1.998   |
| Lateral COUNT               | 0.360 / 0.799    | 0.707 / 2.702           | 0.532 / 1.739   |
| Lateral ordered slice       | Rejected         | 0.738 / 7.172           | 0.723 / 7.118   |
| Uncorrelated filter control | 0.063 / 0.045    | 0.065 / 0.045           | 0.064 / 0.045   |

Cells give planning / execution. Rejected queries failed during planning.
Pinned main was `fe32da92be052`, the earlier
experiment was `24a6e2aca660`, and the measured experiment was `7606a4dcb389`.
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
