<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Top-down decorrelation

DataFusion can rewrite supported correlated subqueries using the distinct
tuples of outer values that the inner query references. Each tuple is a
**binding**. The rewritten query matches inner results to every occurrence
of the original outer row, including duplicate rows. A `NULL` in the binding
can match the same binding during that join. SQL predicates inside the query
keep their own comparison and `NULL` semantics.

The option is experimental and defaults to `false`. Use `SET` and `RESET`
to change it for the current session.

## Membership uses the comparison type

`IN` and `NOT IN` compare the typed values produced by the subquery. A cast
from an integer to `VARCHAR` produces text, so the probe `'01'` differs from
the result `'1'`. Below, row `1` matches, row `2` has no match, and row `3`
has an empty right side. Row `4` has no match and a `NULL` on the right, so
its result is `NULL`.

```sql
SET datafusion.optimizer.enable_top_down_decorrelation = true;

SELECT o.id, o.probe IN (
  SELECT CAST(i.k AS VARCHAR)
  FROM (VALUES (1), (2), (NULL)) AS i(k)
  WHERE i.k > o.lo OR (o.id = 4 AND i.k IS NULL)
) AS matches
FROM (VALUES (1, 0, '1'), (2, 0, '01'), (3, 2, NULL), (4, 0, '01')) AS o(id, lo, probe)
ORDER BY o.id;

RESET datafusion.optimizer.enable_top_down_decorrelation;
```

## Correlated set operations in `CASE`

Set operations compare values within each binding. `EXCEPT ALL` removes
one matching occurrence per row on the right. `INTERSECT ALL` keeps at
most as many occurrences as either side supplies. `COUNT(*)` observes the
remaining multiplicity. `EXISTS` observes whether any row remains.

The query below returns `(10, 1, -7)`, `(20, 1, 1)`, and `(30, 0, 0)`.
The first `WHEN` wins for row `10`. Rows `20` and `30` use the `EXISTS`
branch. The optimizer can compute a subquery's Boolean result before
`CASE` when the inner plan is proven repeatable and free of observable
evaluation errors. The enclosing `CASE` still selects its branches in
order.

```sql
SET datafusion.optimizer.enable_top_down_decorrelation = true;

SELECT o.id,
       (SELECT COUNT(*) FROM (
          SELECT l.v FROM (VALUES (1, 7), (1, 7), (2, 9)) AS l(k, v) WHERE l.k = o.k
          EXCEPT ALL
          SELECT r.v FROM (VALUES (1, 7), (2, 9)) AS r(k, v) WHERE r.k = o.k
        ) AS bag) AS n,
       CASE WHEN o.id = 10 THEN -7
            WHEN EXISTS (
              SELECT l.v FROM (VALUES (1, 7), (1, 7), (2, 9)) AS l(k, v) WHERE l.k = o.k
              EXCEPT ALL
              SELECT r.v FROM (VALUES (1, 7), (2, 9)) AS r(k, v) WHERE r.k = o.k
            ) THEN 1
            ELSE 0
       END AS present
FROM (VALUES (10, 1), (20, 1), (30, 2)) AS o(id, k)
ORDER BY o.id;

RESET datafusion.optimizer.enable_top_down_decorrelation;
```

## Supported plans and limits

- The optimizer uses a bounded input when it needs to build a distinct binding
  relation. Common eligible sources include `VALUES` and in-memory snapshots.
  Some equality-correlated `EXISTS` queries can use a streaming semi join.
- In supported correlated grouping, an empty binding still contributes an empty
  grouping set. An ordered slice applies independently to each binding. See
  the examples in [correlated subqueries](subqueries.md#correlated-subqueries).
- A supported scalar subquery can run when its `CASE` arm is selected. A scalar
  subquery that returns more than one row raises an error when evaluated. For
  a conditional `EXISTS`, the optimizer can also request up to one inner row
  when `CASE` reaches that expression. This keeps a potentially failing
  predicate inside the selected branch. See the example in
  [scalar subqueries](subqueries.md#scalar-subqueries).
- Queries outside the pass's supported forms may use the existing optimizer or
  receive a planning error. `EXPLAIN` shows the resulting plan after the option
  is enabled. Plan representations and node names can change.
