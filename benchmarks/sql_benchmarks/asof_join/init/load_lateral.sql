-- Materialize the inputs before timing so the join reads the same rows on every scan.
CREATE TABLE requests AS
SELECT id,
       (id * 619 + id / 256) % 16584 - 100 AS ts,
       k,
       ${UPPER_V} AS upper_v,
       k - 8 AS lower_v
FROM (
    SELECT id, (id * 67 + 11) % 256 AS k
    FROM (SELECT ${REQUEST_ID} AS id FROM range(65536))
);

CREATE TABLE observations AS
SELECT value AS ts,
       value % 256 AS k,
       (value / 256 * 87 + value % 256 * 37) % 256 AS v
FROM range(16384);
