"""Git-tracked CSV snapshot of every table that cannot be re-fetched.

data/cardamom.db is gitignored and lives only in the GitHub Actions cache.
The auction XLS in the repo is a frozen baseline, and the Spices Board ticker
only ever shows the latest session, so every auction day after the XLS ends —
plus the forecast ledger, the validation history and the live conformal state
— existed nowhere else. Losing the cache (eviction, a key change, a failed
save) would have silently reseeded the pipeline from the XLS and erased them.

Each run therefore:
  1. restore()  — before collecting: merges the committed CSVs into the DB with
                  INSERT OR IGNORE. Rebuilds a fresh DB on a seed run and heals
                  a DB restored from an older cache; rows already in the DB win.
  2. export()   — after predicting: rewrites the CSVs from the DB. The workflow
                  commits them alongside the webapp data.
  3. verify()   — last workflow step: fails the job if the CSVs do not match
                  the DB, so a broken backup is loud without blocking forecasts.

Tables that collectors can backfill from their APIs or repo CSVs (weather
archive, finance, ENSO, trade, trends, festivals) are deliberately left out.

Usage: python -m pipeline.snapshot {export|restore|verify}
"""

import csv
import logging
import os
import sys

from pipeline.config import SNAPSHOT_DIR
from pipeline.db import get_conn, init_db

log = logging.getLogger(__name__)

# table -> natural key (sort order of the CSV; matches the table's PK/UNIQUE)
TABLES = {
    "auction_daily": ["date"],
    "auction_scraped": ["date", "auctioneer"],
    "forecast_ledger": ["forecast_date", "horizon_days", "target_date"],
    "regime_ledger": ["forecast_date"],
    "validation_log": ["date", "horizon_days"],
    "conformal_state": ["horizon_days"],
    "weather_forecast": ["date"],  # real-time forecasts; the archive API has no history of them
}

# Surrogate autoincrement keys are not portable between DBs; the natural
# UNIQUE constraints identify rows instead.
_SKIP_COLS = {"id"}


def _table_cols(conn, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def _converters(conn, table: str) -> dict:
    """Column -> parser for CSV text, from the declared SQLite type.

    Parsing in Python keeps floats bit-exact: SQLite's own text-to-REAL
    conversion can be off by one unit in the last place on 17-digit values.
    """
    out = {}
    for _, name, decl, *_ in conn.execute(f"PRAGMA table_info({table})").fetchall():
        decl = (decl or "").upper()
        if "INT" in decl:
            out[name] = lambda v: int(float(v))
        elif any(k in decl for k in ("REAL", "FLOA", "DOUB")):
            out[name] = float
        else:
            out[name] = str
    return out


def _csv_path(table: str):
    return SNAPSHOT_DIR / f"{table}.csv"


def _csv_row_count(path) -> int:
    with open(path, newline="") as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)


def export() -> dict[str, int]:
    """Rewrite the snapshot CSVs from the DB. Returns rows written per table."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    conn = get_conn()
    written = {}
    for table, key in TABLES.items():
        cols = [c for c in _table_cols(conn, table) if c not in _SKIP_COLS]
        if not cols:
            log.warning(f"snapshot: table {table} does not exist; skipped")
            continue
        rows = conn.execute(
            f"SELECT {', '.join(cols)} FROM {table} ORDER BY {', '.join(key)}"
        ).fetchall()

        path = _csv_path(table)
        # restore() runs first, so the DB is always a superset of the committed
        # snapshot. Fewer rows than the file means history has gone missing
        # from the DB: keep the good file and let verify() fail the job.
        if path.exists():
            existing = _csv_row_count(path)
            if len(rows) < existing:
                log.error(
                    f"snapshot: {table} has {len(rows)} rows in the DB but "
                    f"{existing} in {path.name}; refusing to overwrite"
                )
                continue

        tmp = path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(cols)
            w.writerows(rows)
        os.replace(tmp, path)
        written[table] = len(rows)
    conn.close()
    log.info("Snapshot written: " + ", ".join(f"{t}={n}" for t, n in written.items()))
    return written


def restore() -> dict[str, int]:
    """Merge the snapshot CSVs into the DB (rows already present win).

    Returns rows inserted per table. Values are parsed by declared column
    type; an empty field becomes NULL.
    """
    inserted = {}
    if not SNAPSHOT_DIR.exists():
        return inserted
    conn = get_conn()
    for table in TABLES:
        path = _csv_path(table)
        if not path.exists():
            continue
        conv = _converters(conn, table)
        table_cols = set(conv)
        with open(path, newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                continue
            keep = [i for i, c in enumerate(header) if c in table_cols]
            cols = [header[i] for i in keep]
            parse = [conv[c] for c in cols]
            rows = [
                tuple(
                    (parse[j](r[i]) if i < len(r) and r[i] != "" else None)
                    for j, i in enumerate(keep)
                )
                for r in reader
            ]
        if not cols or not rows:
            continue
        before = conn.total_changes
        conn.executemany(
            f"INSERT OR IGNORE INTO {table} ({', '.join(cols)}) "
            f"VALUES ({', '.join('?' * len(cols))})",
            rows,
        )
        n = conn.total_changes - before
        if n:
            inserted[table] = n
    conn.commit()
    conn.close()
    if inserted:
        log.warning(
            "Snapshot restored rows missing from the DB: "
            + ", ".join(f"{t}={n}" for t, n in inserted.items())
        )
    else:
        log.info("Snapshot restore: DB already contains every snapshot row")
    return inserted


def verify() -> list[str]:
    """Return a list of problems; empty means the snapshot matches the DB."""
    problems = []
    conn = get_conn()
    for table in TABLES:
        path = _csv_path(table)
        if not _table_cols(conn, table):
            continue
        db_n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if not path.exists():
            if db_n:
                problems.append(f"{table}: {db_n} rows in the DB but no snapshot file")
            continue
        csv_n = _csv_row_count(path)
        if csv_n != db_n:
            problems.append(f"{table}: {db_n} rows in the DB but {csv_n} in the snapshot")
    # The newest auction day is the row most at risk; check it by value too.
    path = _csv_path("auction_daily")
    if path.exists():
        db_max = conn.execute("SELECT MAX(date) FROM auction_daily").fetchone()[0]
        with open(path, newline="") as f:
            dates = [r["date"] for r in csv.DictReader(f)]
        if dates and max(dates) != db_max:
            problems.append(
                f"auction_daily: latest DB date {db_max} but snapshot ends {max(dates)}"
            )
    conn.close()
    return problems


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "export":
        init_db()
        export()
        return 0
    if cmd == "restore":
        init_db()
        restore()
        return 0
    if cmd == "verify":
        init_db()
        problems = verify()
        for p in problems:
            print(f"::error title=Data snapshot out of date::{p}")
        if not problems:
            print("Data snapshot matches the database.")
        return 1 if problems else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
