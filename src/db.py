"""Validate the raw CSVs, load them into SQLite, and expose a query helper."""
import sqlite3
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
DB = ROOT / "data/processed/platewise.db"

REQUIRED = {
    "train.csv": ["id", "week", "center_id", "meal_id", "checkout_price", "base_price",
                  "emailer_for_promotion", "homepage_featured", "num_orders"],
    "meal_info.csv": ["meal_id", "category", "cuisine"],
    "fulfilment_center_info.csv": ["center_id", "city_code", "region_code", "center_type", "op_area"],
}

VIEW_SQL = """
DROP VIEW IF EXISTS orders_enriched;
CREATE VIEW orders_enriched AS
SELECT t.*, m.category, m.cuisine, c.city_code, c.region_code, c.center_type, c.op_area,
       (t.base_price - t.checkout_price) / t.base_price AS discount_pct
FROM train t
JOIN meal_info m USING (meal_id)
JOIN fulfilment_center_info c USING (center_id);
"""


def check_schema():
    for fname, cols in REQUIRED.items():
        path = RAW / fname
        if not path.exists():
            sys.exit(f"Missing {path}. See data/raw/README.md")
        found = list(pd.read_csv(path, nrows=2).columns)
        missing = [c for c in cols if c not in found]
        if missing:
            sys.exit(f"{fname}: missing columns {missing}. Found: {found}")


def build_db():
    check_schema()
    DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB) as con:
        for fname in REQUIRED:
            table = fname.replace(".csv", "")
            df = pd.read_csv(RAW / fname)
            df.to_sql(table, con, if_exists="replace", index=False, chunksize=100_000)
            print(f"  {table}: {len(df):,} rows")
        con.execute("CREATE INDEX IF NOT EXISTS ix_train ON train(center_id, meal_id, week)")
        con.executescript(VIEW_SQL)


def query(sql):
    with sqlite3.connect(DB) as con:
        return pd.read_sql(sql, con)


if __name__ == "__main__":
    print("Loading into SQLite...")
    build_db()
    print(f"Done -> {DB}")
