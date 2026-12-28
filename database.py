import sqlite3
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "carbon_tracker.db"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_COLUMNS = [
    "report_month",
    "transport_scope",
    "electricity_kwh",
    "electricity_kg_co2",
    "public_travel_mode",
    "public_travel_km",
    "public_transport_kg_co2",
    "private_vehicle_name",
    "private_vehicle_type",
    "private_fuel_type",
    "private_km",
    "private_transport_kg_co2e",
    "transport_kg_co2e",
    "food_kg_co2e",
    "total_kg_co2e",
    "highest_category",
]


def get_connection():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_database(user_id=None):
    """Create or migrate the monthly_records table (scoped per user_id)."""
    with get_connection() as conn:
        existing_cols = [
            row["name"]
            for row in conn.execute("PRAGMA table_info(monthly_records)").fetchall()
        ]

        if existing_cols and "user_id" not in existing_cols:
            conn.execute("ALTER TABLE monthly_records RENAME TO monthly_records_old")
            existing_cols = []

        if not existing_cols:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS monthly_records (
                    user_id INTEGER NOT NULL DEFAULT 0,
                    report_month TEXT NOT NULL,
                    transport_scope TEXT,
                    electricity_kwh REAL,
                    electricity_kg_co2 REAL,
                    public_travel_mode TEXT,
                    public_travel_km REAL,
                    public_transport_kg_co2 REAL,
                    private_vehicle_name TEXT,
                    private_vehicle_type TEXT,
                    private_fuel_type TEXT,
                    private_km REAL,
                    private_transport_kg_co2e REAL,
                    transport_kg_co2e REAL,
                    food_kg_co2e REAL,
                    total_kg_co2e REAL,
                    highest_category TEXT,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (user_id, report_month)
                )
            """)

            old_exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='monthly_records_old'"
            ).fetchone()
            if old_exists:
                conn.execute("""
                    INSERT OR IGNORE INTO monthly_records (
                        user_id, report_month, transport_scope, electricity_kwh,
                        electricity_kg_co2, public_travel_mode, public_travel_km,
                        public_transport_kg_co2, private_vehicle_name,
                        private_vehicle_type, private_fuel_type, private_km,
                        private_transport_kg_co2e, transport_kg_co2e,
                        food_kg_co2e, total_kg_co2e, highest_category, updated_at
                    )
                    SELECT
                        0, report_month, transport_scope, electricity_kwh,
                        electricity_kg_co2, public_travel_mode, public_travel_km,
                        public_transport_kg_co2, private_vehicle_name,
                        private_vehicle_type, private_fuel_type, private_km,
                        private_transport_kg_co2e, transport_kg_co2e,
                        food_kg_co2e, total_kg_co2e, highest_category, updated_at
                    FROM monthly_records_old
                """)
                conn.execute("DROP TABLE monthly_records_old")


def _upsert_record(conn, user_id, record):
    cols = ["user_id"] + DB_COLUMNS
    columns = ", ".join(cols)
    placeholders = ", ".join(["?"] * len(cols))

    update_columns = [
        f"{column} = excluded.{column}"
        for column in DB_COLUMNS
        if column != "report_month"
    ]
    update_columns.append("updated_at = CURRENT_TIMESTAMP")

    query = f"""
        INSERT INTO monthly_records ({columns})
        VALUES ({placeholders})
        ON CONFLICT(user_id, report_month)
        DO UPDATE SET {", ".join(update_columns)}
    """

    values = [user_id]
    for column in DB_COLUMNS:
        value = record.get(column)
        if pd.isna(value):
            value = None
        values.append(value)

    conn.execute(query, values)


def save_monthly_record(user_id, record):
    with get_connection() as conn:
        _upsert_record(conn, user_id, record)


def load_history(user_id):
    with get_connection() as conn:
        return pd.read_sql_query(
            """
            SELECT *
            FROM monthly_records
            WHERE user_id = ?
            ORDER BY report_month
            """,
            conn,
            params=(user_id,),
        )


def get_month_record(user_id, report_month):
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT *
            FROM monthly_records
            WHERE user_id = ? AND report_month = ?
            """,
            (user_id, report_month),
        ).fetchone()
    return dict(row) if row else None


def delete_month_record(user_id, report_month):
    with get_connection() as conn:
        conn.execute(
            """
            DELETE FROM monthly_records
            WHERE user_id = ? AND report_month = ?
            """,
            (user_id, report_month),
        )
