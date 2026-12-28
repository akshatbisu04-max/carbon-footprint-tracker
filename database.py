
import sqlite3
from pathlib import Path
import pandas as pd

# Database location
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "carbon_tracker.db"

# Create data directory if it doesn't exist
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Columns matching the existing app.py monthly record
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
    "highest_category"
]


def get_connection():
    """Create and return a database connection."""

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row

    return conn


def init_database():
    """Create the monthly records table."""

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS monthly_records (

                report_month TEXT PRIMARY KEY,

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

                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)


def _upsert_record(conn, record):
    """Insert a record or update it if the month already exists."""

    columns = ", ".join(DB_COLUMNS)
    placeholders = ", ".join(["?"] * len(DB_COLUMNS))

    update_columns = [
        f"{column} = excluded.{column}"
        for column in DB_COLUMNS
        if column != "report_month"
    ]

    update_columns.append(
        "updated_at = CURRENT_TIMESTAMP"
    )

    query = f"""
        INSERT INTO monthly_records ({columns})
        VALUES ({placeholders})

        ON CONFLICT(report_month)
        DO UPDATE SET {", ".join(update_columns)}
    """

    values = []

    for column in DB_COLUMNS:
        value = record.get(column)

        if pd.isna(value):
            value = None

        values.append(value)

    conn.execute(query, values)


def save_monthly_record(record):
    """Save or update monthly carbon footprint data."""

    with get_connection() as conn:
        _upsert_record(conn, record)


def load_history():
    """Retrieve all monthly records from SQLite."""

    with get_connection() as conn:

        df = pd.read_sql_query(
            """
            SELECT *
            FROM monthly_records
            ORDER BY report_month
            """,
            conn
        )

    return df


def get_month_record(report_month):
    """Retrieve one particular month's record."""

    with get_connection() as conn:

        result = conn.execute(
            """
            SELECT *
            FROM monthly_records
            WHERE report_month = ?
            """,
            (report_month,)
        ).fetchone()

    return dict(result) if result else None


def delete_month_record(report_month):
    """Delete a particular monthly record."""

    with get_connection() as conn:

        conn.execute(
            """
            DELETE FROM monthly_records
            WHERE report_month = ?
            """,
            (report_month,)
        )


def migrate_csv_to_database():
    """
    Import old monthly_history.csv records
    into SQLite when the database is empty.
    """

    csv_path = DATA_DIR / "monthly_history.csv"

    if not csv_path.exists():
        return

    with get_connection() as conn:

        count = conn.execute(
            "SELECT COUNT(*) FROM monthly_records"
        ).fetchone()[0]

        if count > 0:
            return

        old_data = pd.read_csv(csv_path)

        if "report_month" not in old_data.columns:
            return

        for record in old_data.to_dict(orient="records"):
            _upsert_record(conn, record)

    print("Old CSV records migrated to SQLite successfully.")


# Initialize database automatically
init_database()

# Import existing CSV history if database is empty
migrate_csv_to_database()

print("Carbon Tracker Database Ready!")
