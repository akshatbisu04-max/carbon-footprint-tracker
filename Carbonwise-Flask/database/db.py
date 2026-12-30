import os, sqlite3
from werkzeug.security import generate_password_hash
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, 'database', 'carbon_tracker.db')
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA foreign_keys=ON')
    return conn

def init_db():
    with get_connection() as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL, password TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
        conn.execute('''CREATE TABLE IF NOT EXISTS carbon_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
            distance REAL NOT NULL, transport TEXT NOT NULL, electricity REAL NOT NULL,
            lpg REAL NOT NULL, food TEXT NOT NULL, waste REAL NOT NULL,
            transport_emissions REAL NOT NULL DEFAULT 0, electricity_emissions REAL NOT NULL DEFAULT 0,
            lpg_emissions REAL NOT NULL DEFAULT 0, food_emissions REAL NOT NULL DEFAULT 0,
            waste_emissions REAL NOT NULL DEFAULT 0, total_emissions REAL NOT NULL,
            cluster INTEGER, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id))''')
        cols = {r['name'] for r in conn.execute('PRAGMA table_info(carbon_records)').fetchall()}
        additions = {'food_emissions':'REAL NOT NULL DEFAULT 0', 'waste_emissions':'REAL NOT NULL DEFAULT 0'}
        for col, definition in additions.items():
            if col not in cols:
                conn.execute(f'ALTER TABLE carbon_records ADD COLUMN {col} {definition}')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_records_user_created ON carbon_records(user_id, created_at)')
    print('Database initialized successfully.')

def save_record(user_id, distance, transport, electricity, lpg, food, waste, results, cluster):
    with get_connection() as conn:
        cur = conn.execute('''INSERT INTO carbon_records
          (user_id,distance,transport,electricity,lpg,food,waste,transport_emissions,electricity_emissions,
           lpg_emissions,food_emissions,waste_emissions,total_emissions,cluster)
          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
          (user_id,distance,transport,electricity,lpg,food,waste,results['transport_emissions'],
           results['electricity_emissions'],results['lpg_emissions'],results['food_emissions'],
           results['waste_emissions'],results['total_emissions'],cluster))
        return cur.lastrowid

def get_all_records(user_id):
    with get_connection() as conn:
        rows = conn.execute('SELECT * FROM carbon_records WHERE user_id=? ORDER BY id DESC',(user_id,)).fetchall()
        return [dict(r) for r in rows]

def get_latest_record(user_id):
    with get_connection() as conn:
        row = conn.execute(
            '''SELECT * FROM carbon_records
               WHERE user_id=?
               ORDER BY id DESC
               LIMIT 1''',
            (user_id,)
        ).fetchone()

        return dict(row) if row else None

def create_user(name,email,password):
    try:
        with get_connection() as conn:
            conn.execute('INSERT INTO users(name,email,password) VALUES(?,?,?)',
                         (name,email,generate_password_hash(password)))
        return True
    except sqlite3.IntegrityError:
        return False

def get_user_by_email(email):
    with get_connection() as conn:
        row = conn.execute('SELECT * FROM users WHERE email=?',(email,)).fetchone()
        return dict(row) if row else None
