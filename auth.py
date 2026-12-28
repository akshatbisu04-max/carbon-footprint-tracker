
import sqlite3
import hashlib
import hmac
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).parent
AUTH_DB = BASE_DIR / "users.db"


def init_auth_database():
    conn = sqlite3.connect(AUTH_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        200000
    ).hex()


def register_user(username, email, password):
    username = username.strip()
    email = email.strip().lower()

    if not username or not email or not password:
        return False, "All fields are required."

    if len(password) < 8:
        return False, "Password must be at least 8 characters."

    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)

    try:
        conn = sqlite3.connect(AUTH_DB)
        conn.execute(
            """INSERT INTO users
               (username, email, password_hash, salt)
               VALUES (?, ?, ?, ?)""",
            (username, email, password_hash, salt)
        )
        conn.commit()
        conn.close()
        return True, "Account created successfully!"

    except sqlite3.IntegrityError:
        return False, "This email is already registered."


def login_user(email, password):
    email = email.strip().lower()

    conn = sqlite3.connect(AUTH_DB)
    conn.row_factory = sqlite3.Row

    user = conn.execute(
        "SELECT * FROM users WHERE email = ?",
        (email,)
    ).fetchone()

    conn.close()

    if user is None:
        return None

    entered_hash = hash_password(password, user["salt"])

    if hmac.compare_digest(entered_hash, user["password_hash"]):
        return {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"]
        }

    return None
