import os
import sqlite3
import hashlib
import secrets
from datetime import datetime, timedelta

DB_NAME = "lumina.db"
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

USE_POSTGRES = bool(DATABASE_URL)

if USE_POSTGRES:
    import psycopg2
    from psycopg2.extras import RealDictCursor


class _DBCursor:
    def __init__(self, cursor, is_pg: bool):
        self._cursor = cursor
        self._is_pg = is_pg
        self.lastrowid = None

    def execute(self, sql: str, params=()):
        if self._is_pg:
            pg_sql = sql.replace("?", "%s")
            is_insert = pg_sql.lstrip().upper().startswith("INSERT INTO")
            if is_insert and "RETURNING" not in pg_sql.upper():
                pg_sql = pg_sql.rstrip().rstrip(";") + " RETURNING id"
                self._cursor.execute(pg_sql, params)
                row = self._cursor.fetchone()
                self.lastrowid = row["id"] if row else None
                return self
            self._cursor.execute(pg_sql, params)
        else:
            self._cursor.execute(sql, params)
            self.lastrowid = self._cursor.lastrowid
        return self

    def fetchone(self):
        row = self._cursor.fetchone()
        return dict(row) if row is not None else None

    def fetchall(self):
        rows = self._cursor.fetchall()
        return [dict(r) for r in rows]


class _DBConn:
    def __init__(self, conn, is_pg: bool):
        self._conn = conn
        self._is_pg = is_pg

    def cursor(self):
        if self._is_pg:
            return _DBCursor(self._conn.cursor(cursor_factory=RealDictCursor), True)
        return _DBCursor(self._conn.cursor(), False)

    def commit(self):
        self._conn.commit()

    def close(self):
        self._conn.close()


def get_connection():
    if USE_POSTGRES:
        conn = psycopg2.connect(DATABASE_URL)
        return _DBConn(conn, True)
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return _DBConn(conn, False)


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    if USE_POSTGRES:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE,
                password_hash TEXT NOT NULL,
                reset_code TEXT,
                reset_code_expires TEXT,
                is_founder INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users (id),
                filename TEXT NOT NULL,
                blur_score REAL,
                status TEXT,
                sharpness_change REAL,
                ai_diagnosis TEXT,
                created_at TEXT NOT NULL
            )
        """)
    else:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE,
                password_hash TEXT NOT NULL,
                reset_code TEXT,
                reset_code_expires TEXT,
                is_founder INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)

        cursor.execute("PRAGMA table_info(users)")
        columns = [col["name"] for col in cursor.fetchall()]
        if "email" not in columns:
            cursor.execute("ALTER TABLE users ADD COLUMN email TEXT")
        if "reset_code" not in columns:
            cursor.execute("ALTER TABLE users ADD COLUMN reset_code TEXT")
        if "reset_code_expires" not in columns:
            cursor.execute("ALTER TABLE users ADD COLUMN reset_code_expires TEXT")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                blur_score REAL,
                status TEXT,
                sharpness_change REAL,
                ai_diagnosis TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)

    conn.commit()
    conn.close()


def create_user(username: str, email: str, password: str):
    conn = get_connection()
    cursor = conn.cursor()

    username_clean = username.strip().lower()
    email_clean = email.strip().lower()
    is_founder = 1 if username_clean == "umran" else 0

    try:
        cursor.execute("SELECT id FROM users WHERE email = ?", (email_clean,))
        if cursor.fetchone():
            return {"error": "Bu e-posta adresi zaten kayıtlı."}

        cursor.execute("SELECT id FROM users WHERE username = ?", (username_clean,))
        if cursor.fetchone():
            return {"error": "Bu kullanıcı adı zaten alınmış."}

        cursor.execute(
            """
            INSERT INTO users (username, email, password_hash, is_founder, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (username_clean, email_clean, hash_password(password), is_founder, datetime.now().isoformat())
        )
        conn.commit()
        user_id = cursor.lastrowid
        return {
            "id": user_id,
            "username": username_clean,
            "email": email_clean,
            "is_founder": bool(is_founder)
        }
    except Exception as e:
        return {"error": f"Kayıt sırasında hata oluştu: {e}"}
    finally:
        conn.close()


def verify_user(username: str, password: str):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM users WHERE username = ? AND password_hash = ?",
        (username.strip().lower(), hash_password(password))
    )
    user = cursor.fetchone()
    conn.close()
    return dict(user) if user else None


def create_email_reset_code(email: str):
    conn = get_connection()
    cursor = conn.cursor()
    email_clean = email.strip().lower()

    cursor.execute("SELECT id, username FROM users WHERE email = ?", (email_clean,))
    user = cursor.fetchone()
    if not user:
        conn.close()
        return None

    code = f"{secrets.randbelow(900000) + 100000}"
    expires = (datetime.now() + timedelta(minutes=15)).isoformat()

    cursor.execute(
        "UPDATE users SET reset_code = ?, reset_code_expires = ? WHERE id = ?",
        (code, expires, user["id"])
    )
    conn.commit()
    conn.close()
    return {"username": user["username"], "code": code}


def verify_and_reset_password(email: str, code: str, new_password: str) -> dict:
    conn = get_connection()
    cursor = conn.cursor()
    email_clean = email.strip().lower()
    code_clean = code.strip()

    cursor.execute(
        "SELECT id, reset_code, reset_code_expires FROM users WHERE email = ?",
        (email_clean,)
    )
    user = cursor.fetchone()

    if not user or not user["reset_code"] or user["reset_code"] != code_clean:
        conn.close()
        return {"success": False, "message": "E-posta veya doğrulama kodu hatalı."}

    if user["reset_code_expires"] and datetime.now() > datetime.fromisoformat(user["reset_code_expires"]):
        conn.close()
        return {"success": False, "message": "Doğrulama kodunun süresi (15 dk) dolmuş. Yeni kod iste."}

    cursor.execute(
        """
        UPDATE users
        SET password_hash = ?, reset_code = NULL, reset_code_expires = NULL
        WHERE id = ?
        """,
        (hash_password(new_password), user["id"])
    )
    conn.commit()
    conn.close()
    return {"success": True, "message": "Şifren başarıyla güncellendi!"}