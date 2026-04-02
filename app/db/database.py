"""
database.py
-----------
SQLite persistence for:
  - Users (staff accounts with roles)
  - Document chunks (RAG store that survives restarts)
  - Audit log (who asked what â required for hospital compliance)

Uses Python's built-in sqlite3 â zero extra dependencies.
Database file: hospital_llm.db in the project root.
"""

import sqlite3
import os
from datetime import datetime, timezone

from app.config import settings

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "hospital_llm.db")


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # better concurrent reads
    return conn


def init_db():
    """Create all tables if they don't exist. Called on startup."""
    with get_conn() as conn:

        # ââ Users ââââââââââââââââââââââââââââââââââââââââââââââââââââââââ #
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                username    TEXT UNIQUE NOT NULL,
                full_name   TEXT NOT NULL,
                role        TEXT NOT NULL DEFAULT 'staff',
                department  TEXT NOT NULL DEFAULT 'general',
                hashed_pw   TEXT NOT NULL,
                is_active   INTEGER NOT NULL DEFAULT 1,
                created_at  TEXT NOT NULL
            )
        """)

        # ââ Document chunks (RAG store) âââââââââââââââââââââââââââââââââââ #
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id          TEXT PRIMARY KEY,
                text        TEXT NOT NULL,
                source      TEXT NOT NULL,
                department  TEXT NOT NULL DEFAULT 'all',
                doc_type    TEXT NOT NULL DEFAULT 'general',
                chunk_index INTEGER NOT NULL DEFAULT 0,
                page_num    INTEGER,
                uploaded_by TEXT,
                created_at  TEXT NOT NULL
            )
        """)

        # ââ Audit log ââââââââââââââââââââââââââââââââââââââââââââââââââââ #
        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                username    TEXT NOT NULL,
                action      TEXT NOT NULL,
                detail      TEXT,
                created_at  TEXT NOT NULL
            )
        """)

        conn.commit()

    # Seed default admin user if none exists
    _seed_default_users()


def _seed_default_users():
    """Create default accounts on first run."""
    from app.auth.security import hash_password
    with get_conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if count != 0:
            return

        now = datetime.now(timezone.utc).isoformat()

        if settings.bootstrap_admin_username and settings.bootstrap_admin_password:
            conn.execute(
                """INSERT INTO users (username, full_name, role, department, hashed_pw, created_at)
                   VALUES (?,?,?,?,?,?)""",
                (
                    settings.bootstrap_admin_username,
                    settings.bootstrap_admin_full_name,
                    "admin",
                    settings.bootstrap_admin_department,
                    hash_password(settings.bootstrap_admin_password),
                    now,
                ),
            )
            conn.commit()
            return

        if settings.seed_demo_users:
            users = [
                ("admin",   "Administrator",  "admin",   "it",        hash_password("admin123"),   now),
                ("doctor1", "Dr. A. Sharma",  "doctor",  "general",   hash_password("doctor123"),  now),
                ("nurse1",  "Nurse R. Patel", "nurse",   "pharmacy",  hash_password("nurse123"),   now),
            ]
            conn.executemany(
                "INSERT INTO users (username, full_name, role, department, hashed_pw, created_at) VALUES (?,?,?,?,?,?)",
                users,
            )
            conn.commit()
            return

        print("  No initial users were created. Set bootstrap admin credentials or enable demo users.")


# ââ Chunk operations âââââââââââââââââââââââââââââââââââââââââââââââââââââ #

def save_chunk(chunk_id: str, text: str, source: str, department: str,
               doc_type: str, chunk_index: int, page_num: int = None,
               uploaded_by: str = None):
    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO chunks
               (id, text, source, department, doc_type, chunk_index, page_num, uploaded_by, created_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (chunk_id, text, source, department, doc_type, chunk_index,
             page_num, uploaded_by, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()


def load_all_chunks() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM chunks").fetchall()
        return [dict(r) for r in rows]


def delete_chunks_by_source(source: str):
    with get_conn() as conn:
        conn.execute("DELETE FROM chunks WHERE source = ?", (source,))
        conn.commit()


def delete_all_chunks():
    with get_conn() as conn:
        conn.execute("DELETE FROM chunks")
        conn.commit()


def list_sources() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT source, department, doc_type, COUNT(*) as chunks,
               MAX(created_at) as uploaded_at, uploaded_by
               FROM chunks GROUP BY source"""
        ).fetchall()
        return [dict(r) for r in rows]


# ââ User operations ââââââââââââââââââââââââââââââââââââââââââââââââââââââ #

def get_user(username: str) -> dict | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? AND is_active = 1", (username,)
        ).fetchone()
        return dict(row) if row else None


def list_users() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, username, full_name, role, department, is_active, created_at FROM users"
        ).fetchall()
        return [dict(r) for r in rows]


def create_user(username: str, full_name: str, role: str,
                department: str, hashed_pw: str) -> bool:
    try:
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO users (username, full_name, role, department, hashed_pw, created_at)
                   VALUES (?,?,?,?,?,?)""",
                (username, full_name, role, department, hashed_pw,
                 datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False


# ââ Audit log ââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ #

def deactivate_user(username: str) -> bool:
    with get_conn() as conn:
        conn.execute("UPDATE users SET is_active = 0 WHERE username = ?", (username,))
        conn.commit()
    return True


def activate_user(username: str) -> bool:
    with get_conn() as conn:
        conn.execute("UPDATE users SET is_active = 1 WHERE username = ?", (username,))
        conn.commit()
    return True


def change_password(username: str, new_hashed_pw: str) -> bool:
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET hashed_pw = ? WHERE username = ?",
            (new_hashed_pw, username),
        )
        conn.commit()
    return True


def get_stats() -> dict:
    with get_conn() as conn:
        users      = conn.execute("SELECT COUNT(*) FROM users WHERE is_active=1").fetchone()[0]
        docs       = conn.execute("SELECT COUNT(DISTINCT source) FROM chunks").fetchone()[0]
        chunks     = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        queries    = conn.execute("SELECT COUNT(*) FROM audit_log WHERE action='ASK'").fetchone()[0]
        logins     = conn.execute("SELECT COUNT(*) FROM audit_log WHERE action='LOGIN'").fetchone()[0]
        last_query = conn.execute(
            "SELECT created_at FROM audit_log WHERE action='ASK' ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    return {
        "active_users": users,
        "documents_indexed": docs,
        "total_chunks": chunks,
        "total_queries": queries,
        "total_logins": logins,
        "last_query_at": last_query[0] if last_query else None,
    }


def log_action(username: str, action: str, detail: str = None):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO audit_log (username, action, detail, created_at) VALUES (?,?,?,?)",
            (username, action, detail, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()


def get_audit_log(limit: int = 100) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]
