import json
import os
import sqlite3
from typing import Any, Dict, List, Optional


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(BASE_DIR, "outputs", "jobs.sqlite3")


def ensure_db() -> None:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                filename TEXT,
                status TEXT,
                created_at REAL,
                processed_at REAL,
                result_json TEXT
            )
            """
        )
        conn.commit()


def upsert_job(
    job_id: str,
    filename: str,
    status: str,
    created_at: float,
    processed_at: Optional[float] = None,
    result: Optional[Dict[str, Any]] = None,
) -> None:
    ensure_db()
    result_json = json.dumps(result, ensure_ascii=False) if result is not None else None
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO jobs (job_id, filename, status, created_at, processed_at, result_json)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                filename=excluded.filename,
                status=excluded.status,
                created_at=excluded.created_at,
                processed_at=excluded.processed_at,
                result_json=excluded.result_json
            """,
            (job_id, filename, status, created_at, processed_at, result_json),
        )
        conn.commit()


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    ensure_db()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "SELECT job_id, filename, status, created_at, processed_at, result_json FROM jobs WHERE job_id=?",
            (job_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        result = json.loads(row[5]) if row[5] else None
        return {
            "job_id": row[0],
            "filename": row[1],
            "status": row[2],
            "created_at": row[3],
            "processed_at": row[4],
            "result": result,
        }


def list_results(limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
    ensure_db()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            SELECT job_id, filename, status, created_at, processed_at, result_json
            FROM jobs
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        )
        out: List[Dict[str, Any]] = []
        for row in cur.fetchall():
            result = json.loads(row[5]) if row[5] else None
            out.append(
                {
                    "job_id": row[0],
                    "filename": row[1],
                    "status": row[2],
                    "created_at": row[3],
                    "processed_at": row[4],
                    "result": result,
                }
            )
        return out
