import sqlite3
import uuid
import sys
from datetime import datetime

DB_NAME = "tasks.db"


def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def add_task():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    task_id = str(uuid.uuid4())
    c.execute(
        "INSERT INTO tasks (id, status, created_at) VALUES (?, ?, ?)",
        (task_id, "pending", datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()
    print(f"dodano zadanie {task_id}")


if __name__ == "__main__":
    init_db()
    count = 1
    if len(sys.argv) > 1:
        try:
            count = int(sys.argv[1])
        except ValueError:
            pass
    for _ in range(count):
        add_task()
