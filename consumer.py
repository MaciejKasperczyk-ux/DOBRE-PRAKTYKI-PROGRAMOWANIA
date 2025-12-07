import sqlite3
import time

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


def get_and_claim_task():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute(
        "SELECT id FROM tasks WHERE status = ? ORDER BY created_at LIMIT 1",
        ("pending",),
    )
    row = c.fetchone()
    if row is None:
        conn.close()
        return None
    task_id = row[0]
    c.execute(
        "UPDATE tasks SET status = ? WHERE id = ? AND status = ?",
        ("in_progress", task_id, "pending"),
    )
    if c.rowcount == 0:
        conn.commit()
        conn.close()
        return None
    conn.commit()
    conn.close()
    return task_id


def mark_done(task_id):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute(
        "UPDATE tasks SET status = ? WHERE id = ? AND status = ?",
        ("done", task_id, "in_progress"),
    )
    conn.commit()
    conn.close()


def main():
    init_db()
    while True:
        task_id = get_and_claim_task()
        if task_id is None:
            time.sleep(5)
            continue
        print(f"start przetwarzania {task_id}")
        time.sleep(30)
        mark_done(task_id)
        print(f"koniec przetwarzania {task_id}")


if __name__ == "__main__":
    main()
