"""Keep recent conversation turns in one local DuckDB file."""
import settings


def connect():
    import duckdb

    db = duckdb.connect(str(settings.DATA / "chat.duckdb"))
    db.execute("""
        CREATE TABLE IF NOT EXISTS turns (
            session_id VARCHAR, question VARCHAR, answer VARCHAR,
            created_at TIMESTAMP DEFAULT current_timestamp
        )
    """)
    return db


def remember(session_id, question, answer):
    with connect() as db:
        db.execute(
            "INSERT INTO turns (session_id, question, answer) VALUES (?, ?, ?)",
            [session_id, question, answer],
        )


def recent(session_id):
    with connect() as db:
        rows = db.execute("""
            SELECT question, answer FROM turns
            WHERE session_id = ? ORDER BY created_at DESC LIMIT ?
        """, [session_id, settings.HISTORY_TURNS]).fetchall()
    return list(reversed(rows))  # Give the model the oldest turn first.
