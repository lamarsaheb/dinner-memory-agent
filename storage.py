"""Persistent storage setup adapted from the provided starter.py."""
import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore

SCHEMA = "dinner_homework"

def connect_storage(db_uri):
    # The database credential is used only by psycopg; never printed or persisted in the repo.
    with psycopg.connect(db_uri, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(SCHEMA)))
    def configure(conn):
        conn.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(SCHEMA)))
    pool = ConnectionPool(
        conninfo=db_uri, open=False, min_size=1, max_size=4,
        check=ConnectionPool.check_connection, configure=configure,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    try:
        pool.open(wait=True, timeout=30)
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        store = PostgresStore(pool)
        store.setup()  # no index / embeddings
        with pool.connection() as conn:
            rows = conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = %s", (SCHEMA,)).fetchall()
            for row in rows:
                conn.execute(sql.SQL("ALTER TABLE {}.{} ENABLE ROW LEVEL SECURITY").format(
                    sql.Identifier(SCHEMA), sql.Identifier(row["tablename"])))
        return pool, checkpointer, store
    except Exception:
        pool.close()
        raise
