"""Two independent Python processes using a temporary *local PostgreSQL* server.
The model is scripted; this tests the actual persistent LangGraph adapters.
Install optional pgserver first: pip install pgserver pytest
"""
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4

def worker(phase):
    from agent import make_graph, clear_store, show_store
    from storage import connect_storage
    from scenarios import run_case
    from test_agent import scripted
    pool, checkpointer, store = connect_storage(os.environ["LOCAL_TEST_DB_URI"])
    try:
        graph = make_graph(store, checkpointer, interpreter=scripted)
        if phase == "first":
            clear_store(store, "rina")
            clear_store(store, "dan")
            for i in range(1, 6):
                run_case(graph, store, i, os.environ["TEST_RUN_ID"])
        else:
            print("SECOND INDEPENDENT PYTHON PROCESS: persisted memory from first process")
            for i in range(6, 9):
                run_case(graph, store, i, os.environ["TEST_RUN_ID"])
            print("Final Rina store:")
            show_store(store, "rina")
            with pool.connection() as conn:
                rows = conn.execute("SELECT tablename, rowsecurity FROM pg_tables WHERE schemaname='dinner_homework' ORDER BY tablename").fetchall()
                assert rows and all(r["rowsecurity"] for r in rows)
                print("RLS enabled on every dinner_homework table.")
                assert conn.execute("SELECT count(*) AS n FROM checkpoints").fetchone()["n"] > 0
                print("PostgresSaver checkpoints persisted.")
    finally:
        pool.close()

if __name__ == "__main__":
    if len(sys.argv)>1:
        worker(sys.argv[1])
    else:
        import pgserver
        with TemporaryDirectory() as directory:
            server = pgserver.get_server(Path(directory)/"pgdata", cleanup_mode="delete")
            env = dict(os.environ, LOCAL_TEST_DB_URI=server.get_uri(), TEST_RUN_ID=uuid4().hex)
            for phase in ("first","second"):
                subprocess.run([sys.executable, __file__, phase], env=env, check=True)
            print("PASS: all eight scenarios across separate processes with local PostgreSQL; scripted model.")
