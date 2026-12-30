# What's for Dinner? — AI Agents Homework

A LangGraph chatbot with family-specific long-term memory, a fixed 12-recipe catalogue, and a Python recipe filter. The application, not the language model, owns the family ID and date.

[Open in Google Colab](https://colab.research.google.com/github/lamarsaheb/dinner-memory-agent/blob/main/Dinner_Memory.ipynb)

## Files
- `Dinner_Memory.ipynb` — standalone Colab workflow, graph, eight test cells, real restart instructions, and clearly labelled offline replay.
- `memory-design.md` / `prompt.md` / `reflection.md` — design, implementation prompt, five-sentence reflection.
- `agent.py`, `storage.py`, `recipes.json`, `scenarios.py` — runnable source and assignment fixtures.
- `test_agent.py` / `offline-results.txt` — local regression tests and observed scripted transcript.
- `local_postgres_validation.py` — optional separate-process PostgreSQL test for an environment permitting local DB sockets.

## Live run
1. Open the notebook. In Colab Secrets, configure `OPENAI_API_KEY` and `SUPABASE_DB_URI` (Supabase **Session pooler** PostgreSQL URI, not the HTTP API key). Enable notebook access.
2. Ensure the Supabase project is active. Setup creates its own private `dinner_homework` schema, enables RLS, and creates LangGraph PostgresStore/PostgresSaver tables. No actual credentials belong in source or outputs.
3. Run Setup A–D, then the test reset and T1–T5. Use only the fictional rina/dan test families for reset. Restart session; rerun Setup A–D, **do not run reset or T1–T5**, then T6–T8. Each test gets a unique checkpoint thread.
4. Capture the table editor screenshot (schema dinner_homework, table store, only fictional rows). Save executed notebook and screenshot to the repo. Never share credentials or real household data.

## Verification status
- Offline: T1–T8 passed with a scripted interpreter on the real graph, memory and tools; five additional checks cover boundary, unsafe clearance, duplicate writes, checkpoint family isolation and unsupported evidence.
- Live OpenAI and Supabase run, actual runtime-restart evidence, and Supabase screenshot are pending. The notebook does not claim they passed.
- Optional local PostgreSQL test was attempted but could not start the local server because the execution environment denied creation of a Unix socket.
- This is a classroom demonstration, not a food-allergy safety system.

Local regression: install `requirements.txt` and pytest; run `python -m pytest -q`. 
