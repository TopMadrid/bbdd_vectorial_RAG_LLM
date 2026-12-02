# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Student workspace for a course on vector databases, LLMs and RAG ("Bases Vectoriales, LLM, RAG, IA"). It is not an application: it holds Jupyter notebooks for course sessions plus script copies of them. All content (comments, prints, markdown) is in Spanish — keep new content in Spanish to match. It is a git repo (only an initial commit; most session files are untracked). There is no build, lint or test setup.

## Layout and how the sessions fit together

- `recursos/` — course-provided exercise notebooks with blanks for the student to fill in (e.g. `productosbancariosESTUDIANTES.ipynb`: cosine similarity, L2 distance and dot product with NumPy over 3D vectors `A`, `B`, `C`; variables like `cos_AB`, `l2_AB`, `dot_AB` are printed but never assigned). Fill blanks so existing cells run; don't rewrite the provided scaffolding.
- `Jupyter_notebooks/` — the student's working notebooks, one per session. Each has a twin `.py` at the repo root with the same code:
  1. `chroma-estudiantes` — environment check: key from `.env`, `chromadb.Client()`, test collection `prueba_entorno`.
  2. `banco-andino` — collection `banco_andino_politicas_credito`, `upsert` of the documents, `collection.query(...)` with two in-domain and one out-of-domain question, and a matplotlib plot comparing distances.
  3. `datos-persistentes` (script: `datos-persistentes-banco-andino.py`) — `PersistentClient` + explicit `DefaultEmbeddingFunction`, collection `banco_andino_v1`, then reopens the client to show the data survived.
  4. `funcion-embedding-openai` — same flow with OpenAI embeddings in `./db_chroma_banco_andino_openai`. In progress: the `.py` only has imports so far.
- Every session reuses the same dataset: `documentos_banco_andino`, a list of `{"id", "texto"}` dicts with 5 Banco Andino credit policies, copied into each file (no shared module). The `imprimir_resultados(resultados, titulo)` helper, which unpacks `query()` results via `resultados["documents"][0]` etc., is also copied between files. When changing one copy, check whether the others should change too.

## Environment and running

- uv project: dependencies in `pyproject.toml` + `uv.lock`, environment in `.venv/`. Python is pinned to 3.12 via `.python-version` — keep it there. The system `python` is 3.15, which has no wheels for `numpy`/`chromadb` (pip tries to compile and fails with no C compiler). The notebooks' metadata names a `conda-env-anaconda3-py` kernel, but Anaconda is not installed.
- Add/remove dependencies with `uv add <pkg>` / `uv remove <pkg>`, never `uv pip install` (`uv sync` removes packages that aren't in `pyproject.toml`).
- `uv sync` — recreate the environment
- `uv run <script>.py` — run a script. In Git Bash, set `PYTHONIOENCODING=utf-8` first so the emoji prints don't fail.
- `uv run jupyter lab` — the default `python3` kernel there is the venv
- Headless notebook run: `uv run jupyter nbconvert --to notebook --execute <path>.ipynb --ExecutePreprocessor.kernel_name=python3 --output <out>.ipynb`
- In scripts, bare expressions such as `client` or `collection.peek()` show nothing (only notebooks display the last value); wrap them in `print()`.

## Chroma specifics

- Persistent stores use **relative paths**, resolved from the current working directory. Notebooks run from `Jupyter_notebooks/`, scripts from the repo root, so the same code writes to two different folders. Current stores at the root: `chroma_db/` (from `banco-andino.py`) and `db_chroma_banco_andino/` (from the persistence session). Delete a store folder to start a collection from scratch.
- Re-running is idempotent because the files use `collection.upsert`, not `add`. `upsert` never deletes, so a document removed from the Python list stays in a persisted collection until `collection.delete(ids=[...])` is called.
- No collection sets a distance metric, so Chroma uses its default (squared L2). The note printed by `imprimir_resultados` ("1-coseno de similitud") is therefore inaccurate. The metric is fixed when a collection is created; switching to cosine means deleting and re-creating the collection.
- A persisted collection must be reopened with the same embedding function it was built with (default vs. OpenAI); don't mix them in one store. The default embedding function downloads a local model on first use.

## Keys and secrets

- API keys live in `.env` at the repo root, read with `python-dotenv` as `dotenv_values(interpolate=False).get("ANTHROPIC_API_KEY")` (this searches parent folders, so notebooks in subfolders find it). The user wants keys taken ONLY from `.env`, never from OS environment variables: don't use `load_dotenv()`/`os.getenv()`, and pass the key explicitly to SDK clients (`anthropic.Anthropic(api_key=...)`, `OpenAI(api_key=...)`), since they otherwise fall back to the OS variable. The OpenAI key belongs in `.env` as `OPENAI_API_KEY`.
- `.env` holds real keys and is gitignored — don't read, print or copy it. Add every new variable to `.env.example` (the shareable template). Never hardcode a key in a script or notebook.
