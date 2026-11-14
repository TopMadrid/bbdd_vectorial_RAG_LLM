# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Student workspace for a course on vector databases, LLMs and RAG ("Bases Vectoriales, LLM, RAG, IA"). It is not an application: it holds Jupyter notebooks for course sessions plus scratch scripts. All content (comments, prints, markdown) is in Spanish — keep new content in Spanish to match. Not a git repository; there is no build, lint or test setup.

## Layout

- `recursos/` — course-provided exercise notebooks with blanks for the student to fill in. Example: `productosbancariosESTUDIANTES.ipynb` defines 3D vectors `A`, `B`, `C` (banking products scored on liquidity / capital safety / aggressive growth, values in 0–1) and expects the student to compute cosine similarity, Euclidean (L2) distance and dot product with NumPy (variables `cos_AB`, `l2_AB`, `dot_AB`, etc. are referenced by existing print cells but never assigned). Fill blanks so existing cells run; don't rewrite the provided scaffolding.
- `Jupyter_notebooks/` — the student's working notebooks. `chroma-estudiantes.ipynb` sets up the environment: installs `chromadb` and `openai`, stores an OpenAI key in an `api_key` variable, creates an in-memory `chromadb.Client()` and a test collection `prueba_entorno`.
- `chroma-estudiantes.py` (root) — a script copy of the Chroma setup notebook. It currently does not match the notebook: it uses `from chromadb import Chromadb` (no such class; the notebook correctly uses `import chromadb` / `chromadb.Client()`) and the client creation is indented inside the `else` branch.

## Environment and running

- This is a uv project: dependencies live in `pyproject.toml` + `uv.lock`, environment in `.venv/`. Python is pinned to 3.12 via `.python-version` — keep it there. The system `python` is 3.15, which has no wheels for `numpy`/`chromadb` (pip tries to compile and fails with no C compiler). The notebooks name the kernel `Python [conda env:anaconda3]`, but Anaconda is not installed.
- Add/remove dependencies with `uv add <pkg>` / `uv remove <pkg>`, never `uv pip install` (packages not in `pyproject.toml` get removed by `uv sync`). `openai` was deliberately removed — add it back only if a session actually calls the OpenAI API.
- Recreate the environment: `uv sync`
- Run the script: `uv run chroma-estudiantes.py` (in Git Bash, set `PYTHONIOENCODING=utf-8` so the emoji prints don't fail)
- Open JupyterLab: `uv run jupyter lab` (the default `python3` kernel there is the venv)
- Run a notebook headless: `uv run jupyter nbconvert --to notebook --execute <path>.ipynb --ExecutePreprocessor.kernel_name=python3 --output <out>.ipynb`

## Conventions

- API keys live in `.env` at the repo root (`ANTHROPIC_API_KEY=...`), read with `python-dotenv` as `dotenv_values(interpolate=False).get(...)` (searches parent folders, so notebooks in subfolders find it). The user wants keys taken ONLY from `.env`, never from OS environment variables: don't use `load_dotenv()`/`os.getenv()`, and pass the key explicitly to SDK clients (e.g. `anthropic.Anthropic(api_key=api_key)`), since they fall back to the OS variable otherwise. `.env` is gitignored and holds the user's real key — don't read, print or copy it. Add new variables to `.env.example` (the shareable template) as well. Never hardcode a key in a script or notebook.
- The notebooks' metadata names a `conda-env-anaconda3-py` kernel that doesn't exist here; headless runs need `--ExecutePreprocessor.kernel_name=python3`.
- Chroma is used in local/in-memory mode (`chromadb.Client()`), so collections don't persist between runs unless switched to `chromadb.PersistentClient(path=...)`.
