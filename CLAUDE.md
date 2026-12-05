# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Student workspace for a course on vector databases, LLMs and RAG ("Bases Vectoriales, LLM, RAG, IA"). It is not an application: it holds Jupyter notebooks for the course sessions plus script versions of them. All content (comments, prints, markdown) is in Spanish — keep new content in Spanish to match. There is no build, lint or test setup.

## Layout: three stages of the course

Each topic folder at the root holds the `.py` scripts; `Jupyter_notebooks/<same folder name>/` holds the notebook versions. A script and its notebook carry the same code, so when changing one, check whether the other should change too. Not every notebook has a script twin (e.g. `RAG-LLM.ipynb`).

1. **`Flujo-RAG-a-mano/`** — RAG built by hand with `chromadb` and the `openai` SDK, no framework. Sessions: environment check (`chroma-estudiantes`), in-memory collection + `query` + matplotlib distance plot (`banco-andino`), `PersistentClient` with Chroma's `DefaultEmbeddingFunction` (`datos-persistentes`), OpenAI embeddings (`funcion-embedding-openai`), and `SierraAzul_OpenAI.py`, which builds the same dataset in two stores (default embeddings vs. OpenAI) to compare results.
   - With OpenAI, embeddings are computed manually (`client_openai.embeddings.create(model="text-embedding-3-small")`) and passed as `upsert(embeddings=...)` / `query(query_embeddings=...)`; the collection itself has no OpenAI embedding function.
   - Datasets (`documentos_banco_andino`, Sierra Azul) are Python lists of `{"id", "texto"}` dicts copied into each file, and the `imprimir_resultados(...)` helper is also copied between files — there is no shared module.
2. **`langchain_practicas/`** — the same RAG flow with LangChain over a PDF: `PyPDFLoader` → `RecursiveCharacterTextSplitter` → `OpenAIEmbeddings` → `langchain_chroma.Chroma` → `as_retriever()` → LCEL chain `{"question": RunnablePassthrough(), "context": retriever | formatear_docs} | prompt | ChatOpenAI`. `LangChain.py` uses `documentos_todo_claro/`, `rag_langChain_nestle.py` uses `documentos_nestle/`.
3. **`pinecone_langchain/`** — Pinecone (cloud) instead of Chroma. `pinecone_langchain.py` creates index `indice-prueba` with Pinecone's integrated embedding model (`llama-text-embed-v2`, so no OpenAI embeddings) and `upsert_records`; `bayer.py` (in progress) combines LangChain + `PineconeVectorStore`. `langchain-pinecone` (latest 0.2.13) caps `pinecone<8` and Python `<3.14`, so `pyproject.toml` pins `pinecone<8` and `requires-python = ">=3.12,<3.14"` — don't raise either while it's a dependency, or `uv add`/`uv lock` stops resolving.

`recursos/` holds course-provided exercise notebooks with blanks for the student (e.g. `productosbancariosESTUDIANTES.ipynb`: cosine similarity, L2 and dot product with NumPy; variables like `cos_AB` are printed but never assigned). Fill the blanks so existing cells run; don't rewrite the provided scaffolding.

## Environment and running

- uv project: dependencies in `pyproject.toml` + `uv.lock`, environment in `.venv/`. Python is pinned to 3.12 via `.python-version` — keep it there. The system `python` is 3.15, which has no wheels for `numpy`/`chromadb`. Notebook metadata names a `conda-env-anaconda3-py` kernel, but Anaconda is not installed; use the venv's `python3` kernel.
- Add/remove dependencies with `uv add <pkg>` / `uv remove <pkg>`, never `uv pip install` (`uv sync` removes packages not in `pyproject.toml`).
- `uv sync` — recreate the environment after a clone.
- `uv run <folder>/<script>.py` — run a script. In Git Bash, set `PYTHONIOENCODING=utf-8` first so the emoji prints don't fail.
- `uv run jupyter lab` — notebooks.
- Headless notebook run: `uv run jupyter nbconvert --to notebook --execute <path>.ipynb --ExecutePreprocessor.kernel_name=python3 --output <out>.ipynb`
- In scripts, bare expressions such as `collection.peek()` show nothing; wrap them in `print()`.
- Running scripts that embed or call an LLM costs money (OpenAI) — to verify a change, prefer testing the part that changed in isolation (e.g. only the PDF loading) over running the whole script, unless the user asks.
- `langchain-community` (source of `PyPDFLoader`) is sunset and emits a `DeprecationWarning`; the user chose to keep using it.

## Vector store specifics

- **Paths.** The `Flujo-RAG-a-mano` scripts use relative store paths (`./db_chroma_...`), resolved from the current working directory: run from the repo root they write to the root folders (`chroma_db/`, `db_chroma_banco_andino*/`, `db_chroma_sierra_azul_*`), run from a notebook folder they write elsewhere. The LangChain scripts instead build paths from `Path(__file__).resolve().parent`, so their PDFs and stores (`langchain_practicas/db_*_langchain/`) resolve the same from anywhere — prefer that pattern for new scripts.
- **Re-runs.** Raw-Chroma files use `collection.upsert` with fixed ids, so re-running is idempotent (but `upsert` never deletes removed documents; use `collection.delete(ids=[...])`). The LangChain scripts call `vector_store.add_documents(my_splits)` without ids, which generates random UUIDs: **every re-run duplicates all chunks and re-pays the embeddings**. Delete the store folder before re-running, or pass fixed `ids=`.
- **Metric.** No collection sets a distance metric, so Chroma uses squared L2. The "1-coseno de similitud" note printed by `imprimir_resultados` is inaccurate. The metric is fixed at collection creation.
- **Embedding consistency.** A persisted store must be queried with the same embedding model it was built with (default vs. OpenAI); don't mix them in one collection. The default embedding function downloads a local model on first use.
- Some stores are gitignored and others (`db_chroma_sierra_azul_*`, `langchain_practicas/db_*`) are committed; check `.gitignore` before deleting or recreating one.

## Keys and secrets

- Keys live in `.env` at the repo root (`OPENAI_API_KEY`, `PINECONE_API_KEY`, `ANTHROPIC_API_KEY`), read with `dotenv_values(interpolate=False).get("...")` (searches parent folders, so subfolders find it). The user wants keys taken ONLY from `.env`, never from OS environment variables: don't use `load_dotenv()`/`os.getenv()`, and always pass the key explicitly — `OpenAI(api_key=...)`, `OpenAIEmbeddings(..., api_key=...)`, `ChatOpenAI(..., api_key=...)`, `Pinecone(api_key=...)` — since they otherwise fall back to the OS variable.
- `.env` holds real keys and is gitignored — don't read, print or copy it. Add every new variable to `.env.example` (the shareable template). Never hardcode a key in a script or notebook, and clear notebook outputs that show keys before committing.
