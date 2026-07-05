# RAG14

A single-file, fully local playground implementing **14 different Retrieval-Augmented Generation (RAG) strategies** on top of [Ollama](https://ollama.com) and [ChromaDB](https://www.trychroma.com/). Ingest your own documents, then query them through any of the 14 modes via CLI, an interactive REPL, or a built-in browser UI — no cloud API keys required.

## Features

- **14 RAG modes** in one script — compare retrieval strategies side by side on the same knowledge base.
- **Fully offline** — runs entirely against a local Ollama instance; no external API calls.
- **Multi-format ingestion** — TXT, Markdown, PDF, DOCX, images, and code files.
- **Hybrid retrieval** — dense vector search (Chroma) combined with BM25 keyword search and graph-based retrieval (NetworkX).
- **Three interfaces** — one-shot CLI queries, an interactive REPL, or a local browser UI (`--serve`).
- **Persisted vector store** — embeddings are saved to disk between runs.

## RAG Modes

| # | Mode | Description |
|---|------|-------------|
| 1 | Simple RAG | Baseline retrieve-then-generate |
| 2 | Simple RAG with memory | Adds conversational memory |
| 3 | Agentic RAG | Agent decides when/how to retrieve |
| 4 | Graph RAG | Retrieval over a knowledge graph |
| 5 | Self-RAG | Model critiques and refines its own retrieval |
| 6 | Branched RAG | Explores multiple retrieval branches |
| 7 | Multimodal RAG | Supports image input alongside text |
| 8 | Adaptive RAG | Routes queries to the best-fit strategy automatically |
| 9 | Speculative RAG | Drafts answers speculatively, then verifies |
| 10 | Corrective RAG (CRAG) | Detects and corrects poor retrievals |
| 11 | Modular RAG | Pluggable retriever + reranker modules |
| 12 | Naive RAG | Minimal retrieval, no enhancements |
| 13 | Advanced RAG | Adds query rewriting / reranking on top of naive |
| 14 | HyDE | Hypothetical Document Embeddings |

## Requirements

- Python 3.9+
- [Ollama](https://ollama.com) installed and running locally, with these models pulled:
  ```bash
  ollama pull llama3.2
  ollama pull nomic-embed-text
  ollama pull llava   # optional, only needed for multimodal mode
  ```

## Installation

```bash
pip install ollama chromadb rank_bm25 networkx
pip install pypdf python-docx          # optional: PDF / DOCX ingestion
pip install fastapi uvicorn            # optional: browser UI (--serve)
```

## Usage

### Ingest documents

```bash
python rag14.py --ingest ./my_docs
```

### One-shot query

```bash
python rag14.py --query "What is the refund policy?" --mode hyde
```

### Interactive REPL

```bash
python rag14.py
```
Inside the REPL:
```
/ingest <path>        Ingest a file or folder
/mode <name|num>      Switch RAG strategy (e.g. /mode 5, /mode hyde)
```

### Browser UI

```bash
python rag14.py --serve
```
Opens a local UI at `http://localhost:8000`.

## CLI Options

| Flag | Description |
|------|-------------|
| `--ingest PATH` | Ingest a file or folder, then exit (unless `--query` is also given) |
| `--mode NAME` | RAG strategy to use — number `1`–`14` or name (default: `simple`) |
| `--query TEXT` | One-shot question. If omitted, launches the interactive REPL |
| `--image PATH` | Attach an image to the query (multimodal mode only) |
| `--k N` | Number of chunks to retrieve (default: `4`) |
| `--detailed` | Give a long-form, detailed answer instead of a concise one |
| `--show-chunks` | Print retrieved chunk previews alongside the answer |
| `--retriever NAME` | Retriever module to use (modular mode only) |
| `--reranker NAME` | Reranker module to use (modular mode only) |
| `--serve` | Launch the browser UI instead of CLI/REPL |
| `--host HOST` | Host to bind the web UI to (default: `127.0.0.1`) |
| `--port PORT` | Port for the web UI (default: `8000`) |

## Configuration

Key settings can be edited at the top of `rag14.py`:

```python
CHAT_MODEL = "llama3.2"           # main generation model
EMBED_MODEL = "nomic-embed-text"  # embedding model
VISION_MODEL = "llava"            # multimodal mode only

CHROMA_DIR = "./rag14_chroma_db"  # persisted vector store
CHUNK_SIZE = 800                  # characters per chunk
CHUNK_OVERLAP = 120               # overlap between chunks
TOP_K = 4                         # default chunks retrieved
```

## How It Works

**1. Ingestion**
When you run `--ingest` or `/ingest`, the script walks the given file or folder and reads each document according to its type (plain text/Markdown directly, PDF via `pypdf`, DOCX via `python-docx`, images via the vision model, code files with a dedicated code-aware chunker). Prose content is split using a sliding-window chunker that snaps to sentence boundaries (`CHUNK_SIZE` / `CHUNK_OVERLAP`), while code is chunked separately to preserve logical structure.

**2. Indexing**
Each chunk is embedded locally using the `nomic-embed-text` model via Ollama and stored in a persisted Chroma collection (`CHROMA_DIR`) for dense vector search. In parallel, a BM25 index is built in memory for keyword-based retrieval, and a NetworkX graph is constructed linking related chunks/entities for Graph RAG. This indexing happens once per ingest and is reused across all 14 modes and future runs.

**3. Mode selection**
Each of the 14 RAG strategies is registered in a single `MODES` dictionary, addressable by number (`1`–`14`) or name (`simple`, `hyde`, `graph`, etc.). Picking a mode just selects which retrieval + generation function handles the query — the underlying store, embeddings, and indexes are shared.

**4. Retrieval**
Depending on the mode, retrieval may be:
- pure dense vector similarity search (Naive/Simple RAG),
- hybrid dense + BM25 (Modular/Advanced RAG),
- graph traversal over linked chunks (Graph RAG),
- a hypothetical-document embedding generated by the LLM first, then matched against the store (HyDE),
- or a multi-step process involving self-critique, branching, speculation, or correction before a final retrieval is settled on (Self-RAG, Branched RAG, Speculative RAG, Corrective RAG).

Adaptive RAG additionally classifies the incoming query and routes it to whichever underlying mode best fits the question type.

**5. Generation**
The retrieved chunks are assembled into a prompt and sent to the local `llama3.2` chat model via Ollama (or `llava` for multimodal queries with an attached image). The response is returned along with the source chunks used, and optionally previewed in full with `--show-chunks`.

**6. Interfaces**
The same pipeline is exposed three ways: a one-shot CLI query (`--query`), a stateful interactive REPL with `/ingest` and `/mode` commands, and a local FastAPI + Uvicorn web UI (`--serve`) that renders the mode list and lets you query from the browser at `http://localhost:8000`.

## License

Add your preferred license here.
