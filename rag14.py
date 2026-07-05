
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# ── third-party ──────────────────────────────────────────────────
try:
    import ollama
except ImportError:
    sys.exit("Missing dependency 'ollama'. Run: pip install ollama")

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
except ImportError:
    sys.exit("Missing dependency 'chromadb'. Run: pip install chromadb")

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    sys.exit("Missing dependency 'rank_bm25'. Run: pip install rank_bm25")

try:
    import networkx as nx
except ImportError:
    sys.exit("Missing dependency 'networkx'. Run: pip install networkx")

# Optional file-format readers — only required if you ingest that type.
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    import docx as docx_lib  # python-docx
except ImportError:
    docx_lib = None

# Optional — only required if you use --serve (the browser UI).
try:
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse
    import uvicorn
    _WEB_AVAILABLE = True
except ImportError:
    _WEB_AVAILABLE = False


# =================================================================
# CONFIG  (edit these to change models / behaviour)
# =================================================================

CHAT_MODEL = "llama3.2"          # main generation model
EMBED_MODEL = "nomic-embed-text"  # embedding model
VISION_MODEL = "llava"            # used only by Multimodal RAG (mode 7)

CHROMA_DIR = "./rag14_chroma_db"   # persisted vector store on disk
COLLECTION_NAME = "rag14_docs"

CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 120     # characters of overlap between chunks
TOP_K = 4               # default number of chunks to retrieve

OLLAMA_TIMEOUT_RETRIES = 2  # simple retry count for flaky local calls


# =================================================================
# SMALL UTILITIES
# =================================================================

def banner(text: str) -> None:
    print(f"\n{'─' * 70}\n{text}\n{'─' * 70}")


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Simple sliding-window character chunker with sentence-boundary snapping.
    Used for prose (txt/pdf/docx/image descriptions) — NOT for code, see chunk_code()."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        # try to snap to the end of a sentence within the window
        window = text[start:end]
        last_period = window.rfind(". ")
        if last_period > size * 0.5 and end < n:
            end = start + last_period + 1
        chunks.append(text[start:end].strip())
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


# Regexes that mark a "natural" boundary to split code on, per rough language family.
# Not a real parser — just enough to avoid slicing a function/class in half most of the time.
_CODE_BOUNDARY_PATTERN = re.compile(
    r"^\s*(def |class |async def |function |const \w+\s*=\s*\(|export |public |private |protected |"
    r"@\w+|//.*$|#.*$)",
)


def chunk_code(text: str, max_lines: int = 60) -> List[str]:
    """Code-aware chunker: splits on blank-line-preceded function/class boundaries
    so a chunk doesn't cut a function in half. Falls back to a flat line-window
    if the file has no recognisable boundaries (e.g. dense one-liners, minified code).
    Preserves original formatting/indentation (no whitespace collapsing, unlike chunk_text)."""
    lines = text.splitlines()
    if not lines:
        return []

    boundaries = [0]
    for i, line in enumerate(lines):
        if i > 0 and _CODE_BOUNDARY_PATTERN.match(line) and lines[i - 1].strip() == "":
            boundaries.append(i)
    boundaries.append(len(lines))

    raw_chunks: List[str] = []
    for start_i, end_i in zip(boundaries[:-1], boundaries[1:]):
        block = "\n".join(lines[start_i:end_i]).strip()
        if block:
            raw_chunks.append(block)

    # Merge tiny adjacent blocks and split any block that's still too long.
    merged: List[str] = []
    buffer = ""
    for block in raw_chunks:
        candidate = (buffer + "\n\n" + block).strip() if buffer else block
        if len(candidate.splitlines()) <= max_lines:
            buffer = candidate
        else:
            if buffer:
                merged.append(buffer)
            # block itself is too long on its own -> hard-split by line window
            block_lines = block.splitlines()
            for j in range(0, len(block_lines), max_lines):
                merged.append("\n".join(block_lines[j:j + max_lines]))
            buffer = ""
    if buffer:
        merged.append(buffer)

    return merged if merged else [text.strip()] if text.strip() else []


def safe_ollama_chat(messages: List[dict], model: str = CHAT_MODEL, **kwargs) -> str:
    """Wrapper around ollama.chat with basic retry, returns the text content."""
    last_err = None
    for attempt in range(OLLAMA_TIMEOUT_RETRIES + 1):
        try:
            resp = ollama.chat(model=model, messages=messages, **kwargs)
            return resp["message"]["content"].strip()
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(0.5)
    raise RuntimeError(
        f"Ollama chat call failed after retries (model={model}). "
        f"Is 'ollama serve' running and is the model pulled? "
        f"Underlying error: {last_err}"
    )


def safe_ollama_embed(text: str, model: str = EMBED_MODEL) -> List[float]:
    last_err = None
    for attempt in range(OLLAMA_TIMEOUT_RETRIES + 1):
        try:
            resp = ollama.embeddings(model=model, prompt=text)
            return resp["embedding"]
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(0.5)
    raise RuntimeError(
        f"Ollama embedding call failed after retries (model={model}). "
        f"Is 'ollama pull {model}' done? Underlying error: {last_err}"
    )


def llm(prompt: str, system: Optional[str] = None, model: str = CHAT_MODEL) -> str:
    """Convenience: single-turn prompt -> text."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return safe_ollama_chat(messages, model=model)


# =================================================================
# DOCUMENT LOADERS  (txt / pdf / docx / images)
# =================================================================

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
TEXT_EXTENSIONS = {".txt", ".md"}
CODE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".c", ".cpp", ".h", ".hpp",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".sql", ".sh", ".ps1",
    ".html", ".css", ".json", ".yaml", ".yml",
}


def load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_code(path: Path) -> str:
    """Read source code as-is — no whitespace normalisation, since indentation
    and exact formatting matter for understanding/fixing code."""
    return path.read_text(encoding="utf-8", errors="ignore")


def load_pdf(path: Path) -> str:
    if PdfReader is None:
        raise RuntimeError("pypdf not installed. Run: pip install pypdf")
    reader = PdfReader(str(path))
    parts = []
    for i, page in enumerate(reader.pages):
        try:
            parts.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001
            parts.append("")
    return "\n".join(parts)


def load_docx(path: Path) -> str:
    if docx_lib is None:
        raise RuntimeError("python-docx not installed. Run: pip install python-docx")
    document = docx_lib.Document(str(path))
    paras = [p.text for p in document.paragraphs if p.text.strip()]
    # also pull table text, since reports often hide content in tables
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    paras.append(cell.text)
    return "\n".join(paras)


def describe_image(path: Path) -> str:
    """Use a vision model (llava) to turn an image into a text description
    so it can be embedded and retrieved like any other chunk."""
    try:
        resp = ollama.chat(
            model=VISION_MODEL,
            messages=[{
                "role": "user",
                "content": "Describe this image in detail, including any visible text, "
                            "charts, diagrams, or data. Be factual and thorough.",
                "images": [str(path)],
            }],
        )
        return resp["message"]["content"].strip()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"Vision model call failed (model={VISION_MODEL}). "
            f"Run 'ollama pull {VISION_MODEL}' for multimodal mode. Error: {e}"
        )


def load_document(path: Path) -> Tuple[str, str]:
    """Returns (raw_text, doc_type) for a given file path."""
    ext = path.suffix.lower()
    if ext in CODE_EXTENSIONS:
        return load_code(path), "code"
    if ext in TEXT_EXTENSIONS:
        return load_txt(path), "text"
    if ext == ".pdf":
        return load_pdf(path), "pdf"
    if ext == ".docx":
        return load_docx(path), "docx"
    if ext in IMAGE_EXTENSIONS:
        return describe_image(path), "image"
    raise ValueError(f"Unsupported file type: {ext} ({path.name})")


def discover_files(root: Path) -> List[Path]:
    """Recursively find ingestible files under a path (or return the single file)."""
    supported = TEXT_EXTENSIONS | {".pdf", ".docx"} | IMAGE_EXTENSIONS | CODE_EXTENSIONS
    if root.is_file():
        return [root] if root.suffix.lower() in supported else []
    files = []
    skip_dirs = {"node_modules", ".git", "__pycache__", "venv", ".venv", "dist", "build"}
    for p in root.rglob("*"):
        if any(part in skip_dirs for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in supported:
            files.append(p)
    return sorted(files)


# =================================================================
# SHARED STORE  (Chroma vector index + BM25 keyword index + entity graph)
#
# All 14 RAG modes read from THIS one store. Ingest once, switch modes
# freely — no mode re-ingests or duplicates data.
# =================================================================

@dataclass
class Chunk:
    id: str
    text: str
    source: str
    doc_type: str


class Store:
    def __init__(self, persist_dir: str = CHROMA_DIR, collection_name: str = COLLECTION_NAME):
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(collection_name)
        self._chunks: Dict[str, Chunk] = {}
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: List[str] = []
        self.graph = nx.DiGraph()
        self._load_existing_into_memory()

    # -- bookkeeping -----------------------------------------------------
    def _load_existing_into_memory(self) -> None:
        """Pull whatever's already in Chroma (from a previous run) into the
        in-process caches (BM25 needs raw text; graph is rebuilt from chunks)."""
        try:
            data = self.collection.get(include=["documents", "metadatas"])
        except Exception:  # noqa: BLE001
            return
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        for cid, doc, meta in zip(ids, docs, metas):
            self._chunks[cid] = Chunk(
                id=cid, text=doc,
                source=(meta or {}).get("source", "unknown"),
                doc_type=(meta or {}).get("doc_type", "text"),
            )
        if self._chunks:
            self._rebuild_bm25()
            self._rebuild_graph()

    def _rebuild_bm25(self) -> None:
        self._bm25_ids = list(self._chunks.keys())
        tokenized = [self._chunks[cid].text.lower().split() for cid in self._bm25_ids]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def _rebuild_graph(self) -> None:
        """Very lightweight entity graph: capitalised multi-word phrases and
        proper nouns per chunk become nodes; chunks sharing an entity get an edge.
        This is intentionally simple (no external NER model) but real and useful
        for the Graph RAG mode's traversal."""
        self.graph = nx.DiGraph()
        entity_pattern = re.compile(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2})\b")
        for cid, chunk in self._chunks.items():
            entities = set(entity_pattern.findall(chunk.text))
            entities = {e for e in entities if len(e) > 2}
            self.graph.add_node(cid, type="chunk", source=chunk.source)
            for ent in entities:
                if not self.graph.has_node(ent):
                    self.graph.add_node(ent, type="entity")
                self.graph.add_edge(ent, cid)
                self.graph.add_edge(cid, ent)

    # -- ingestion ---------------------------------------------------------
    def add_document(self, path: Path) -> int:
        """Loads, chunks, embeds, and stores one file. Returns #chunks added."""
        raw_text, doc_type = load_document(path)
        pieces = chunk_code(raw_text) if doc_type == "code" else chunk_text(raw_text)
        if not pieces:
            return 0
        ids, embeddings, metadatas, documents = [], [], [], []
        for piece in pieces:
            cid = str(uuid.uuid4())
            emb = safe_ollama_embed(piece)
            ids.append(cid)
            embeddings.append(emb)
            metadatas.append({"source": str(path.name), "doc_type": doc_type})
            documents.append(piece)
            self._chunks[cid] = Chunk(id=cid, text=piece, source=str(path.name), doc_type=doc_type)
        self.collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)
        self._rebuild_bm25()
        self._rebuild_graph()
        return len(pieces)

    def ingest_path(self, root: str) -> Dict[str, Any]:
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"Path does not exist: {root}")
        files = discover_files(root_path)
        if not files:
            raise ValueError(f"No supported files found under: {root}")
        results = {"files": 0, "chunks": 0, "errors": []}
        for f in files:
            try:
                n = self.add_document(f)
                results["files"] += 1
                results["chunks"] += n
                print(f"  ✓ {f.name} → {n} chunks")
            except Exception as e:  # noqa: BLE001
                results["errors"].append(f"{f.name}: {e}")
                print(f"  ✗ {f.name} failed: {e}")
        return results

    def is_empty(self) -> bool:
        return len(self._chunks) == 0

    def stats(self) -> Dict[str, Any]:
        sources = {}
        for c in self._chunks.values():
            sources[c.source] = sources.get(c.source, 0) + 1
        return {"total_chunks": len(self._chunks), "sources": sources}

    # -- retrieval -----------------------------------------------------
    def vector_search(self, query: str, k: int = TOP_K, query_embedding: Optional[List[float]] = None) -> List[Chunk]:
        if self.is_empty():
            return []
        emb = query_embedding if query_embedding is not None else safe_ollama_embed(query)
        res = self.collection.query(query_embeddings=[emb], n_results=min(k, len(self._chunks)))
        ids = res.get("ids", [[]])[0]
        return [self._chunks[i] for i in ids if i in self._chunks]

    def keyword_search(self, query: str, k: int = TOP_K) -> List[Chunk]:
        if self._bm25 is None or self.is_empty():
            return []
        scores = self._bm25.get_scores(query.lower().split())
        ranked = sorted(zip(self._bm25_ids, scores), key=lambda x: x[1], reverse=True)
        return [self._chunks[cid] for cid, score in ranked[:k] if score > 0]

    def hybrid_search(self, query: str, k: int = TOP_K) -> List[Chunk]:
        """Merge vector + keyword results, de-duplicated, vector-first ranking."""
        vec_results = self.vector_search(query, k=k)
        kw_results = self.keyword_search(query, k=k)
        seen = set()
        merged = []
        for c in vec_results + kw_results:
            if c.id not in seen:
                seen.add(c.id)
                merged.append(c)
        return merged[:k]

    def graph_search(self, query: str, k: int = TOP_K) -> List[Chunk]:
        """Entity-anchored traversal: find entities mentioned in the query that
        exist in the graph, then pull chunks connected to those entities
        (1-hop), falling back to vector search to fill any remaining slots."""
        if self.graph.number_of_nodes() == 0:
            return self.vector_search(query, k=k)
        query_words = set(re.findall(r"\b[A-Za-z]+\b", query))
        matched_entities = [
            n for n, d in self.graph.nodes(data=True)
            if d.get("type") == "entity" and any(w.lower() in n.lower() for w in query_words if len(w) > 2)
        ]
        chunk_ids: List[str] = []
        for ent in matched_entities:
            for neighbor in self.graph.successors(ent):
                if neighbor in self._chunks and neighbor not in chunk_ids:
                    chunk_ids.append(neighbor)
        results = [self._chunks[cid] for cid in chunk_ids[:k]]
        if len(results) < k:
            for c in self.vector_search(query, k=k):
                if c.id not in chunk_ids:
                    results.append(c)
                if len(results) >= k:
                    break
        return results[:k]


# =================================================================
# CONVERSATION MEMORY  (used by Simple RAG + memory, Agentic, Adaptive)
# =================================================================

class Memory:
    """Plain rolling window of (user, assistant) turns. Kept simple and
    inspectable on purpose — no hidden state, no summarisation magic
    unless you call summarize() yourself."""

    def __init__(self, max_turns: int = 8):
        self.max_turns = max_turns
        self.turns: List[Tuple[str, str]] = []

    def add(self, user_msg: str, assistant_msg: str) -> None:
        self.turns.append((user_msg, assistant_msg))
        self.turns = self.turns[-self.max_turns:]

    def as_text(self) -> str:
        if not self.turns:
            return "(no previous conversation)"
        lines = []
        for u, a in self.turns:
            lines.append(f"User: {u}\nAssistant: {a}")
        return "\n".join(lines)

    def clear(self) -> None:
        self.turns = []


def format_context(chunks: List[Chunk]) -> str:
    if not chunks:
        return "(no relevant context found)"
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f"[{i}] (source: {c.source})\n{c.text}")
    return "\n\n".join(parts)


def cite_sources(chunks: List[Chunk]) -> str:
    if not chunks:
        return "none"
    seen = []
    for c in chunks:
        if c.source not in seen:
            seen.append(c.source)
    return ", ".join(seen)


# =================================================================
# STRATEGY 12 — NAIVE RAG
# Bare minimum baseline: fixed top-1 chunk, no reranking, no chunk
# overlap consideration, no source citation. Useful as a "what we're
# improving on" comparison point.
# =================================================================

def mode_naive_rag(store: Store, query: str, memory: Memory, detailed: bool = False, **kwargs) -> Dict[str, Any]:
    chunks = store.vector_search(query, k=1)
    context = chunks[0].text if chunks else "(no context found)"
    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    if detailed:
        prompt += " (Give a detailed, long-form answer with reasoning.)"
    answer = llm(prompt)
    return {"answer": answer, "chunks_used": chunks, "notes": "top-1 chunk only, no reranking"}


# =================================================================
# STRATEGY 1 — SIMPLE RAG (original)
# Embed query -> retrieve top-k -> stuff into prompt -> generate.
# This is the textbook baseline RAG loop, done properly (top-k,
# explicit citation instruction, grounding instruction).
# =================================================================

# =================================================================
# DYNAMIC SYSTEM PROMPT
# Every mode calls build_system_prompt(...) instead of using a fixed
# string, so two cross-cutting toggles apply uniformly everywhere:
#   - detailed=True   -> long-form, thorough answers (not a 15th mode,
#                         just a flag any mode can be run with)
#   - code detection   -> if the question or retrieved chunks look like
#                         code/debugging, switch to a code-reviewer
#                         persona that gives a concrete diagnosis + fix
# =================================================================

_CODE_QUESTION_WORDS = (
    "fix", "bug", "error", "exception", "traceback", "debug", "solution",
    "broken", "crash", "fails", "failing", "not working", "doesn't work",
    "wrong", "issue", "refactor", "optimize", "optimise",
)


def is_code_question(query: str) -> bool:
    ql = query.lower()
    return any(w in ql for w in _CODE_QUESTION_WORDS)


def chunks_contain_code(chunks: List["Chunk"]) -> bool:
    return any(c.doc_type == "code" for c in chunks)


def build_system_prompt(chunks: Optional[List["Chunk"]] = None, detailed: bool = False) -> str:
    chunks = chunks or []
    code_mode = chunks_contain_code(chunks)

    if code_mode:
        base = (
            "You are an expert software engineer reviewing the provided source code "
            "context to help solve a real problem. Identify the specific bug, error, "
            "or issue. Explain the root cause, then provide a CONCRETE corrected code "
            "block (not just a description) that fixes it. Reference exact source "
            "filenames/sources from the numbered context when relevant."
        )
    else:
        base = (
            "You are a helpful assistant that answers questions using ONLY the provided "
            "context. If the context does not contain the answer, say so clearly instead "
            "of guessing. Cite which numbered source(s) you used."
        )

    if detailed:
        base += (
            " Give a DETAILED, long-form answer: explain your reasoning step by step, "
            "cover edge cases or caveats where relevant, and use examples to illustrate "
            "points. Do not artificially shorten the answer — thoroughness is preferred "
            "over brevity for this request."
        )

    return base


# Kept for any external code that imported the old constant name; prefer
# build_system_prompt(...) in new code so detailed/code-mode toggles apply.
SIMPLE_RAG_SYSTEM = build_system_prompt()


def mode_simple_rag(store: Store, query: str, memory: Memory, k: int = TOP_K, detailed: bool = False, **kwargs) -> Dict[str, Any]:
    chunks = store.vector_search(query, k=k)
    context = format_context(chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {query}"
    answer = llm(prompt, system=build_system_prompt(chunks, detailed))
    return {"answer": answer, "chunks_used": chunks}


# =================================================================
# STRATEGY 2 — SIMPLE RAG WITH MEMORY
# Same as Simple RAG, but conversation history is injected so
# follow-up questions ("what about the second one?") resolve correctly.
# =================================================================

def mode_simple_rag_memory(store: Store, query: str, memory: Memory, k: int = TOP_K, detailed: bool = False, **kwargs) -> Dict[str, Any]:
    chunks = store.vector_search(query, k=k)
    context = format_context(chunks)
    prompt = (
        f"Conversation so far:\n{memory.as_text()}\n\n"
        f"Context for the current question:\n{context}\n\n"
        f"Current question: {query}"
    )
    system = build_system_prompt(chunks, detailed) + " Use the conversation history to resolve pronouns or follow-ups."
    answer = llm(prompt, system=system)
    return {"answer": answer, "chunks_used": chunks}


# =================================================================
# STRATEGY 13 — ADVANCED RAG
# Query rewriting (clean up ambiguous/short queries) -> hybrid search
# (vector + BM25 keyword) -> LLM-based reranking of the merged pool ->
# generation. This is what "Simple RAG" should grow into for real use.
# =================================================================

def _rewrite_query(query: str, memory: Memory) -> str:
    prompt = (
        f"Conversation history:\n{memory.as_text()}\n\n"
        f"Original user query: \"{query}\"\n\n"
        "Rewrite this as a single, fully self-contained search query optimised for "
        "retrieval (resolve pronouns, expand abbreviations if obvious). "
        "Reply with ONLY the rewritten query, nothing else."
    )
    rewritten = llm(prompt)
    return rewritten.strip().strip('"')


def _llm_rerank(query: str, chunks: List[Chunk], top_n: int) -> List[Chunk]:
    if len(chunks) <= top_n:
        return chunks
    listing = "\n".join(f"{i}. {c.text[:300]}" for i, c in enumerate(chunks))
    prompt = (
        f"Query: {query}\n\nCandidate passages:\n{listing}\n\n"
        f"Return the indices of the {top_n} MOST relevant passages to the query, "
        f"most relevant first, as a comma-separated list of numbers only (e.g. 2,0,5)."
    )
    raw = llm(prompt)
    indices = [int(x) for x in re.findall(r"\d+", raw)][:top_n]
    valid = [i for i in indices if 0 <= i < len(chunks)]
    if not valid:
        return chunks[:top_n]
    return [chunks[i] for i in valid]


def mode_advanced_rag(store: Store, query: str, memory: Memory, k: int = TOP_K, detailed: bool = False, **kwargs) -> Dict[str, Any]:
    rewritten = _rewrite_query(query, memory) if memory.turns else query
    candidates = store.hybrid_search(rewritten, k=k * 3)
    reranked = _llm_rerank(rewritten, candidates, top_n=k)
    context = format_context(reranked)
    prompt = f"Context:\n{context}\n\nQuestion: {query}"
    answer = llm(prompt, system=build_system_prompt(reranked, detailed))
    return {
        "answer": answer, "chunks_used": reranked,
        "notes": f"rewritten query: \"{rewritten}\"",
    }


# =================================================================
# STRATEGY 14 — HyDE (Hypothetical Document Embedding)
# Ask the LLM to write a hypothetical, plausible-sounding answer to the
# question FIRST (no retrieval), embed THAT, and retrieve using its
# embedding instead of the raw query's. Works well for queries phrased
# very differently from how the source documents are written.
# =================================================================

def mode_hyde(store: Store, query: str, memory: Memory, k: int = TOP_K, detailed: bool = False, **kwargs) -> Dict[str, Any]:
    hypothetical = llm(
        f"Write a short, plausible passage (3-5 sentences) that would answer this "
        f"question, as if it came directly from a reference document. "
        f"Do not say you're unsure — just write the hypothetical passage.\n\nQuestion: {query}"
    )
    hyde_embedding = safe_ollama_embed(hypothetical)
    chunks = store.vector_search(query, k=k, query_embedding=hyde_embedding)
    context = format_context(chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {query}"
    answer = llm(prompt, system=build_system_prompt(chunks, detailed))
    return {"answer": answer, "chunks_used": chunks, "notes": f"hypothetical doc: \"{hypothetical[:150]}...\""}


# =================================================================
# STRATEGY 6 — BRANCHED RAG
# Decompose a complex query into independent sub-questions, retrieve
# for EACH sub-question separately (its own "branch"), then synthesise
# a final answer that draws on all branches. Good for multi-part
# questions like "Compare X and Y" or "What are the causes and effects of Z".
# =================================================================

def _decompose_query(query: str) -> List[str]:
    prompt = (
        f"Question: \"{query}\"\n\n"
        "If this question has multiple independent parts (e.g. a comparison, "
        "a list of causes AND effects, multiple sub-topics), break it into "
        "2-4 standalone sub-questions, one per line, no numbering. "
        "If it is already a single simple question, reply with just that one question."
    )
    raw = llm(prompt)
    sub_qs = [line.strip("-•* ").strip() for line in raw.splitlines() if line.strip()]
    return sub_qs[:4] if sub_qs else [query]


def mode_branched_rag(store: Store, query: str, memory: Memory, k: int = TOP_K, detailed: bool = False, **kwargs) -> Dict[str, Any]:
    sub_questions = _decompose_query(query)
    branches = []
    all_chunks: List[Chunk] = []
    for sq in sub_questions:
        chunks = store.vector_search(sq, k=max(2, k // max(1, len(sub_questions))))
        branches.append((sq, chunks))
        all_chunks.extend(chunks)
    branch_text = "\n\n".join(
        f"Sub-question: {sq}\nRetrieved context:\n{format_context(chunks)}"
        for sq, chunks in branches
    )
    prompt = (
        f"Original question: {query}\n\n"
        f"Research was done in branches:\n{branch_text}\n\n"
        "Synthesise ONE coherent final answer to the original question using "
        "the branch findings above."
    )
    answer = llm(prompt, system=build_system_prompt(all_chunks, detailed))
    return {
        "answer": answer, "chunks_used": all_chunks,
        "notes": f"sub-questions: {sub_questions}",
    }


# =================================================================
# STRATEGY 4 — GRAPH RAG
# Builds a lightweight entity graph at ingest time (Store._rebuild_graph)
# and retrieves by traversing entity -> chunk -> entity connections
# instead of pure vector similarity, which captures relationships
# vector search alone misses (e.g. "who is connected to X").
# =================================================================

def mode_graph_rag(store: Store, query: str, memory: Memory, k: int = TOP_K, detailed: bool = False, **kwargs) -> Dict[str, Any]:
    chunks = store.graph_search(query, k=k)
    context = format_context(chunks)
    prompt = f"Context (retrieved via entity-graph traversal):\n{context}\n\nQuestion: {query}"
    answer = llm(prompt, system=build_system_prompt(chunks, detailed))
    return {"answer": answer, "chunks_used": chunks, "notes": "retrieved via entity graph traversal"}


# =================================================================
# STRATEGY 9 — SPECULATIVE RAG
# A fast "drafter" pass answers immediately from a SMALL retrieval set
# (low latency). A slower "verifier" pass then checks the draft against
# a LARGER retrieval set and corrects it if needed. Mirrors speculative
# decoding's draft-then-verify idea, applied to RAG instead of tokens.
# =================================================================

def mode_speculative_rag(store: Store, query: str, memory: Memory, k: int = TOP_K, detailed: bool = False, **kwargs) -> Dict[str, Any]:
    # Draft: fast, narrow retrieval (k=1), short generation
    draft_chunks = store.vector_search(query, k=1)
    draft_prompt = f"Context:\n{format_context(draft_chunks)}\n\nQuestion: {query}\nGive a brief draft answer."
    draft_answer = llm(draft_prompt)

    # Verify: wider retrieval, check + correct the draft
    verify_chunks = store.vector_search(query, k=k * 2)
    verify_prompt = (
        f"Draft answer to verify: \"{draft_answer}\"\n\n"
        f"Question: {query}\n\n"
        f"Full context:\n{format_context(verify_chunks)}\n\n"
        "Check the draft answer against this fuller context. If it is correct and "
        "complete, restate it cleanly. If it is wrong, incomplete, or unsupported "
        "by the context, correct it. Output only the final, verified answer."
    )
    final_answer = llm(verify_prompt, system=build_system_prompt(verify_chunks, detailed))
    return {
        "answer": final_answer, "chunks_used": verify_chunks,
        "notes": f"draft was: \"{draft_answer[:150]}...\"",
    }


# =================================================================
# STRATEGY 10 — CORRECTIVE RAG (CRAG)
# Grade each retrieved chunk for relevance. If most are irrelevant,
# rewrite the query and retry retrieval (instead of blindly answering
# from bad context). Falls back to "I don't have enough information"
# if even the retry comes up empty/irrelevant.
# =================================================================

def _grade_relevance(query: str, chunk: Chunk) -> bool:
    prompt = (
        f"Question: {query}\nPassage: {chunk.text[:500]}\n\n"
        "Is this passage relevant and useful for answering the question? "
        "Reply with exactly one word: YES or NO."
    )
    verdict = llm(prompt).strip().upper()
    return verdict.startswith("Y")


def mode_corrective_rag(store: Store, query: str, memory: Memory, k: int = TOP_K, detailed: bool = False, **kwargs) -> Dict[str, Any]:
    chunks = store.vector_search(query, k=k)
    graded = [(c, _grade_relevance(query, c)) for c in chunks]
    relevant = [c for c, ok in graded if ok]

    notes = f"{len(relevant)}/{len(chunks)} chunks graded relevant"
    if len(relevant) < max(1, len(chunks) // 2):
        # Most retrieved chunks were judged irrelevant -> rewrite & retry once.
        rewritten = _rewrite_query(query, memory)
        retry_chunks = store.hybrid_search(rewritten, k=k)
        retry_graded = [(c, _grade_relevance(query, c)) for c in retry_chunks]
        retry_relevant = [c for c, ok in retry_graded if ok]
        notes += f"; low relevance triggered retry with rewritten query \"{rewritten}\" -> {len(retry_relevant)} relevant"
        relevant = retry_relevant or relevant  # keep original if retry also fails

    if not relevant:
        return {
            "answer": "I don't have enough relevant information in the knowledge base to answer this confidently.",
            "chunks_used": [], "notes": notes,
        }

    context = format_context(relevant)
    prompt = f"Context (pre-filtered for relevance):\n{context}\n\nQuestion: {query}"
    answer = llm(prompt, system=build_system_prompt(relevant, detailed))
    return {"answer": answer, "chunks_used": relevant, "notes": notes}


# =================================================================
# STRATEGY 5 — SELF-RAG
# The model decides FOR ITSELF whether retrieval is even needed, then
# after drafting an answer, critiques its own answer for groundedness
# and either keeps it or retries with different/more context.
# =================================================================

def _needs_retrieval(query: str) -> bool:
    prompt = (
        f"Question: \"{query}\"\n\n"
        "Does answering this well require looking up specific facts from a "
        "knowledge base (vs. something answerable from general reasoning/greetings/opinions)? "
        "Reply with exactly one word: YES or NO."
    )
    return llm(prompt).strip().upper().startswith("Y")


def _self_critique_grounded(query: str, answer: str, context: str) -> bool:
    prompt = (
        f"Context:\n{context}\n\nQuestion: {query}\nProposed answer: {answer}\n\n"
        "Is the proposed answer FULLY supported by the context (no invented facts)? "
        "Reply with exactly one word: YES or NO."
    )
    return llm(prompt).strip().upper().startswith("Y")


def mode_self_rag(store: Store, query: str, memory: Memory, k: int = TOP_K, detailed: bool = False, **kwargs) -> Dict[str, Any]:
    if not _needs_retrieval(query):
        system = "Answer directly and concisely." if not detailed else "Answer directly, but in detail, with reasoning and examples."
        answer = llm(query, system=system)
        return {"answer": answer, "chunks_used": [], "notes": "self-decided: no retrieval needed"}

    chunks = store.vector_search(query, k=k)
    context = format_context(chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {query}"
    answer = llm(prompt, system=build_system_prompt(chunks, detailed))

    grounded = _self_critique_grounded(query, answer, context)
    notes = "self-critique: grounded on first pass"
    if not grounded:
        # Retry once with a wider net and an explicit grounding instruction.
        wider_chunks = store.vector_search(query, k=k * 2)
        wider_context = format_context(wider_chunks)
        retry_prompt = (
            f"Context:\n{wider_context}\n\nQuestion: {query}\n\n"
            "Your previous attempt may have included unsupported claims. "
            "Answer again using ONLY what's explicitly stated in this context, "
            "and say what's missing if the context is incomplete."
        )
        answer = llm(retry_prompt, system=build_system_prompt(wider_chunks, detailed))
        chunks = wider_chunks
        notes = "self-critique: first pass ungrounded, retried with wider context"

    return {"answer": answer, "chunks_used": chunks, "notes": notes}


# =================================================================
# STRATEGY 11 — MODULAR RAG
# Explicit pipeline of independently swappable modules: retriever ->
# reranker -> generator. Demonstrates the "modular" philosophy by
# literally letting you pass different functions in for each stage.
# =================================================================

RETRIEVER_MODULES: Dict[str, Callable[[Store, str, int], List[Chunk]]] = {
    "vector": lambda store, q, k: store.vector_search(q, k=k),
    "keyword": lambda store, q, k: store.keyword_search(q, k=k),
    "hybrid": lambda store, q, k: store.hybrid_search(q, k=k),
    "graph": lambda store, q, k: store.graph_search(q, k=k),
}

RERANKER_MODULES: Dict[str, Callable[[str, List[Chunk], int], List[Chunk]]] = {
    "none": lambda q, chunks, k: chunks[:k],
    "llm": _llm_rerank,
}


def mode_modular_rag(
    store: Store, query: str, memory: Memory, k: int = TOP_K,
    retriever: str = "hybrid", reranker: str = "llm", detailed: bool = False, **kwargs,
) -> Dict[str, Any]:
    retrieve_fn = RETRIEVER_MODULES.get(retriever, RETRIEVER_MODULES["hybrid"])
    rerank_fn = RERANKER_MODULES.get(reranker, RERANKER_MODULES["none"])

    candidates = retrieve_fn(store, query, k * 2)
    final_chunks = rerank_fn(query, candidates, k)
    context = format_context(final_chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {query}"
    answer = llm(prompt, system=build_system_prompt(final_chunks, detailed))
    return {
        "answer": answer, "chunks_used": final_chunks,
        "notes": f"modules used: retriever={retriever}, reranker={reranker}",
    }


# =================================================================
# STRATEGY 3 — AGENTIC RAG
# The LLM acts as an agent that can choose actions in a loop:
# SEARCH("query") to retrieve more, or ANSWER("...") to finish. This
# lets it issue multiple, refined retrieval calls for hard questions
# instead of a single fixed retrieval step.
# =================================================================

AGENTIC_MAX_STEPS = 4

AGENTIC_SYSTEM = (
    "You are an agent that answers questions by searching a knowledge base. "
    "At each step, respond with EXACTLY ONE of:\n"
    "  SEARCH: <a specific search query>\n"
    "  ANSWER: <your final answer>\n"
    "Use SEARCH when you need more/different information than what you've seen. "
    "Use ANSWER only once you have enough information to answer well. "
    "Do not search more than necessary."
)


def mode_agentic_rag(store: Store, query: str, memory: Memory, k: int = TOP_K, detailed: bool = False, **kwargs) -> Dict[str, Any]:
    transcript = [f"Question: {query}"]
    all_chunks: List[Chunk] = []
    actions_log = []

    def _expand_if_detailed(short_answer: str) -> str:
        """The SEARCH/ANSWER protocol needs short, parseable model output, so
        'detailed' is applied as a separate expansion pass AFTER an answer is
        decided, rather than relaxing the protocol prompt itself."""
        if not detailed:
            return short_answer
        return llm(
            f"Expand this answer into a detailed, long-form response with full "
            f"reasoning, using the gathered context below where helpful.\n\n"
            f"Original question: {query}\nShort answer: {short_answer}\n\n"
            f"Gathered context:\n{format_context(all_chunks)}",
            system=build_system_prompt(all_chunks, detailed=True),
        )

    for step in range(AGENTIC_MAX_STEPS):
        agent_prompt = "\n".join(transcript) + "\n\nWhat is your next action?"
        decision = llm(agent_prompt, system=AGENTIC_SYSTEM)

        if decision.upper().startswith("ANSWER:"):
            final = decision.split(":", 1)[1].strip()
            actions_log.append("ANSWER")
            final = _expand_if_detailed(final)
            return {"answer": final, "chunks_used": all_chunks, "notes": f"agent steps: {actions_log}"}

        if decision.upper().startswith("SEARCH:"):
            search_q = decision.split(":", 1)[1].strip()
            actions_log.append(f"SEARCH({search_q})")
            chunks = store.vector_search(search_q, k=k)
            all_chunks.extend(c for c in chunks if c.id not in {x.id for x in all_chunks})
            transcript.append(f"Action: SEARCH: {search_q}")
            transcript.append(f"Results:\n{format_context(chunks)}")
        else:
            # Model didn't follow the protocol — treat its raw output as the answer.
            actions_log.append("UNPARSED->ANSWER")
            decision = _expand_if_detailed(decision)
            return {"answer": decision, "chunks_used": all_chunks, "notes": f"agent steps: {actions_log}"}

    # Hit step limit — force a final answer from everything gathered so far.
    wrap_system = "Answer using everything gathered above." if not detailed else build_system_prompt(all_chunks, detailed=True)
    wrap_up = llm(
        "\n".join(transcript) + f"\n\nYou've reached the search limit. "
        f"Give your best final answer to: {query}",
        system=wrap_system,
    )
    actions_log.append("FORCED_ANSWER")
    return {"answer": wrap_up, "chunks_used": all_chunks, "notes": f"agent steps: {actions_log}"}


# =================================================================
# STRATEGY 7 — MULTIMODAL RAG
# Documents that are images get converted to text descriptions at
# ingest time via a vision model (see describe_image()) so they're
# searchable just like text chunks. This mode additionally lets you
# attach a NEW image directly to the query at question-time (e.g.
# "what does this chart show, and how does it compare to X?").
# =================================================================

def mode_multimodal_rag(
    store: Store, query: str, memory: Memory, k: int = TOP_K,
    query_image_path: Optional[str] = None, detailed: bool = False, **kwargs,
) -> Dict[str, Any]:
    image_description = None
    if query_image_path:
        img_path = Path(query_image_path)
        if not img_path.exists():
            return {"answer": f"Image not found: {query_image_path}", "chunks_used": []}
        image_description = describe_image(img_path)

    search_text = f"{query}\n{image_description}" if image_description else query
    chunks = store.vector_search(search_text, k=k)
    context = format_context(chunks)

    if image_description:
        prompt = (
            f"The user attached an image. Vision-model description of that image:\n"
            f"{image_description}\n\n"
            f"Retrieved knowledge-base context:\n{context}\n\n"
            f"Question: {query}"
        )
    else:
        prompt = f"Context (may include descriptions of ingested images):\n{context}\n\nQuestion: {query}"

    answer = llm(prompt, system=build_system_prompt(chunks, detailed))
    notes = "query included an attached image" if image_description else "text-only query (ingested images are searchable too)"
    return {"answer": answer, "chunks_used": chunks, "notes": notes}


# =================================================================
# STRATEGY 8 — ADAPTIVE RAG
# Classifies the incoming query, then ROUTES it to whichever other
# mode in this file actually fits best — e.g. simple factual lookups
# go to Simple RAG, multi-part questions go to Branched RAG, queries
# needing freshness-checking go to Corrective RAG. This is the "meta"
# strategy that ties the others together.
# =================================================================

ADAPTIVE_ROUTES = {
    "SIMPLE_FACTUAL": "simple",
    "MULTI_PART": "branched",
    "CONVERSATIONAL_FOLLOWUP": "memory",
    "AMBIGUOUS_OR_RISKY": "corrective",
    "RELATIONSHIP_OR_ENTITY": "graph",
}


def _classify_query(query: str, has_history: bool) -> str:
    options = ", ".join(ADAPTIVE_ROUTES.keys())
    prompt = (
        f"Classify this question into exactly one category from: {options}\n\n"
        f"- SIMPLE_FACTUAL: a single, clear, self-contained factual lookup\n"
        f"- MULTI_PART: comparisons, multi-part, or 'causes and effects' style questions\n"
        f"- CONVERSATIONAL_FOLLOWUP: relies on previous turns (pronouns like 'it', 'that', 'them')\n"
        f"- AMBIGUOUS_OR_RISKY: vague, broad, or where wrong/unsupported answers would be costly\n"
        f"- RELATIONSHIP_OR_ENTITY: asks how people/things/organisations relate to each other\n\n"
        f"Question: \"{query}\"\n"
        f"{'(Note: there IS prior conversation history.)' if has_history else '(Note: there is NO prior conversation history.)'}\n\n"
        "Reply with exactly one category name, nothing else."
    )
    raw = llm(prompt).strip().upper()
    for key in ADAPTIVE_ROUTES:
        if key in raw:
            return key
    return "SIMPLE_FACTUAL"


def mode_adaptive_rag(store: Store, query: str, memory: Memory, k: int = TOP_K, detailed: bool = False, **kwargs) -> Dict[str, Any]:
    category = _classify_query(query, has_history=bool(memory.turns))
    route = ADAPTIVE_ROUTES[category]

    if route == "simple":
        result = mode_simple_rag(store, query, memory, k=k, detailed=detailed)
    elif route == "branched":
        result = mode_branched_rag(store, query, memory, k=k, detailed=detailed)
    elif route == "memory":
        result = mode_simple_rag_memory(store, query, memory, k=k, detailed=detailed)
    elif route == "corrective":
        result = mode_corrective_rag(store, query, memory, k=k, detailed=detailed)
    elif route == "graph":
        result = mode_graph_rag(store, query, memory, k=k, detailed=detailed)
    else:
        result = mode_simple_rag(store, query, memory, k=k, detailed=detailed)

    result["notes"] = f"classified as {category} -> routed to '{route}' mode. " + result.get("notes", "")
    return result


# =================================================================
# MODE REGISTRY — every strategy, addressable by number or name
# =================================================================

MODES: Dict[str, Callable[..., Dict[str, Any]]] = {
    "1": mode_simple_rag, "simple": mode_simple_rag,
    "2": mode_simple_rag_memory, "memory": mode_simple_rag_memory,
    "3": mode_agentic_rag, "agentic": mode_agentic_rag,
    "4": mode_graph_rag, "graph": mode_graph_rag,
    "5": mode_self_rag, "self": mode_self_rag, "self-rag": mode_self_rag,
    "6": mode_branched_rag, "branched": mode_branched_rag,
    "7": mode_multimodal_rag, "multimodal": mode_multimodal_rag,
    "8": mode_adaptive_rag, "adaptive": mode_adaptive_rag,
    "9": mode_speculative_rag, "speculative": mode_speculative_rag,
    "10": mode_corrective_rag, "corrective": mode_corrective_rag, "crag": mode_corrective_rag,
    "11": mode_modular_rag, "modular": mode_modular_rag,
    "12": mode_naive_rag, "naive": mode_naive_rag,
    "13": mode_advanced_rag, "advanced": mode_advanced_rag,
    "14": mode_hyde, "hyde": mode_hyde,
}

MODE_LABELS: List[Tuple[str, str]] = [
    ("1", "Simple RAG (original)"),
    ("2", "Simple RAG with memory"),
    ("3", "Agentic RAG"),
    ("4", "Graph RAG"),
    ("5", "Self-RAG"),
    ("6", "Branched RAG"),
    ("7", "Multimodal RAG"),
    ("8", "Adaptive RAG"),
    ("9", "Speculative RAG"),
    ("10", "Corrective RAG"),
    ("11", "Modular RAG"),
    ("12", "Naive RAG"),
    ("13", "Advanced RAG"),
    ("14", "HyDE (hypothetical document embedding)"),
]


def resolve_mode(name: str) -> Tuple[str, Callable]:
    key = name.strip().lower()
    if key not in MODES:
        raise ValueError(
            f"Unknown mode '{name}'. Use a number 1-14 or a name "
            f"(simple, memory, agentic, graph, self, branched, multimodal, "
            f"adaptive, speculative, corrective, modular, naive, advanced, hyde)."
        )
    return key, MODES[key]


def run_mode(mode_name: str, store: Store, query: str, memory: Memory, **kwargs) -> Dict[str, Any]:
    _, fn = resolve_mode(mode_name)
    if store.is_empty() and mode_name not in ("naive", "1", "12"):
        # still let it run, but warn — empty store means every mode degrades to pure LLM
        print("  ⚠ Warning: knowledge base is empty. Run /ingest <path> first for grounded answers.")
    return fn(store, query, memory, **kwargs)


# =================================================================
# OUTPUT FORMATTING
# =================================================================

def print_result(mode_key: str, result: Dict[str, Any], show_chunks: bool = False) -> None:
    print(f"\n[{mode_key}] {result['answer']}\n")
    chunks = result.get("chunks_used") or []
    if chunks:
        print(f"  Sources: {cite_sources(chunks)}")
    if result.get("notes"):
        print(f"  Notes: {result['notes']}")
    if show_chunks and chunks:
        print("\n  Retrieved chunks:")
        for i, c in enumerate(chunks, 1):
            preview = c.text[:200].replace("\n", " ")
            print(f"    [{i}] ({c.source}) {preview}...")


def print_mode_list() -> None:
    print("\nAvailable modes:")
    for num, label in MODE_LABELS:
        print(f"  {num:>2}. {label}")
    print()


# =================================================================
# INTERACTIVE REPL
# =================================================================

REPL_HELP = """
Commands:
  /ingest <path>      Ingest a file or folder (PDF, DOCX, TXT, MD, images, code)
  /mode <name|num>     Switch RAG strategy (e.g. /mode hyde, /mode 5)
  /list                Show all 14 modes
  /stats               Show knowledge base stats
  /memory clear        Clear conversation memory
  /chunks on|off       Toggle showing retrieved chunk previews
  /detailed on|off     Toggle long-form, detailed answers
  /image <path>        Attach an image to your NEXT question (multimodal mode only)
  /help                Show this help
  /exit                Quit
Anything else is treated as a question to the current mode.
Tip: if your question mentions "fix"/"bug"/"error"/"solution" and code chunks
are retrieved, the assistant automatically switches to a code-review persona
and proposes a concrete corrected code block.
"""


def run_repl(store: Store) -> None:
    memory = Memory()
    current_mode = "simple"
    show_chunks = False
    detailed = False
    pending_image: Optional[str] = None

    print_mode_list()
    print(f"Current mode: {current_mode}  |  Knowledge base chunks: {store.stats()['total_chunks']}")
    print("Type /help for commands, or just ask a question.\n")

    while True:
        try:
            raw = input(f"({current_mode}{' | detailed' if detailed else ''})> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not raw:
            continue

        if raw.startswith("/"):
            parts = raw.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in ("/exit", "/quit"):
                print("Exiting.")
                break
            elif cmd == "/help":
                print(REPL_HELP)
            elif cmd == "/list":
                print_mode_list()
            elif cmd == "/mode":
                if not arg:
                    print("Usage: /mode <name|number>")
                    continue
                try:
                    key, _ = resolve_mode(arg)
                    current_mode = key
                    print(f"Switched to mode: {key}")
                except ValueError as e:
                    print(f"  {e}")
            elif cmd == "/ingest":
                if not arg:
                    print("Usage: /ingest <file_or_folder_path>")
                    continue
                try:
                    print(f"Ingesting {arg} ...")
                    results = store.ingest_path(arg)
                    print(f"Done: {results['files']} file(s), {results['chunks']} chunk(s) added.")
                    if results["errors"]:
                        print(f"  {len(results['errors'])} error(s): {results['errors']}")
                except Exception as e:  # noqa: BLE001
                    print(f"  Ingest failed: {e}")
            elif cmd == "/stats":
                stats = store.stats()
                print(f"Total chunks: {stats['total_chunks']}")
                for src, n in stats["sources"].items():
                    print(f"  {src}: {n} chunks")
            elif cmd == "/memory":
                if arg.lower() == "clear":
                    memory.clear()
                    print("Memory cleared.")
                else:
                    print(memory.as_text())
            elif cmd == "/chunks":
                show_chunks = arg.lower() == "on"
                print(f"Chunk previews: {'on' if show_chunks else 'off'}")
            elif cmd == "/detailed":
                detailed = arg.lower() == "on"
                print(f"Detailed answers: {'on' if detailed else 'off'}")
            elif cmd == "/image":
                if not arg or not Path(arg).exists():
                    print(f"  Image not found: {arg}")
                else:
                    pending_image = arg
                    print(f"Image attached for next question: {arg}")
            else:
                print(f"Unknown command: {cmd}. Type /help.")
            continue

        # treat as a question
        try:
            kwargs = {"detailed": detailed}
            if current_mode in ("multimodal", "7") and pending_image:
                kwargs["query_image_path"] = pending_image
            result = run_mode(current_mode, store, raw, memory, **kwargs)
            print_result(current_mode, result, show_chunks=show_chunks)
            memory.add(raw, result["answer"])
            pending_image = None
        except Exception as e:  # noqa: BLE001
            print(f"  Error running mode '{current_mode}': {e}")


# =================================================================
# WEB UI  (python rag14.py --serve  ->  http://localhost:8000)
# Minimal browser front-end over the SAME Store/Memory/MODES used by
# the CLI and REPL above. No new RAG logic lives here — this is purely
# a thin HTTP wrapper.
# =================================================================

WEB_PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>RAG14</title>
<style>
*{box-sizing:border-box;margin:0;padding:0;}
html,body{height:100%;background:#1e1e1e;color:#d4d4d4;font-family:'Segoe UI',system-ui,sans-serif;font-size:13px;overflow:hidden;}

/* ── LAYOUT ── */
#app{display:flex;flex-direction:column;height:100vh;}
#titlebar{background:#323233;border-bottom:1px solid #111;padding:0 16px;display:flex;align-items:center;gap:0;height:35px;flex-shrink:0;}
#titlebar span{font-size:12px;color:#ccc;font-weight:500;margin-right:16px;}
.tab{padding:0 16px;height:35px;line-height:35px;font-size:12px;color:#969696;cursor:pointer;border-bottom:2px solid transparent;white-space:nowrap;user-select:none;}
.tab.active{color:#fff;border-bottom-color:#4a9cf7;}
.tab:hover:not(.active){color:#ccc;}
#body{display:flex;flex:1;overflow:hidden;}

/* ── SIDEBAR ── */
#sidebar{width:220px;min-width:180px;flex-shrink:0;background:#252526;border-right:1px solid #1e1e1e;display:flex;flex-direction:column;overflow:hidden;}
#sidebar-title{font-size:11px;font-weight:700;color:#bbb;letter-spacing:1px;padding:10px 14px 6px;text-transform:uppercase;flex-shrink:0;}
#drop-zone{margin:0 10px 8px;border:1px dashed #444;border-radius:4px;padding:12px 8px;text-align:center;color:#666;font-size:11px;cursor:pointer;transition:border-color .2s;}
#drop-zone:hover,#drop-zone.drag-over{border-color:#4a9cf7;color:#4a9cf7;}
#drop-zone .exts{font-size:10px;color:#555;margin-top:4px;}
#file-list{flex:1;overflow-y:auto;padding:0 6px;}
.file-item{display:flex;align-items:center;gap:6px;padding:4px 8px;border-radius:3px;cursor:default;font-size:12px;color:#ccc;}
.file-item:hover{background:#2a2d2e;}
.file-icon{font-size:13px;flex-shrink:0;}
.file-name{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.file-chunks{color:#555;font-size:10px;flex-shrink:0;}
#sidebar-footer{padding:10px 14px;border-top:1px solid #333;flex-shrink:0;}
.model-row{display:flex;align-items:center;gap:6px;margin-bottom:4px;}
.model-label{font-size:10px;color:#666;text-transform:uppercase;letter-spacing:.5px;width:52px;flex-shrink:0;}
.model-val{font-size:11px;color:#4a9cf7;font-family:'Courier New',monospace;}
#ingest-status{font-size:11px;color:#888;margin-top:6px;min-height:14px;line-height:1.4;}

/* ── QUERY PANEL ── */
#query-panel{background:#252526;border-bottom:1px solid #1e1e1e;padding:10px 16px;flex-shrink:0;}
#query-top{display:flex;align-items:center;gap:10px;margin-bottom:8px;}
#query-input{flex:1;background:#3c3c3c;border:1px solid #555;border-radius:4px;padding:7px 12px;color:#d4d4d4;font-size:13px;font-family:inherit;resize:none;min-height:38px;max-height:100px;outline:none;}
#query-input:focus{border-color:#4a9cf7;}
#ask-btn{background:#0e639c;border:none;color:#fff;padding:7px 18px;border-radius:4px;font-size:13px;cursor:pointer;white-space:nowrap;font-weight:500;height:38px;flex-shrink:0;}
#ask-btn:hover{background:#1177bb;}
#ask-btn:disabled{background:#555;cursor:not-allowed;}
#query-opts{display:flex;align-items:center;gap:20px;flex-wrap:wrap;}
.opt-group{display:flex;align-items:center;gap:7px;}
.opt-label{font-size:11px;color:#969696;}
#mode-sel{background:#3c3c3c;border:1px solid #555;border-radius:3px;color:#d4d4d4;padding:3px 6px;font-size:11px;cursor:pointer;max-width:180px;}
input[type=range]{accent-color:#4a9cf7;width:80px;cursor:pointer;}
#topk-val{font-size:11px;color:#4a9cf7;width:18px;}
input[type=checkbox]{accent-color:#4a9cf7;cursor:pointer;width:13px;height:13px;}
.toggle-label{font-size:11px;color:#969696;cursor:pointer;user-select:none;}

/* ── MAIN CONTENT ── */
#content{flex:1;overflow:hidden;display:flex;flex-direction:column;}
#panel-query{flex:1;overflow-y:auto;padding:20px 28px;display:flex;flex-direction:column;gap:20px;}
#panel-log,#panel-debug{flex:1;overflow-y:auto;padding:16px 20px;font-family:'Courier New',monospace;font-size:12px;color:#888;white-space:pre-wrap;}

/* ── ANSWER CARDS ── */
.answer-card{background:#252526;border:1px solid #333;border-radius:4px;overflow:hidden;}
.answer-header{background:#1e1e1e;padding:8px 14px;font-size:11px;color:#4a9cf7;display:flex;align-items:center;gap:8px;border-bottom:1px solid #333;font-weight:600;letter-spacing:.3px;}
.answer-header .check{color:#4ec9b0;}
.answer-header .chunks-badge{color:#969696;font-weight:400;}
.answer-body{padding:16px 20px;font-size:13px;line-height:1.8;color:#d4d4d4;}
.answer-body p{margin-bottom:10px;}
.answer-body strong{color:#dcdcaa;}
.answer-body ul,ol{margin:6px 0 10px 20px;}
.answer-body li{margin-bottom:4px;}
.answer-body pre{background:#1e1e1e;border:1px solid #333;border-radius:4px;padding:12px 16px;overflow-x:auto;margin:10px 0;font-family:'Courier New',monospace;font-size:12px;}
.answer-body code{background:#2d2d2d;padding:1px 5px;border-radius:3px;font-family:'Courier New',monospace;font-size:12px;color:#ce9178;}
.answer-body pre code{background:transparent;padding:0;color:#d4d4d4;}
.answer-meta{padding:8px 14px;font-size:11px;color:#555;border-top:1px solid #2a2a2a;display:flex;gap:16px;flex-wrap:wrap;}
.answer-meta span{display:flex;align-items:center;gap:4px;}
.code-badge{color:#4ec9b0 !important;}
.q-label-bar{background:#1e1e1e;padding:6px 14px;font-size:11px;color:#ce9178;border-bottom:1px solid #2a2a2a;font-family:'Courier New',monospace;}
.thinking{color:#555;font-style:italic;padding:16px 20px;}
.empty-state{color:#555;text-align:center;padding:60px 20px;font-size:13px;}
.empty-state .big{font-size:32px;margin-bottom:12px;}

/* scrollbar */
::-webkit-scrollbar{width:6px;height:6px;}
::-webkit-scrollbar-track{background:#1e1e1e;}
::-webkit-scrollbar-thumb{background:#555;border-radius:3px;}
::-webkit-scrollbar-thumb:hover{background:#777;}
</style>
</head>
<body>
<div id="app">

  <!-- TAB BAR -->
  <div id="titlebar">
    <span>RAG14</span>
    <div class="tab active" onclick="switchTab('query')">query.rag</div>
    <div class="tab" onclick="switchTab('log')">index.log</div>
    <div class="tab" onclick="switchTab('debug')">debug.err</div>
  </div>

  <div id="body">

    <!-- SIDEBAR -->
    <div id="sidebar">
      <div id="sidebar-title">Explorer</div>

      <div id="drop-zone" onclick="document.getElementById('file-input').click()"
           ondragover="event.preventDefault();this.classList.add('drag-over')"
           ondragleave="this.classList.remove('drag-over')"
           ondrop="handleDrop(event)">
        Drop files or click to upload
        <div class="exts">PDF · DOCX · TXT · MD · PY · JS · JSON</div>
      </div>
      <input type="file" id="file-input" style="display:none" multiple
             accept=".pdf,.docx,.txt,.md,.py,.js,.ts,.java,.cpp,.cs,.go,.rs,.sql,.json,.yaml,.yml"
             onchange="handleFileSelect(event)">

      <div id="file-list">
        <div class="empty-state" id="no-files" style="padding:20px;font-size:11px;">No files ingested yet</div>
      </div>

      <div id="sidebar-footer">
        <div class="model-row"><span class="model-label">LLM MODEL</span><span class="model-val">__CHAT_MODEL__</span></div>
        <div class="model-row"><span class="model-label">EMBED MODEL</span><span class="model-val">__EMBED_MODEL__</span></div>
        <div id="ingest-status"></div>
      </div>
    </div>

    <!-- MAIN -->
    <div id="content">

      <!-- QUERY PANEL (always visible) -->
      <div id="query-panel">
        <div id="query-top">
          <textarea id="query-input" rows="2"
            placeholder="Ask a question... (multiple questions: one per line)"></textarea>
          <button id="ask-btn" onclick="doQuery()">▶ Ask</button>
        </div>
        <div id="query-opts">
          <div class="opt-group">
            <span class="opt-label">Mode:</span>
            <select id="mode-sel"></select>
          </div>
          <div class="opt-group">
            <span class="opt-label">Top-K:</span>
            <input type="range" id="topk" min="1" max="20" value="4" oninput="document.getElementById('topk-val').textContent=this.value">
            <span id="topk-val">4</span>
          </div>
          <div class="opt-group">
            <input type="checkbox" id="llm-answer" checked>
            <label class="toggle-label" for="llm-answer">LLM answer</label>
          </div>
          <div class="opt-group">
            <input type="checkbox" id="detailed">
            <label class="toggle-label" for="detailed">Detailed</label>
          </div>
          <div class="opt-group">
            <input type="checkbox" id="show-chunks">
            <label class="toggle-label" for="show-chunks">Show chunks</label>
          </div>
          <div class="opt-group" style="margin-left:auto;">
            <span class="opt-label" style="color:#555;">Or ingest a path:</span>
            <input type="text" id="path-input" placeholder="C:\path\to\file or folder"
              style="background:#3c3c3c;border:1px solid #555;border-radius:3px;color:#d4d4d4;padding:3px 8px;font-size:11px;width:220px;outline:none;">
            <button onclick="doIngestPath()" style="background:#2d6a4f;padding:3px 10px;font-size:11px;height:auto;border-radius:3px;">Ingest</button>
          </div>
        </div>
      </div>

      <!-- TAB PANELS -->
      <div id="panel-query"></div>
      <div id="panel-log" style="display:none;"></div>
      <div id="panel-debug" style="display:none;"></div>

    </div>
  </div>
</div>

<script>
// ── MODE LABELS ──
const MODES = __MODE_LABELS__;
const modeSel = document.getElementById('mode-sel');
MODES.forEach(([num, label]) => {
  const opt = document.createElement('option');
  opt.value = num;
  opt.textContent = num + '. ' + label;
  modeSel.appendChild(opt);
});

// ── TAB SWITCHING ──
let activeTab = 'query';
function switchTab(name) {
  activeTab = name;
  document.querySelectorAll('.tab').forEach((t,i) => {
    t.classList.toggle('active', ['query','log','debug'][i] === name);
  });
  document.getElementById('panel-query').style.display = name === 'query' ? 'flex' : 'none';
  document.getElementById('panel-log').style.display   = name === 'log'   ? 'block' : 'none';
  document.getElementById('panel-debug').style.display = name === 'debug' ? 'block' : 'none';
}
switchTab('query');

// ── LOGGING ──
let logLines = [], debugLines = [];
function log(msg) {
  const ts = new Date().toISOString().slice(11,23);
  logLines.push('[' + ts + '] ' + msg);
  document.getElementById('panel-log').textContent = logLines.join('\n');
}
function dbg(msg) {
  const ts = new Date().toISOString().slice(11,23);
  debugLines.push('[' + ts + '] ' + msg);
  document.getElementById('panel-debug').textContent = debugLines.join('\n');
}

// ── MARKDOWN RENDERER ──
function renderMD(raw) {
  let html = raw
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    // fenced code blocks
    .replace(/```[\w]*\n?([\s\S]*?)```/g, '<pre><code>$1</code></pre>')
    // inline code
    .replace(/`([^`]+)`/g,'<code>$1</code>')
    // bold
    .replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>')
    // bullets
    .replace(/^\s*[\*\-]\s+(.+)$/gm,'<li>$1</li>')
    // numbered list
    .replace(/^\s*\d+\.\s+(.+)$/gm,'<li>$1</li>')
    // wrap consecutive <li> in <ul>
    .replace(/(<li>.*<\/li>\n?)+/g, s => '<ul>' + s + '</ul>')
    // paragraphs (blank line separated)
    .replace(/\n{2,}/g,'</p><p>')
    .replace(/\n/g,'<br>');
  return '<p>' + html + '</p>';
}

// ── ANSWER CARD BUILDER ──
function makeCard(question, body, meta) {
  const chunks = meta.chunks || 0;
  const sources = meta.sources || 'none';
  const notes = meta.notes || '';
  const isCode = meta.is_code_mode;
  return `
    <div class="answer-card">
      ${question ? `<div class="q-label-bar">> ${question.replace(/</g,'&lt;')}</div>` : ''}
      <div class="answer-header">
        <span class="check">✓</span> ANSWER
        <span class="chunks-badge">· ${chunks} CHUNKS USED</span>
      </div>
      <div class="answer-body">${body}</div>
      <div class="answer-meta">
        <span>📄 ${sources}</span>
        ${notes ? `<span>📝 ${notes}</span>` : ''}
        ${isCode ? '<span class="code-badge">⚙ Code-review mode</span>' : ''}
      </div>
    </div>`;
}

function thinkingCard(question) {
  return `
    <div class="answer-card" id="card-${question.length}">
      ${question ? `<div class="q-label-bar">> ${question.replace(/</g,'&lt;')}</div>` : ''}
      <div class="thinking">Thinking...</div>
    </div>`;
}

// ── FILE LIST ──
const ingestedFiles = {};
function refreshFileList() {
  const list = document.getElementById('file-list');
  const noFiles = document.getElementById('no-files');
  const entries = Object.entries(ingestedFiles);
  if (entries.length === 0) { noFiles.style.display='block'; return; }
  noFiles.style.display = 'none';
  list.innerHTML = entries.map(([name, chunks]) => {
    const ext = name.split('.').pop().toLowerCase();
    const icons = {py:'🐍',js:'🟨',ts:'🔷',json:'📋',sql:'🗄',yaml:'⚙',yml:'⚙',md:'📝',txt:'📄',pdf:'📕',docx:'📘',jpg:'🖼',png:'🖼',java:'☕',cpp:'⚙',cs:'🔷',go:'🐹'};
    const icon = icons[ext] || '📄';
    return `<div class="file-item"><span class="file-icon">${icon}</span><span class="file-name" title="${name}">${name}</span><span class="file-chunks">${chunks}c</span></div>`;
  }).join('');
}

// ── INGEST HELPERS ──
async function ingestPath(path) {
  const status = document.getElementById('ingest-status');
  status.textContent = 'Ingesting...';
  log('Ingesting: ' + path);
  try {
    const res = await fetch('/api/ingest', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path})
    });
    const data = await res.json();
    if (data.error) {
      status.textContent = '✗ ' + data.error;
      dbg('Ingest error: ' + data.error);
    } else {
      status.textContent = `✓ ${data.files} file(s), ${data.chunks} chunk(s)`;
      log(`Ingested ${data.files} file(s), ${data.chunks} chunk(s) from ${path}`);
      // update file list from stats
      if (data.sources) {
        Object.entries(data.sources).forEach(([name, n]) => { ingestedFiles[name] = n; });
      }
      refreshFileList();
    }
  } catch(e) {
    status.textContent = '✗ ' + e;
    dbg('Ingest exception: ' + e);
  }
}

async function doIngestPath() {
  const p = document.getElementById('path-input').value.trim();
  if (!p) return;
  await ingestPath(p);
}

async function handleFileSelect(e) {
  // browser file upload: send file name as a hint, actual upload not supported
  // instead: show the path in the path-input box for the user to confirm
  const files = [...e.target.files];
  if (!files.length) return;
  document.getElementById('path-input').value = files[0].name;
  document.getElementById('ingest-status').textContent = 'Use the path box above to ingest from disk.';
}

function handleDrop(e) {
  e.preventDefault();
  document.getElementById('drop-zone').classList.remove('drag-over');
  const files = [...e.dataTransfer.files];
  if (!files.length) return;
  document.getElementById('path-input').value = files[0].name;
  document.getElementById('ingest-status').textContent = 'Paste the full path above and click Ingest.';
}

// ── QUERY ──
async function doQuery() {
  const raw = document.getElementById('query-input').value;
  const mode = modeSel.value;
  const detailed = document.getElementById('detailed').checked;
  const llmAnswer = document.getElementById('llm-answer').checked;
  const showChunks = document.getElementById('show-chunks').checked;
  const k = parseInt(document.getElementById('topk').value);
  const panel = document.getElementById('panel-query');
  const btn = document.getElementById('ask-btn');

  const questions = raw.split('\n').map(q=>q.trim()).filter(q=>q).slice(0,10);
  if (!questions.length) return;

  // switch to query tab
  switchTab('query');

  btn.disabled = true;
  // clear old answers, add placeholder cards
  panel.innerHTML = '';
  const cardIds = questions.map((q,i) => {
    const id = 'qcard-' + i;
    const div = document.createElement('div');
    div.id = id;
    div.innerHTML = `
      <div class="answer-card">
        ${questions.length > 1 ? `<div class="q-label-bar">> ${q.replace(/</g,'&lt;')}</div>` : ''}
        <div class="thinking">Thinking${detailed?' (detailed)':''}...</div>
      </div>`;
    panel.appendChild(div);
    return id;
  });

  log(`Asking ${questions.length} question(s) in mode ${mode}, k=${k}, detailed=${detailed}`);

  for (let i = 0; i < questions.length; i++) {
    const q = questions[i];
    const card = document.getElementById(cardIds[i]);
    try {
      const res = await fetch('/api/query', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({mode, query:q, detailed, k})
      });
      const data = await res.json();
      if (data.error) {
        card.innerHTML = `<div class="answer-card"><div class="answer-body" style="color:#f66;">Error: ${data.error}</div></div>`;
        dbg(`Q${i+1} error: ${data.error}`);
      } else {
        log(`Q${i+1} answered. Chunks: ${data.chunks_count||0}. Sources: ${data.sources}`);
        if (!llmAnswer) {
          // show chunks only
          const chunksHtml = (data.chunks_raw||[]).map((c,j)=>`<div style="margin-bottom:12px;"><div style="color:#ce9178;font-size:11px;margin-bottom:4px;">[${j+1}] ${c.source}</div><pre>${c.text.replace(/</g,'&lt;')}</pre></div>`).join('');
          card.innerHTML = `<div class="answer-card">
            ${questions.length>1?`<div class="q-label-bar">> ${q.replace(/</g,'&lt;')}</div>`:''}
            <div class="answer-header"><span class="check">✓</span> RETRIEVED CHUNKS <span class="chunks-badge">· ${data.chunks_count||0}</span></div>
            <div class="answer-body">${chunksHtml||'(no chunks)'}</div>
          </div>`;
        } else {
          card.innerHTML = makeCard(
            questions.length > 1 ? q : '',
            renderMD(data.answer),
            {chunks: data.chunks_count||0, sources: data.sources, notes: data.notes, is_code_mode: data.is_code_mode}
          );
        }
      }
    } catch(e) {
      card.innerHTML = `<div class="answer-card"><div class="answer-body" style="color:#f66;">Request failed: ${e}</div></div>`;
      dbg('Exception: ' + e);
    }
  }
  btn.disabled = false;
}

// auto-resize textarea
document.getElementById('query-input').addEventListener('input', function() {
  this.style.height = 'auto';
  this.style.height = Math.min(this.scrollHeight, 120) + 'px';
});

// Enter to submit (Shift+Enter for newline)
document.getElementById('query-input').addEventListener('keydown', function(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); doQuery(); }
});

// show empty state
document.getElementById('panel-query').innerHTML = `
  <div class="empty-state">
    <div class="big">⚡</div>
    Ingest documents or code files, then ask questions.<br>
    <span style="color:#444;font-size:11px;margin-top:8px;display:block;">Shift+Enter for new line · Enter to ask</span>
  </div>`;
</script>
</body>
</html>"""


def build_web_app(store: Store, memory: Memory) -> "FastAPI":
    app = FastAPI()
    page = (WEB_PAGE_HTML
            .replace("__MODE_LABELS__", json.dumps(MODE_LABELS))
            .replace("__CHAT_MODEL__", CHAT_MODEL)
            .replace("__EMBED_MODEL__", EMBED_MODEL))

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return page

    @app.post("/api/ingest")
    async def api_ingest(req: Request):
        body = await req.json()
        path = (body.get("path") or "").strip()
        if not path:
            return JSONResponse({"error": "No path provided."}, status_code=400)
        try:
            results = store.ingest_path(path)
            stats = store.stats()
            return {
                "files": results["files"],
                "chunks": results["chunks"],
                "errors": results["errors"],
                "total_chunks": stats["total_chunks"],
                "sources": stats["sources"],
            }
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.post("/api/query")
    async def api_query(req: Request):
        body = await req.json()
        mode_name = (body.get("mode") or "simple").strip()
        query = (body.get("query") or "").strip()
        detailed = bool(body.get("detailed", False))
        k = int(body.get("k", TOP_K))
        if not query:
            return JSONResponse({"error": "No query provided."}, status_code=400)
        try:
            result = run_mode(mode_name, store, query, memory, detailed=detailed, k=k)
            memory.add(query, result["answer"])
            chunks_used = result.get("chunks_used") or []
            return {
                "answer": result["answer"],
                "sources": cite_sources(chunks_used),
                "notes": result.get("notes", ""),
                "is_code_mode": chunks_contain_code(chunks_used),
                "chunks_count": len(chunks_used),
                "chunks_raw": [{"source": c.source, "text": c.text[:400]} for c in chunks_used],
            }
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": str(e)}, status_code=400)

    return app


def run_web_server(store: Store, host: str = "127.0.0.1", port: int = 8000) -> None:
    if not _WEB_AVAILABLE:
        sys.exit(
            "Web UI requires extra packages. Run:\n"
            "  python -m pip install fastapi uvicorn\n"
            "then re-run with --serve."
        )
    memory = Memory()
    app = build_web_app(store, memory)
    banner(f"RAG14 web UI running — open http://{host}:{port} in your browser")
    print("Press Ctrl+C to stop the server.\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")


# =================================================================
# CLI ENTRY POINT
# =================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag14.py",
        description="14 RAG strategies, one local engine (Ollama + ChromaDB).",
    )
    parser.add_argument("--ingest", metavar="PATH", help="Ingest a file or folder, then exit (unless --query is also given).")
    parser.add_argument("--mode", metavar="NAME", default="simple", help="RAG strategy to use (number 1-14 or name). Default: simple.")
    parser.add_argument("--query", metavar="TEXT", help="One-shot question. If omitted (and no --ingest), launches the interactive REPL.")
    parser.add_argument("--image", metavar="PATH", help="Attach an image to the query (multimodal mode only).")
    parser.add_argument("--k", type=int, default=TOP_K, help=f"Number of chunks to retrieve (default {TOP_K}).")
    parser.add_argument("--detailed", action="store_true", help="Give a long-form, detailed answer instead of a concise one.")
    parser.add_argument("--show-chunks", action="store_true", help="Print retrieved chunk previews alongside the answer.")
    parser.add_argument("--retriever", default="hybrid", choices=list(RETRIEVER_MODULES.keys()), help="Retriever module (modular mode only).")
    parser.add_argument("--reranker", default="llm", choices=list(RERANKER_MODULES.keys()), help="Reranker module (modular mode only).")
    parser.add_argument("--serve", action="store_true", help="Launch a browser UI at http://localhost:8000 instead of the CLI/REPL.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind the web UI to (default 127.0.0.1, i.e. localhost-only).")
    parser.add_argument("--port", type=int, default=8000, help="Port for the web UI (default 8000).")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    banner("RAG14 — 14 RAG architectures, one local engine")
    store = Store()
    print(f"Knowledge base: {store.stats()['total_chunks']} chunks loaded from disk ({CHROMA_DIR})")

    if args.ingest:
        print(f"\nIngesting: {args.ingest}")
        results = store.ingest_path(args.ingest)
        print(f"\nDone: {results['files']} file(s), {results['chunks']} chunk(s) added.")
        if results["errors"]:
            print(f"{len(results['errors'])} error(s):")
            for e in results["errors"]:
                print(f"  - {e}")
        if not args.query and not args.serve:
            return

    if args.serve:
        run_web_server(store, host=args.host, port=args.port)
        return

    if args.query:
        memory = Memory()
        kwargs: Dict[str, Any] = {"k": args.k, "detailed": args.detailed}
        if args.image:
            kwargs["query_image_path"] = args.image
        if args.mode in ("modular", "11"):
            kwargs["retriever"] = args.retriever
            kwargs["reranker"] = args.reranker
        try:
            key, _ = resolve_mode(args.mode)
            result = run_mode(key, store, args.query, memory, **kwargs)
            print_result(key, result, show_chunks=args.show_chunks)
        except ValueError as e:
            print(f"Error: {e}")
            sys.exit(1)
        return

    # No --ingest, --serve, or --query -> interactive REPL.
    run_repl(store)


if __name__ == "__main__":
    main()