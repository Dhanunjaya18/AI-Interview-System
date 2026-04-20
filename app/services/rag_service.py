import json
import logging
import os
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.core.exceptions import RAGServiceError

logger = logging.getLogger(__name__)

# Load local embedding model (FREE)
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("FAISS not installed — RAG service will run in no-op mode.")


class DocumentChunk:
    __slots__ = ("text", "source", "chunk_idx")

    def __init__(self, text: str, source: str, chunk_idx: int):
        self.text = text
        self.source = source
        self.chunk_idx = chunk_idx


class RAGService:

    def __init__(self):
        self._index = None
        self._chunks: List[DocumentChunk] = []
        self._is_ready = False
        self._index_path = Path(settings.FAISS_INDEX_PATH)
        self._metadata_path = self._index_path.with_suffix(".pkl")

    async def initialize(self) -> None:
        if not FAISS_AVAILABLE:
            logger.warning("FAISS unavailable — skipping RAG initialization.")
            return

        if self._index_path.exists() and self._metadata_path.exists():
            logger.info("Loading existing FAISS index from disk…")
            self._load_index()
        else:
            logger.info("No cached index found — building from knowledge base…")
            await self._build_index()

        self._is_ready = True
        logger.info(f"RAG service ready | {len(self._chunks)} chunks indexed.")

    async def retrieve(self, query: str, top_k: int | None = None) -> List[Tuple[str, float]]:
        if not self._is_ready or not FAISS_AVAILABLE:
            return []

        k = top_k or settings.RAG_TOP_K
        try:
            query_vec = embedding_model.encode(query)
            query_arr = np.array([query_vec], dtype="float32")

            distances, indices = self._index.search(query_arr, k)

            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx == -1:
                    continue
                chunk = self._chunks[idx]
                results.append((chunk.text, float(dist)))

            return results

        except Exception as exc:
            raise RAGServiceError(f"Retrieval failed: {exc}") from exc

    def format_context(self, retrieved: List[Tuple[str, float]], max_chars: int = 3000) -> str:
        if not retrieved:
            return "No additional context available."

        parts = []
        total = 0
        for i, (text, score) in enumerate(retrieved, 1):
            snippet = f"[Context {i}]\n{text.strip()}"
            if total + len(snippet) > max_chars:
                break
            parts.append(snippet)
            total += len(snippet)

        return "\n\n".join(parts)

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    async def _build_index(self) -> None:
        kb_dir = Path(settings.KNOWLEDGE_BASE_DIR)
        if not kb_dir.exists():
            return

        txt_files = list(kb_dir.glob("*.txt"))
        if not txt_files:
            return

        all_chunks: List[DocumentChunk] = []
        for path in txt_files:
            raw = path.read_text(encoding="utf-8")
            chunks = self._chunk_text(raw, source=path.name)
            all_chunks.extend(chunks)

        if not all_chunks:
            return

        logger.info(f"Embedding {len(all_chunks)} chunks…")

        vectors = [embedding_model.encode(chunk.text) for chunk in all_chunks]

        dim = len(vectors[0])
        index = faiss.IndexFlatL2(dim)
        matrix = np.array(vectors, dtype="float32")
        index.add(matrix)

        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self._index_path))

        with open(self._metadata_path, "wb") as f:
            pickle.dump(all_chunks, f)

        self._index = index
        self._chunks = all_chunks

        logger.info(f"FAISS index built | vectors={len(vectors)}")

    def _load_index(self) -> None:
        self._index = faiss.read_index(str(self._index_path))
        with open(self._metadata_path, "rb") as f:
            self._chunks = pickle.load(f)

    def _chunk_text(self, text: str, source: str) -> List[DocumentChunk]:
        size = settings.RAG_CHUNK_SIZE
        overlap = settings.RAG_CHUNK_OVERLAP
        step = size - overlap

        chunks = []
        start = 0
        idx = 0
        while start < len(text):
            end = start + size
            snippet = text[start:end].strip()
            if snippet:
                chunks.append(DocumentChunk(snippet, source, idx))
                idx += 1
            start += step

        return chunks