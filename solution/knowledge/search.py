"""Semantic vector search + BM25 keyword search, combined via Reciprocal Rank Fusion.

Encoder/VectorIndex: sentence-transformer embeddings loaded once at ingest.
BM25Index: pure-Python BM25 keyword search, no extra dependencies.
HybridIndex: RRF fusion of both.
"""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import math
import logging
import os
from pathlib import Path
import sqlite3
import string as _string

import numpy as np

DEFAULT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
DEFAULT_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
MODEL = os.environ.get('KNOWLEDGE_EMBEDDING_MODEL', DEFAULT_MODEL)
MODEL_REVISION = DEFAULT_REVISION if MODEL == DEFAULT_MODEL else None

# ──────────────────────────────────────────────────────────────────────────────
# Tokeniser shared by BM25
# ──────────────────────────────────────────────────────────────────────────────
_STOP = frozenset({
    'a', 'an', 'the', 'is', 'it', 'in', 'of', 'to', 'and', 'or', 'for',
    'with', 'on', 'at', 'by', 'from', 'this', 'that', 'are', 'was', 'be',
    'as', 'we', 'you', 'your', 'our', 'can', 'will', 'may', 'its', 'my',
    'have', 'has', 'do', 'not', 'if',
})


def _tokenize(text: str) -> list[str]:
    tokens = []
    for w in text.lower().split():
        w = w.strip(_string.punctuation)
        if w and w not in _STOP and len(w) > 1:
            tokens.append(w)
    return tokens


# ──────────────────────────────────────────────────────────────────────────────
# Semantic encoder (sentence-transformers, cached to SQLite)
# ──────────────────────────────────────────────────────────────────────────────
class Encoder:
    def __init__(self):
        os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '5')
        os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '20')
        from sentence_transformers import SentenceTransformer
        import torch
        torch.set_num_threads(4)
        kwargs = dict(device='cpu', revision=MODEL_REVISION,
                      model_kwargs={'use_safetensors': True})
        try:
            self.model = SentenceTransformer(MODEL, local_files_only=True, **kwargs)
        except OSError:
            try:
                self.model = SentenceTransformer(MODEL, **kwargs)
            except OSError:
                logging.getLogger(__name__).warning(
                    'Embedding model unavailable. Using BM25 keyword retrieval.')
                self.model = None
                return
        root = Path(os.environ.get('KNOWLEDGE_CACHE_DIR',
                    Path(__file__).resolve().parents[1] / '.cache'))
        root.mkdir(parents=True, exist_ok=True)
        self.cache_path = root / 'embeddings.sqlite3'

    def documents(self, texts):
        unique = list(dict.fromkeys(texts))
        vectors = {}
        with sqlite3.connect(self.cache_path, timeout=60) as db:
            db.execute('CREATE TABLE IF NOT EXISTS embeddings '
                       '(key TEXT PRIMARY KEY, vector BLOB NOT NULL)')
            missing = []
            for text in unique:
                model_key = f'{MODEL}@{MODEL_REVISION}' if MODEL_REVISION else MODEL
                key = sha256((model_key + '\0' + text).encode()).hexdigest()
                row = db.execute('SELECT vector FROM embeddings WHERE key=?',
                                 (key,)).fetchone()
                if row:
                    vectors[text] = np.frombuffer(row[0], dtype=np.float32)
                else:
                    missing.append((text, key))
            if missing:
                for start in range(0, len(missing), 512):
                    batch = missing[start:start + 512]
                    encoded = self.model.encode(
                        [t for t, _ in batch], batch_size=64,
                        normalize_embeddings=True, show_progress_bar=False)
                    for (text, key), vector in zip(batch, encoded):
                        vector = np.asarray(vector, dtype=np.float32)
                        vectors[text] = vector
                        db.execute('INSERT OR REPLACE INTO embeddings VALUES (?, ?)',
                                   (key, vector.tobytes()))
                    db.commit()
        return np.stack([vectors[t] for t in texts])

    @lru_cache(maxsize=256)
    def query(self, text):
        return self.model.encode(text, normalize_embeddings=True,
                                 show_progress_bar=False)


# ──────────────────────────────────────────────────────────────────────────────
# Dense vector index
# ──────────────────────────────────────────────────────────────────────────────
class VectorIndex:
    def __init__(self, passages, encoder):
        self.passages = passages
        self.encoder = encoder
        texts = [f'{p.page_title}\n{p.section}\n{p.text[:1000]}' for p in passages]
        if texts:
            self.vectors = encoder.documents(texts)
        else:
            dim = encoder.query('probe').shape[0]
            self.vectors = np.empty((0, dim), dtype=np.float32)
        self.by_identity = {id(p): i for i, p in enumerate(passages)}

    def search(self, question, limit=8, candidates=None, min_similarity=0.28):
        if not self.passages:
            return []
        indices = (np.arange(len(self.passages)) if candidates is None
                   else np.array(
                       [self.by_identity[id(p)] for p in candidates
                        if id(p) in self.by_identity], dtype=int))
        if not len(indices):
            return []
        similarities = self.vectors[indices] @ self.encoder.query(question)
        scores = similarities + np.array(
            [max(-20, self.passages[i].authority) * 0.004 for i in indices])
        order = np.argsort(-scores, kind='stable')
        return [(self.passages[indices[j]], float(similarities[j]))
                for j in order if similarities[j] >= min_similarity][:limit]


# ──────────────────────────────────────────────────────────────────────────────
# BM25 keyword index
# ──────────────────────────────────────────────────────────────────────────────
class BM25Index:
    """Pure-Python Okapi BM25 over passage text."""

    def __init__(self, passages, k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.k1 = k1
        self.b = b
        self._by_id = {id(p): i for i, p in enumerate(passages)}

        corpus = [f'{p.page_title} {p.section} {p.text[:800]}' for p in passages]
        tokenized = [_tokenize(doc) for doc in corpus]

        self._dl = [len(t) for t in tokenized]
        self._avg_dl = sum(self._dl) / max(1.0, len(self._dl))

        N = len(passages)
        df: dict = defaultdict(int)
        self._tf: list = []
        for tokens in tokenized:
            counts: dict = defaultdict(int)
            for t in tokens:
                counts[t] += 1
            self._tf.append(dict(counts))
            for term in counts:
                df[term] += 1

        self._idf = {
            term: math.log((N - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(self, question: str, limit: int = 8, candidates=None):
        if not self.passages:
            return []
        q_tokens = _tokenize(question)
        if not q_tokens:
            return []

        indices = (range(len(self.passages)) if candidates is None
                   else [self._by_id[id(p)] for p in candidates
                         if id(p) in self._by_id])

        scored = []
        for idx in indices:
            tf = self._tf[idx]
            dl = self._dl[idx]
            score = sum(
                self._idf.get(t, 0.0) * tf[t] * (self.k1 + 1)
                / (tf[t] + self.k1 * (1 - self.b + self.b * dl / self._avg_dl))
                for t in q_tokens if tf.get(t, 0) > 0
            )
            if score > 0:
                scored.append((idx, score))

        if not scored:
            return []
        scored.sort(key=lambda x: x[1], reverse=True)
        max_s = scored[0][1]
        return [(self.passages[i], s / max_s) for i, s in scored[:limit]]


# ──────────────────────────────────────────────────────────────────────────────
# Hybrid index: RRF fusion of dense + sparse
# ──────────────────────────────────────────────────────────────────────────────
class HybridIndex:
    """Reciprocal Rank Fusion of VectorIndex and BM25Index."""

    _RRF_K = 60

    def __init__(self, passages, encoder):
        self.passages = passages
        self._vec = None if getattr(encoder, 'model', True) is None else VectorIndex(passages, encoder)
        self._bm25 = BM25Index(passages)

    def search(self, question: str, limit: int = 8, candidates=None):
        if not self.passages:
            return []

        vec_hits = self._vec.search(question, limit=limit * 2, candidates=candidates) if self._vec else []
        bm25_hits = self._bm25.search(question, limit=limit * 2, candidates=candidates)

        rrf: dict = {}
        all_p: dict = {}
        for rank, (p, _) in enumerate(vec_hits):
            pid = id(p)
            rrf[pid] = rrf.get(pid, 0.0) + 1.0 / (self._RRF_K + rank + 1)
            all_p[pid] = p
        for rank, (p, _) in enumerate(bm25_hits):
            pid = id(p)
            rrf[pid] = rrf.get(pid, 0.0) + 1.0 / (self._RRF_K + rank + 1)
            all_p[pid] = p

        ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)
        return [(all_p[pid], score) for pid, score in ranked[:limit]]
