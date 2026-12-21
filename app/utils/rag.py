"""EduBalance Surabaya - RAG: pemrosesan dokumen, embedding, vector store (FAISS dengan fallback NumPy), dan retrieval."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from edu_common import KB_DIR, MODELS_LLM, load_json, save_json

SUPPORTED_EXT = {".pdf", ".docx", ".txt", ".md"}
RAG_PATHS = {
    "chunks": MODELS_LLM / "kb_chunks.jsonl",
    "embeddings": MODELS_LLM / "kb_embeddings.npy",
    "faiss": MODELS_LLM / "kb_faiss.index",
    "manifest": MODELS_LLM / "kb_manifest.json",
}
DEFAULT_RAG_CONFIG = {
    "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "chunk_size": 900, "chunk_overlap": 150, "top_k": 4, "min_score": 0.30,
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\u00a0", " ")
    text = re.sub(r"-\n(?=\w)", "", text)          # sambung kata yang terpotong di akhir baris
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_document(path: Path) -> List[Tuple[str, Optional[int]]]:
    """Mengembalikan daftar (teks, nomor_halaman|None)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in {".txt", ".md"}:
        return [(path.read_text(encoding="utf-8", errors="ignore"), None)]
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise ImportError("Membaca PDF memerlukan 'pypdf' (pip install pypdf).") from e
        reader = PdfReader(str(path))
        return [((p.extract_text() or ""), i + 1) for i, p in enumerate(reader.pages)]
    if ext == ".docx":
        try:
            import docx
        except ImportError as e:
            raise ImportError("Membaca DOCX memerlukan 'python-docx' (pip install python-docx).") from e
        d = docx.Document(str(path))
        paras = [p.text for p in d.paragraphs if p.text.strip()]
        for t in d.tables:
            for row in t.rows:
                paras.append(" | ".join(c.text.strip() for c in row.cells))
        return [("\n".join(paras), None)]
    raise ValueError(f"Format tidak didukung: {ext}")


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Pemotongan sadar-paragraf dengan overlap karakter."""
    text = clean_text(text)
    if not text:
        return []
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: List[str] = []
    for p in paras:
        while len(p) > chunk_size:
            cut = p.rfind(". ", 0, chunk_size)
            cut = cut + 1 if cut > chunk_size * 0.4 else chunk_size
            pieces.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            pieces.append(p)
    chunks, cur = [], ""
    for piece in pieces:
        if len(cur) + len(piece) + 1 <= chunk_size:
            cur = (cur + "\n" + piece).strip()
        else:
            if cur:
                chunks.append(cur)
            tail = cur[-overlap:] if cur and overlap > 0 else ""
            cur = (tail + "\n" + piece).strip() if tail else piece
    if cur:
        chunks.append(cur)
    return chunks


def discover_documents(kb_dir: Path = KB_DIR) -> List[Path]:
    kb_dir = Path(kb_dir)
    if not kb_dir.exists():
        return []
    return sorted(p for p in kb_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXT and not p.name.startswith("."))


def build_chunks(kb_dir: Path = KB_DIR, chunk_size: int = 900, overlap: int = 150) -> Tuple[List[Dict], List[Dict]]:
    """Mengembalikan (chunks, laporan_dokumen). Setiap chunk membawa metadata sumber yang dapat dilacak."""
    chunks, report = [], []
    for path in discover_documents(kb_dir):
        rel = str(path.relative_to(kb_dir))
        try:
            sha = file_sha256(path)
            pages = read_document(path)
        except Exception as e:  # noqa: BLE001
            report.append({"sumber": rel, "status": f"gagal: {type(e).__name__}: {e}", "n_chunk": 0})
            continue
        n = 0
        for text, page in pages:
            for ci, ch in enumerate(chunk_text(text, chunk_size, overlap)):
                chunks.append({"chunk_id": f"{sha[:10]}-{page or 0}-{ci}", "text": ch, "source": rel, "page": page,
                               "doc_sha256": sha, "chunk_index": n, "title": path.stem})
                n += 1
        report.append({"sumber": rel, "status": "ok" if n else "kosong (tidak ada teks terbaca)", "n_chunk": n, "sha256": sha})
    return chunks, report


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError("Embedding memerlukan 'sentence-transformers' (pip install sentence-transformers).") from e
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        emb = self._load().encode(texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(emb, dtype="float32")


def build_index(kb_dir: Path = KB_DIR, config: Optional[Dict] = None, force: bool = False) -> Dict:
    """Membangun (atau memperbarui bila dokumen/konfigurasi berubah) vector store pada models/llm."""
    cfg = {**DEFAULT_RAG_CONFIG, **(config or {})}
    MODELS_LLM.mkdir(parents=True, exist_ok=True)
    docs = discover_documents(kb_dir)
    signature = {"files": {str(p.relative_to(kb_dir)): file_sha256(p) for p in docs},
                 "embedding_model": cfg["embedding_model"], "chunk_size": cfg["chunk_size"], "chunk_overlap": cfg["chunk_overlap"]}
    if not force and RAG_PATHS["manifest"].exists() and RAG_PATHS["embeddings"].exists():
        old = load_json(RAG_PATHS["manifest"])
        if old.get("signature") == signature:
            return {**old, "status": "tidak_berubah"}
    chunks, report = build_chunks(kb_dir, cfg["chunk_size"], cfg["chunk_overlap"])
    if not chunks:
        raise ValueError(f"Tidak ada teks yang dapat diindeks dari '{kb_dir}'. Tambahkan dokumen (.pdf/.docx/.txt/.md).")
    emb = Embedder(cfg["embedding_model"]).encode([c["text"] for c in chunks])
    np.save(RAG_PATHS["embeddings"], emb)
    with open(RAG_PATHS["chunks"], "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    faiss_ok = False
    try:
        import faiss
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        faiss.write_index(index, str(RAG_PATHS["faiss"]))
        faiss_ok = True
    except ImportError:
        pass
    manifest = {"signature": signature, "config": cfg, "n_dokumen": len(docs), "n_chunk": len(chunks),
                "dimensi_embedding": int(emb.shape[1]), "faiss_digunakan": faiss_ok, "laporan_dokumen": report, "status": "dibangun"}
    save_json(manifest, RAG_PATHS["manifest"])
    return manifest


class RAGRetriever:
    """Semantic search atas vector store tersimpan. Hanya membaca artefak (tanpa membangun ulang)."""

    def __init__(self):
        for k in ("chunks", "embeddings", "manifest"):
            if not RAG_PATHS[k].exists():
                raise FileNotFoundError(f"Indeks RAG belum ada ({RAG_PATHS[k].name}). Jalankan Notebook 3 (bagian membangun indeks).")
        self.manifest = load_json(RAG_PATHS["manifest"])
        self.cfg = {**DEFAULT_RAG_CONFIG, **self.manifest.get("config", {})}
        with open(RAG_PATHS["chunks"], encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f if line.strip()]
        self.emb = np.load(RAG_PATHS["embeddings"])
        self.embedder = Embedder(self.cfg["embedding_model"])
        self.index = None
        if RAG_PATHS["faiss"].exists():
            try:
                import faiss
                self.index = faiss.read_index(str(RAG_PATHS["faiss"]))
            except ImportError:
                self.index = None

    def search(self, query: str, top_k: Optional[int] = None, min_score: Optional[float] = None) -> List[Dict]:
        query = (query or "").strip()
        if not query:
            return []
        k = min(int(top_k or self.cfg["top_k"]), len(self.chunks))
        thr = self.cfg["min_score"] if min_score is None else min_score
        q = self.embedder.encode([query])
        if self.index is not None:
            scores, idx = self.index.search(q, k)
            pairs = list(zip(idx[0].tolist(), scores[0].tolist()))
        else:
            sims = (self.emb @ q[0])
            order = np.argsort(-sims)[:k]
            pairs = [(int(i), float(sims[i])) for i in order]
        out = []
        for i, s in pairs:
            if i < 0 or s < thr:
                continue
            c = self.chunks[i]
            out.append({"teks": c["text"], "sumber": c["source"], "halaman": c["page"], "skor": round(float(s), 4), "chunk_id": c["chunk_id"]})
        return out
