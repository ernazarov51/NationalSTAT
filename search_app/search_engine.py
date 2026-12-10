import hashlib
import os
import pickle
import re
from dataclasses import dataclass

import numpy as np
import pymupdf
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
TOP_K = 10
SEMANTIC_CANDIDATES = 20
KEYWORD_CANDIDATES = 10
CHUNK_WORDS = 120
OVERLAP_WORDS = 40
SEMANTIC_WEIGHT = 0.7
CACHE_DIR = ".cache"
CACHE_VERSION = "v2"
MIN_PAGE_WORDS = 5
MAX_SEQ_LEN = 512

APOSTROPHES = "ʻʼ‘’`´′ʹ"

CYR_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "ғ": "g'", "д": "d", "е": "e",
    "ё": "yo", "ж": "j", "з": "z", "и": "i", "й": "y", "к": "k", "қ": "q",
    "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s",
    "т": "t", "у": "u", "ў": "o'", "ф": "f", "х": "x", "ҳ": "h", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "'", "ь": "", "ы": "i", "э": "e",
    "ю": "yu", "я": "ya",
}
CYR_RE = re.compile(r"[а-яёўқғҳ]")

STOPWORDS = set("""
qanday qanaqa qancha nima nimaga nega nechta necha qayer qayerda qayerga qachon kim qaysi
qilish qilinadi qilaman qilsa kerak mumkin bo'ladi bo'lsa bo'lib bo'lgan bo'lishi
va bilan uchun bu shu u ular uning ham esa yoki lekin ammo deb emas edi har bir hamda
men sen biz siz o'z agar keyin oldin orqali kabi
""".split())


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cyr_to_lat(text: str) -> str:
    out = []
    for i, ch in enumerate(text):
        if ch == "е" and (i == 0 or not text[i - 1].isalpha()):
            out.append("ye")
        else:
            out.append(CYR_TO_LAT.get(ch, ch))
    return "".join(out)


def normalize(text: str) -> str:
    text = text.lower()
    for ch in APOSTROPHES:
        text = text.replace(ch, "'")
    if CYR_RE.search(text):
        text = cyr_to_lat(text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return [w[:5] for w in re.findall(r"[a-z0-9']+", text)
            if len(w) > 1 and w not in STOPWORDS]


@dataclass
class Chunk:
    file: str
    page: int
    text: str
    norm: str


def extract_chunks(path: str, original_name: str) -> tuple[list[Chunk], list[int]]:
    chunks, empty_pages = [], []
    with pymupdf.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            raw = page.get_text("text")
            raw = re.sub(r"(\w)-\n(\w)", r"\1\2", raw)
            raw = "\n".join(l for l in raw.splitlines() if not l.strip().isdigit())
            words = raw.split()
            if len(words) < MIN_PAGE_WORDS:
                empty_pages.append(pno)
                continue
            step = CHUNK_WORDS - OVERLAP_WORDS
            for start in range(0, max(len(words) - OVERLAP_WORDS, 1), step):
                piece = " ".join(words[start:start + CHUNK_WORDS])
                chunks.append(Chunk(original_name, pno, piece, normalize(piece)))
    return chunks, empty_pages


class Reranker:
    def __init__(self, name: str, device: str):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        if device == "cuda":
            self.model.half()

    @torch.inference_mode()
    def score(self, query: str, passages: list[str], batch_size: int = 16) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        order = np.argsort([len(p) for p in passages])
        out = np.zeros(len(passages), dtype=np.float32)
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = self.tokenizer([query] * len(idx), [passages[i] for i in idx],
                                 padding=True, truncation=True, max_length=MAX_SEQ_LEN,
                                 return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.view(-1).float()
            out[idx] = torch.sigmoid(logits).cpu().numpy()
        return out


class ModelEngine:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.device = pick_device()
        print(f"Modellar yuklanmoqda (qurilma: {self.device})...")
        self.model = SentenceTransformer(EMBED_MODEL, device=self.device)
        self.model.max_seq_length = MAX_SEQ_LEN
        if self.device == "cuda":
            self.model.half()
        self.reranker = Reranker(RERANK_MODEL, self.device) if RERANK_MODEL else None
        dim_fn = getattr(self.model, "get_embedding_dimension", None) or \
            self.model.get_sentence_embedding_dimension
        self.dim = dim_fn()
        print("Modellar tayyor!")

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.model.encode(
            texts, batch_size=16, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False
        ).astype(np.float32)


class DynamicSearchIndex:
    def __init__(self, use_rerank: bool = True):
        self.engine = ModelEngine.get_instance()
        self.use_rerank = use_rerank
        self.embeddings = np.zeros((0, self.engine.dim), dtype=np.float32)
        self.chunks: list[Chunk] = []
        self.bm25 = None

    def _cache_path(self, path: str) -> str:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        h.update(f"{CACHE_VERSION}|{EMBED_MODEL}|{CHUNK_WORDS}|{OVERLAP_WORDS}".encode())
        return os.path.join(CACHE_DIR, h.hexdigest() + ".pkl")

    def add_pdf(self, path: str, original_name: str) -> list[int]:
        if not os.path.exists(path):
            return []
        os.makedirs(CACHE_DIR, exist_ok=True)
        cache = self._cache_path(path)
        if os.path.exists(cache):
            with open(cache, "rb") as f:
                chunks, emb, empty = pickle.load(f)
            for c in chunks:
                c.file = original_name
        else:
            chunks, empty = extract_chunks(path, original_name)
            emb = self.engine.embed([c.norm for c in chunks])
            with open(cache, "wb") as f:
                pickle.dump((chunks, emb, empty), f)

        self.chunks.extend(chunks)
        if len(emb) > 0:
            self.embeddings = np.vstack([self.embeddings, emb])
        return empty

    def build(self, file_items: list[dict]) -> dict:
        warnings = {}
        for item in file_items:
            empty = self.add_pdf(item["path"], item["name"])
            if empty:
                warnings[item["name"]] = empty
        if self.chunks:
            self.bm25 = BM25Okapi([tokenize(c.norm) for c in self.chunks])
        return warnings

    def search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        if not self.chunks or not query.strip():
            return []
        q = normalize(query)

        semantic = np.clip(self.embeddings @ self.engine.embed([q])[0], 0, 1)
        bm = self.bm25.get_scores(tokenize(q))
        keyword = bm / bm.max() if bm.max() > 0 else np.zeros_like(bm)

        if not self.use_rerank or self.engine.reranker is None:
            final = SEMANTIC_WEIGHT * semantic + (1 - SEMANTIC_WEIGHT) * keyword
            order = np.argsort(-final)
            score_of = final
        else:
            cand = list(np.argsort(-semantic)[:SEMANTIC_CANDIDATES])
            if bm.max() > 0:
                cand += list(np.argsort(-bm)[:KEYWORD_CANDIDATES])
            cand = list(dict.fromkeys(int(i) for i in cand))
            scores = self.engine.reranker.score(q, [self.chunks[i].norm for i in cand])
            score_of = dict(zip(cand, scores.tolist()))
            order = sorted(cand, key=lambda i: -score_of[i])

        results, seen = [], set()
        for i in order:
            i = int(i)
            c = self.chunks[i]
            if (c.file, c.page) in seen:
                continue
            seen.add((c.file, c.page))
            results.append({
                "file": c.file,
                "page": c.page,
                "text": c.text,
                "score": round(float(score_of[i]) * 100, 1),
                "semantic": round(float(semantic[i]) * 100, 1),
                "keyword": round(float(keyword[i]) * 100, 1),
            })
            if len(results) == top_k:
                break
        return results