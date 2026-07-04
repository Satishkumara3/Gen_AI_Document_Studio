from pathlib import Path
from typing import List, Tuple
import math
import pickle
import re
from collections import Counter

from langchain_core.documents import Document
from config import settings


class RetrievalService:
    def __init__(self):
        self.index_path = Path(settings.DATA_DIR) / "simple_index.pkl"
        self.documents: List[Document] = []
        self.doc_term_freqs: List[Counter] = []
        self.idf = {}

        self.stopwords = {
            "what", "is", "my", "the", "a", "an", "of", "to", "in", "on", "for",
            "and", "or", "with", "do", "does", "did", "tell", "me", "about",
            "please", "who", "whom", "this", "that", "it", "am", "are", "was",
            "were", "be", "been", "being"
        }

        if self.index_path.exists():
            self._load_index()

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        tokens = re.findall(r"\b[a-zA-Z0-9]+\b", text)
        return [t for t in tokens if t not in self.stopwords]

    def _expand_query(self, query: str) -> List[str]:
        query_lower = query.lower().strip()
        tokens = self._tokenize(query)

        expansions = []

        if "name" in query_lower:
            expansions.extend(["name", "full", "candidate", "person", "aditya", "yadav"])

        if "email" in query_lower:
            expansions.extend(["email", "gmail", "contact"])

        if "phone" in query_lower or "number" in query_lower:
            expansions.extend(["phone", "mobile", "contact"])

        if "college" in query_lower or "university" in query_lower or "education" in query_lower:
            expansions.extend(["education", "university", "college", "bachelor"])

        if "skills" in query_lower:
            expansions.extend(["skills", "python", "machine", "learning"])

        return list(set(tokens + expansions))

    def _build_statistics(self):
        doc_freq = Counter()

        for doc in self.documents:
            tokens = self._tokenize(doc.page_content)
            term_freq = Counter(tokens)
            self.doc_term_freqs.append(term_freq)

            for token in set(tokens):
                doc_freq[token] += 1

        total_docs = len(self.documents)
        self.idf = {
            token: math.log((total_docs + 1) / (freq + 1)) + 1
            for token, freq in doc_freq.items()
        }

    def _save_index(self):
        payload = {
            "documents": self.documents,
            "doc_term_freqs": self.doc_term_freqs,
            "idf": self.idf,
        }
        with open(self.index_path, "wb") as f:
            pickle.dump(payload, f)

    def _load_index(self):
        with open(self.index_path, "rb") as f:
            payload = pickle.load(f)

        self.documents = payload["documents"]
        self.doc_term_freqs = payload["doc_term_freqs"]
        self.idf = payload["idf"]

    def build_index(self, documents: List[Document]) -> None:
        if not documents:
            raise ValueError("No documents provided for indexing.")

        self.documents = documents
        self.doc_term_freqs = []
        self.idf = {}

        self._build_statistics()
        self._save_index()

    def _score_document(self, query_tokens: List[str], doc_idx: int) -> float:
        tf = self.doc_term_freqs[doc_idx]
        doc = self.documents[doc_idx]
        content_lower = doc.page_content.lower()

        score = 0.0

        for token in query_tokens:
            if token in tf:
                score += tf[token] * self.idf.get(token, 0.0)

        # heuristic boosts for resume-like top info
        if "name" in query_tokens and re.search(r"\b[a-z]+\s+[a-z]+\b", content_lower):
            score += 1.5

        if any(tok in query_tokens for tok in ["email", "contact"]) and "@" in content_lower:
            score += 2.0

        if any(tok in query_tokens for tok in ["education", "college", "university"]) and (
            "university" in content_lower or "college" in content_lower
        ):
            score += 2.0

        if "skills" in query_tokens and "skills" in content_lower:
            score += 2.0

        # small boost to earlier chunks in resumes/docs
        chunk_index = doc.metadata.get("chunk_index", 999)
        if isinstance(chunk_index, int):
            score += max(0, 1.0 - 0.1 * chunk_index)

        return score

    def search(self, query: str, top_k: int = 4) -> List[Tuple[Document, float]]:
        if not self.documents:
            if self.index_path.exists():
                self._load_index()
            else:
                raise ValueError("No index found. Please process documents first.")

        query_tokens = self._expand_query(query)
        if not query_tokens:
            return []

        scored = []
        for idx, doc in enumerate(self.documents):
            score = self._score_document(query_tokens, idx)
            if score > 0:
                scored.append((doc, float(score)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def clear_index(self) -> None:
        self.documents = []
        self.doc_term_freqs = []
        self.idf = {}

        if self.index_path.exists():
            self.index_path.unlink()


indexer = RetrievalService()