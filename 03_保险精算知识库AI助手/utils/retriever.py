from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ModuleNotFoundError:  # Keep the demo runnable when scikit-learn is not installed yet.
    TfidfVectorizer = None
    cosine_similarity = None


@dataclass
class SearchResult:
    id: str
    category: str
    question: str
    answer: str
    source: str
    keywords: str
    score: float


class KnowledgeRetriever:
    def __init__(self, knowledge_base: pd.DataFrame):
        self.knowledge_base = knowledge_base.fillna("").copy()
        self.documents = (
            self.knowledge_base["category"].astype(str)
            + " "
            + self.knowledge_base["question"].astype(str)
            + " "
            + self.knowledge_base["answer"].astype(str)
            + " "
            + self.knowledge_base["keywords"].astype(str)
        )
        self.vectorizer = None
        self.matrix = None
        self.document_ngrams = [_char_ngrams(doc) for doc in self.documents]
        if TfidfVectorizer is not None and cosine_similarity is not None:
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=False)
            self.matrix = self.vectorizer.fit_transform(self.documents)

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if not query.strip():
            return []
        if self.vectorizer is not None and self.matrix is not None and cosine_similarity is not None:
            query_vector = self.vectorizer.transform([query])
            scores = cosine_similarity(query_vector, self.matrix).flatten()
        else:
            scores = pd.Series(
                [
                    _fallback_score(query, str(document), str(self.knowledge_base.iloc[idx]["question"]))
                    for idx, document in enumerate(self.documents)
                ]
            ).to_numpy()
        top_indices = scores.argsort()[::-1][:top_k]

        results: list[SearchResult] = []
        for idx in top_indices:
            row = self.knowledge_base.iloc[idx]
            results.append(
                SearchResult(
                    id=str(row["id"]),
                    category=str(row["category"]),
                    question=str(row["question"]),
                    answer=str(row["answer"]),
                    source=str(row["source"]),
                    keywords=str(row["keywords"]),
                    score=float(scores[idx]),
                )
            )
        return results


def load_knowledge_base(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = ["id", "category", "question", "answer", "source", "keywords"]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"知识库缺少字段：{', '.join(missing)}")
    return data


def _char_ngrams(text: str, min_n: int = 2, max_n: int = 4) -> set[str]:
    compact = "".join(str(text).split())
    if not compact:
        return set()
    grams: set[str] = set()
    for n in range(min_n, max_n + 1):
        if len(compact) < n:
            grams.add(compact)
        else:
            grams.update(compact[i : i + n] for i in range(len(compact) - n + 1))
    return grams


def _jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


DOMAIN_TERMS = [
    "责任准备金",
    "准备金",
    "生命表",
    "预期寿命",
    "精算现值",
    "生命年金",
    "均衡净保费",
    "毛保费",
    "赔付率",
    "偿付能力",
    "偿付能力充足率",
    "VaR",
    "ES",
    "再保险",
    "风险管理",
    "非寿险",
    "费率厘定",
    "未决赔款",
    "IBNR",
    "现金价值",
    "长寿风险",
    "利率风险",
    "死亡率",
    "qx",
    "px",
    "lx",
    "dx",
    "ex",
    "e0",
    "RAG",
    "引用来源",
]


def _fallback_score(query: str, document: str, question: str) -> float:
    compact_query = _normalize_text(query)
    compact_document = _normalize_text(document)
    compact_question = _normalize_text(question)
    query_ngrams = _char_ngrams(compact_query)
    doc_ngrams = _char_ngrams(compact_document)
    score = _jaccard_similarity(query_ngrams, doc_ngrams)

    if compact_query and compact_query in compact_document:
        score += 0.8
    if compact_question and compact_question in compact_query:
        score += 0.55

    for term in DOMAIN_TERMS:
        if term in query and term in document:
            score += 0.22
        if term in query and term in question:
            score += 0.28

    query_chars = set(compact_query)
    question_chars = set(compact_question)
    if query_chars and question_chars:
        score += 0.15 * (len(query_chars & question_chars) / len(query_chars | question_chars))
    return score


def _normalize_text(text: str) -> str:
    punctuation = " \t\r\n，。？！；：、“”‘’（）()【】[]《》<>.,!?;:\"'"
    return "".join(ch for ch in str(text) if ch not in punctuation)
