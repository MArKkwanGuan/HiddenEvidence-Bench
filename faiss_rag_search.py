#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
基于 FAISS 的 Cell Type + Gene 全库文献 RAG 检索流程

新流程 (6 steps):
    Step 1: 输入解析 (paper title, cell type, gene list)
    Step 2: 实体标准化 (cell type normalization, gene alias expansion, Greek/slash/case normalization)
    Step 3: 严格检索 (exact phrase, gene alias group, co-occurrence)
    Step 4: 证据重排 (gene coverage, cell-gene distance, context, title similarity)
    Step 5: Fallback 检索 (relax criteria if results < N)
    Step 6: 输出诊断 (exact/strong/partial/weak, evidence sentence, reject reason)
"""

import json
import os
import re
import time
from collections import defaultdict
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd


GENE_ALIASES = {
    "TNFα": ["TNFα", "TNF-alpha", "TNF alpha", "TNF", "TNFA"],
    "TGFβ": ["TGFβ", "TGF-beta", "TGF beta", "TGFB", "TGFB1"],
    "Cx43": ["Cx43", "Connexin 43", "GJA1"],
    "P2rx4": ["P2rx4", "P2RX4"],
    "COL1A1": ["COL1A1"],
    "COL1A2": ["COL1A2"],
    "NGFR": ["NGFR"],
    "CD74": ["CD74"],
}

CELL_SYNONYMS = {
    "airway fibroblasts": ["airway fibroblast", "bronchial fibroblast", "lung fibroblast"],
    "stromal cells": ["stromal cell", "stroma"],
    "Schwann cells": ["Schwann cell", "SCs"],
    "immune cells": ["immune cell", "leukocyte", "white blood cell"],
    "lipofibroblasts": ["lipofibroblast", "LIF"],
    "lipofibroblast precursors": ["lipofibroblast precursor", "LIF precursor"],
    "basal cells": ["basal cell", "basal epithelial cell"],
    "basal cell subset": ["basal cell subset", "basal subset", "basal cluster"],
    "goblet cells": ["goblet cell", "secretory cell"],
    "macrophages": ["macrophage", "Mφ", "Mϕ"],
    "lung fibroblasts": ["lung fibroblast", "pulmonary fibroblast"],
    "airway epithelium": ["airway epithelial cell", "bronchial epithelial cell"],
}

BASE_URL = os.getenv("LLM_BASE_URL", "https://uni-api.cstcloud.cn/v1/").rstrip("/") + "/"
MODEL_NAME = os.getenv("LLM_MODEL", "qwen3-embedding:8b").strip()
RERANKER_MODEL = os.getenv("LLM_RERANKER_MODEL", "qwen3-reranker:8b").strip()
HARDCODED_API_KEYS = [
    "ac008e9cbe62d89dbd846dc68218c6ba59460835073f0710cebc0517532450a5",
    "47db5e9bebf7b7738bb4c49cdaa9bec377c9537f93e5fbe38a5728595ba0d065",
]
API_TIMEOUT = float(os.getenv("STEP_EMBED_API_TIMEOUT", "10"))
BATCH_EMBED_SIZE = max(int(os.getenv("STEP_EMBED_BATCH_SIZE", "32")), 0)
FALLBACK_THRESHOLD = 1

POSITIVE_EVIDENCE_TERMS = [
    "express", "expressed", "expression", "marker", "markers", "marked by",
    "enriched", "upregulated", "increased", "positive for", "secrete", "secreted",
    "produce", "produced", "associated", "characterized by", "identified by",
]

NEGATIVE_EVIDENCE_TERMS = [
    "not express", "not expressed", "no expression", "without expression", "lack expression",
    "lacks expression", "negative for", "undetectable", "failed to detect", "decreased",
    "downregulated", "not associated", "independent of", "rather than", "unlike",
]

LOW_VALUE_SECTIONS = [
    "reference", "references", "acknowledgement", "acknowledgements", "funding",
    "author contributions", "supplementary", "methods", "materials and methods",
]


def normalize_text(text: str) -> str:
    text = text.lower()
    text = text.replace("α", "alpha")
    text = text.replace("β", "beta")
    text = text.replace("γ", "gamma")
    text = text.replace("δ", "delta")
    text = text.replace("ε", "epsilon")
    text = text.replace("μ", "micro")
    text = text.replace("-", " ")
    text = text.replace("_", " ")
    text = text.replace("/", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


@lru_cache(maxsize=20000)
def normalize_text_cached(text: str) -> str:
    return normalize_text(text)


# 全局正则缓存
_GENE_PATTERN_CACHE: Dict[str, re.Pattern] = {}
_CELL_PATTERN_CACHE: Dict[str, re.Pattern] = {}


def get_gene_pattern(gene_norm: str) -> re.Pattern:
    if gene_norm not in _GENE_PATTERN_CACHE:
        _GENE_PATTERN_CACHE[gene_norm] = re.compile(
            r"\b" + re.escape(gene_norm) + r"\b"
        )
    return _GENE_PATTERN_CACHE[gene_norm]


def get_cell_pattern(cell_norm: str) -> re.Pattern:
    if cell_norm not in _CELL_PATTERN_CACHE:
        _CELL_PATTERN_CACHE[cell_norm] = re.compile(re.escape(cell_norm))
    return _CELL_PATTERN_CACHE[cell_norm]


def batch_count_gene_hits(text_norm: str, gene_aliases: list[str]) -> int:
    if not gene_aliases:
        return 0
    patterns = [get_gene_pattern(normalize_text_cached(gene)) for gene in gene_aliases]
    hits = 0
    for pat in patterns:
        if pat.search(text_norm):
            hits += 1
    return hits


def expand_gene_aliases(genes: list[str]) -> dict[str, list[str]]:
    expanded = {}
    for gene in genes:
        expanded[gene] = GENE_ALIASES.get(gene, [gene])
    return expanded


def get_cell_synonyms(cell_type: str) -> list[str]:
    synonyms = [cell_type]
    cell_norm = normalize_text_cached(cell_type)
    for key, syns in CELL_SYNONYMS.items():
        if normalize_text_cached(key) == cell_norm:
            synonyms.extend(syns)
            break
    return synonyms


def parse_input(
    cell_type: str,
    genes: List[str],
    tissue: Optional[str] = None,
    species: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "cell_type": cell_type.strip(),
        "genes": [g.strip() for g in genes if g.strip()],
        "tissue": tissue.strip() if tissue else None,
        "species": species.strip() if species else None,
    }


def build_query_variants(
    cell_type: str,
    genes: list[str],
    tissue: Optional[str] = None,
    species: Optional[str] = None,
) -> list[str]:
    gene_text = " and ".join(genes)
    queries = [
        f"{cell_type} expressing {gene_text}",
        f"{cell_type} marker genes {gene_text}",
        f"{gene_text} associated with {cell_type}",
        f"evidence that {cell_type} are associated with {gene_text}",
        f"{gene_text} expression in {cell_type}",
        f"{cell_type} enriched for {gene_text}",
        f"{cell_type} positive for {gene_text}",
        f"{cell_type} characterized by {gene_text}",
    ]
    for gene in genes:
        queries.extend([
            f"{gene} expression in {cell_type}",
            f"{gene} marks {cell_type}",
            f"{cell_type} expresses {gene}",
            f"{cell_type} marker {gene}",
        ])
    modifiers = []
    if tissue:
        modifiers.append(tissue)
    if species:
        modifiers.append(species)
    if modifiers:
        suffix = " in " + " ".join(modifiers)
        queries = [q + suffix for q in queries]
    return list(dict.fromkeys(queries))


def build_fallback_queries(
    cell_type: str,
    genes: list[str],
    tissue: Optional[str] = None,
    species: Optional[str] = None,
) -> list[str]:
    synonyms = get_cell_synonyms(cell_type)
    queries = []
    for syn in synonyms:
        for gene in genes:
            queries.append(f"{syn} {gene}")
            queries.append(f"{gene} in {syn}")
    if tissue:
        queries = [q + f" in {tissue}" for q in queries]
    return queries


def contains_phrase(text: str, phrase: str) -> bool:
    text_norm = normalize_text_cached(text)
    phrase_norm = normalize_text_cached(phrase)
    return phrase_norm in text_norm


def contains_any_term(text: str, terms: List[str]) -> bool:
    text_norm = normalize_text_cached(text)
    return any(normalize_text_cached(term) in text_norm for term in terms)


def section_quality_weight(section: str) -> float:
    section_norm = normalize_text_cached(section or "")
    if not section_norm:
        return 0.0
    if any(term in section_norm for term in LOW_VALUE_SECTIONS):
        return -0.08
    if any(term in section_norm for term in ["abstract", "result", "results", "conclusion"]):
        return 0.08
    if any(term in section_norm for term in ["discussion", "introduction"]):
        return 0.03
    return 0.0


def evidence_polarity(span: str) -> Tuple[str, float]:
    span_norm = normalize_text_cached(span)
    if any(term in span_norm for term in NEGATIVE_EVIDENCE_TERMS):
        return "negative", -0.25
    if any(term in span_norm for term in POSITIVE_EVIDENCE_TERMS):
        return "positive", 0.12
    return "neutral", 0.0


def count_gene_hits(text: str, gene_aliases: list[str]) -> int:
    text_norm = normalize_text_cached(text)
    return batch_count_gene_hits(text_norm, gene_aliases)


def hard_filter_strict(hit: Dict[str, Any], cell_type: str, gene_aliases: list[str]) -> bool:
    text = hit["doc"]["text"]
    has_cell = contains_phrase(text, cell_type)
    gene_hit_count = count_gene_hits(text, gene_aliases)
    return has_cell and gene_hit_count > 0


def hard_filter_relaxed(hit: Dict[str, Any], cell_synonyms: list[str], gene_aliases: list[str]) -> bool:
    text = hit["doc"]["text"]
    has_cell = any(contains_phrase(text, syn) for syn in cell_synonyms)
    gene_hit_count = count_gene_hits(text, gene_aliases)
    return has_cell and gene_hit_count > 0


class _SimpleBM25:
    def __init__(self, tokenized_docs: List[List[str]], k1: float = 1.5, b: float = 0.75,
                 inverted_index: Optional[Dict[str, List[int]]] = None):
        self.k1 = k1
        self.b = b
        self.tokenized_docs = tokenized_docs
        self.N = len(tokenized_docs)
        self.avgdl = sum(len(d) for d in tokenized_docs) / self.N if self.N > 0 else 0.0
        self.df: Dict[str, int] = {}
        self._inverted_index = inverted_index
        for doc in tokenized_docs:
            seen = set(doc)
            for token in seen:
                self.df[token] = self.df.get(token, 0) + 1

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float64)
        for token in query_tokens:
            df = self.df.get(token, 0)
            if df == 0:
                continue
            idf = np.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
            if self._inverted_index is not None:
                candidate_indices = self._inverted_index.get(token, [])
            else:
                candidate_indices = range(self.N)
            for idx in candidate_indices:
                doc = self.tokenized_docs[idx]
                tf = doc.count(token)
                if tf == 0:
                    continue
                dl = len(doc)
                denom = tf + self.k1 * (1 - self.b + self.b * (dl / self.avgdl))
                scores[idx] += idf * (tf * (self.k1 + 1)) / denom
        return scores


def merge_hits(*hit_lists: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for hit_list in hit_lists:
        for hit in hit_list:
            doc = hit.get("doc", {})
            key = doc.get("record_id") or id(doc)
            if key not in merged:
                hit.setdefault("queries", [hit.get("query", "")])
                hit.setdefault("query_hit_count", len(hit.get("queries", [])) or 1)
                merged[key] = hit
                continue
            existing = merged[key]
            existing["query_hit_count"] = existing.get("query_hit_count", 1) + hit.get("query_hit_count", 1)
            existing_queries = existing.setdefault("queries", [])
            for query in hit.get("queries", [hit.get("query", "")]):
                if query and query not in existing_queries:
                    existing_queries.append(query)
            if hit.get("distance", 0) > existing.get("distance", 0):
                existing["distance"] = hit.get("distance", 0)
                existing["best_faiss_rank"] = hit.get("best_faiss_rank", existing.get("best_faiss_rank", 999999))
                existing["query"] = hit.get("query", existing.get("query", ""))
            existing["lexical_score"] = max(existing.get("lexical_score", 0), hit.get("lexical_score", 0))
            existing["retrieval_sources"] = sorted(set(existing.get("retrieval_sources", []) + hit.get("retrieval_sources", [])))
    return list(merged.values())


def reciprocal_rank_fusion(
    *hit_lists: List[Dict[str, Any]],
    k: int = 60,
) -> List[Dict[str, Any]]:
    """Reciprocal Rank Fusion (RRF) for merging multiple ranked hit lists.

    Each hit list is treated as a ranked list from a different retrieval source.
    The fused score for a document is the sum of 1 / (k + rank) across all lists
    where the document appears. Documents are then sorted by the fused score.
    """
    # Assign source labels for tracking
    source_labels = [
        "semantic", "semantic", "bm25", "lexical", "fulltext"
    ]
    if len(hit_lists) != len(source_labels):
        source_labels = [f"source_{i}" for i in range(len(hit_lists))]

    doc_scores: Dict[str, float] = {}
    doc_hits: Dict[str, Dict[str, Any]] = {}
    doc_sources: Dict[str, set] = defaultdict(set)

    for source_label, hit_list in zip(source_labels, hit_lists):
        for rank, hit in enumerate(hit_list, start=1):
            doc = hit.get("doc", {})
            key = str(doc.get("record_id") or id(doc))
            score = 1.0 / (k + rank)
            doc_scores[key] = doc_scores.get(key, 0.0) + score
            if key not in doc_hits:
                doc_hits[key] = hit
            doc_sources[key].add(source_label)

    # Build merged hits with RRF score and combined metadata
    merged = []
    for key, hit in doc_hits.items():
        hit["rrf_score"] = doc_scores[key]
        hit["retrieval_sources"] = sorted(doc_sources[key])
        hit.setdefault("queries", [])
        hit.setdefault("query_hit_count", 1)
        merged.append(hit)

    merged.sort(key=lambda x: x["rrf_score"], reverse=True)
    return merged


# 预编译句子分割正则
_SENTENCE_SPLIT_PATTERN = re.compile(r"[^.!?]*[.!?]*")


def split_sentences(text: str) -> List[Tuple[int, int, str]]:
    sentences = []
    for m in _SENTENCE_SPLIT_PATTERN.finditer(text):
        s = m.group().strip()
        if s:
            sentences.append((m.start(), m.end(), s))
    return sentences


def extract_evidence_span(
    text: str,
    cell_type: str,
    gene_aliases: list[str],
    max_span_length: int = 500,
) -> Tuple[str, int, List[str]]:
    text_norm = normalize_text_cached(text)
    cell_norm = normalize_text_cached(cell_type)
    cell_pattern = get_cell_pattern(cell_norm)
    cell_positions = [m.start() for m in cell_pattern.finditer(text_norm)]
    if not cell_positions:
        return text[:max_span_length], 0, []

    sentences = split_sentences(text)

    gene_patterns = []
    for gene in gene_aliases:
        gene_norm = normalize_text_cached(gene)
        gene_patterns.append((gene, get_gene_pattern(gene_norm)))

    best_span = ""
    best_score = -1.0
    best_proximity = 0
    best_genes: List[str] = []

    for cp in cell_positions:
        for gene, gene_pat in gene_patterns:
            for gm in gene_pat.finditer(text_norm):
                gp = gm.start()
                distance = abs(cp - gp)
                if distance > 800:
                    continue

                if distance <= 100:
                    proximity = 3
                elif distance <= 300:
                    proximity = 2
                else:
                    proximity = 1

                start = min(cp, gp)
                end = max(cp, gp) + len(gm.group())

                for sent_start, sent_end, sent_text in sentences:
                    if sent_start <= start and end <= sent_end:
                        span = sent_text
                        break
                else:
                    span_start = max(0, start - 50)
                    span_end = min(len(text), end + 50)
                    span = text[span_start:span_end]

                if len(span) > max_span_length:
                    span = span[:max_span_length]

                polarity, polarity_bonus = evidence_polarity(span)
                explicit_bonus = 0.2 if polarity == "positive" else 0.0
                distance_bonus = max(0.0, 1.0 - distance / 800.0) * 0.2
                score = proximity + explicit_bonus + polarity_bonus + distance_bonus

                if score > best_score:
                    best_span = span
                    best_score = score
                    best_proximity = proximity
                    best_genes = [gene]
                elif score == best_score and gene not in best_genes:
                    best_genes.append(gene)

    if not best_span:
        for cp in cell_positions:
            for sent_start, sent_end, sent_text in sentences:
                if sent_start <= cp < sent_end:
                    best_span = sent_text
                    break
            if best_span:
                break
        if not best_span:
            best_span = text[:max_span_length]
        best_proximity = 0
        best_genes = []

    return best_span, best_proximity, best_genes


def _extract_evidence_span_worker(args: Tuple[str, str, list]) -> Tuple[str, int, List[str]]:
    text, cell_type, gene_aliases = args
    return extract_evidence_span(text, cell_type, gene_aliases)


def determine_status(
    gene_hits: int,
    proximity_score_val: int,
    total_genes: int,
    evidence_polarity_label: str = "neutral",
) -> Tuple[str, str, int]:
    if evidence_polarity_label == "negative":
        return "false_hit", "evidence contains negation or contradictory expression context", 0
    if gene_hits >= 2 and proximity_score_val >= 3:
        return "strong_hit", "cell type and multiple target genes co-occur in the same evidence span", 3
    elif gene_hits >= 1 and proximity_score_val >= 3:
        return "strong_hit", "cell type and target gene co-occur in the same sentence", 3
    elif gene_hits >= 2 and proximity_score_val >= 2:
        return "partial_hit", "cell type and multiple genes co-occur in neighboring sentences", 2
    elif gene_hits >= 1 and proximity_score_val >= 2:
        return "partial_hit", "cell type and gene co-occur with good proximity", 2
    elif gene_hits >= 1 and proximity_score_val > 0:
        return "weak_hit", "cell type and gene co-occur but relationship is weak", 1
    else:
        return "false_hit", "only keyword match without clear association", 0


def compute_confidence(
    status: str,
    gene_coverage: float,
    evidence_level: int,
    rerank_score: Optional[float],
    evidence_polarity_label: str = "neutral",
    section_bonus: float = 0.0,
) -> float:
    status_scores = {
        "strong_hit": 0.4,
        "partial_hit": 0.25,
        "weak_hit": 0.1,
        "false_hit": 0.0,
    }
    base = status_scores.get(status, 0.0)
    gene_score = min(gene_coverage * 0.35, 0.35)
    evidence_score = (evidence_level / 3.0) * 0.1
    rerank_bonus = 0.0
    if rerank_score is not None:
        rerank_bonus = min(rerank_score * 0.2, 0.2)
    polarity_bonus = 0.08 if evidence_polarity_label == "positive" else 0.0
    polarity_penalty = -0.25 if evidence_polarity_label == "negative" else 0.0
    confidence = base + gene_score + evidence_score + rerank_bonus + polarity_bonus + polarity_penalty + section_bonus
    return round(min(max(confidence, 0.0), 0.99), 2)


class APIEmbeddingModel:
    def __init__(
        self,
        base_url: str = BASE_URL,
        model_name: str = MODEL_NAME,
        api_keys: Optional[List[str]] = None,
        batch_size: int = BATCH_EMBED_SIZE,
        timeout: float = API_TIMEOUT,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.batch_size = batch_size if batch_size > 0 else 32
        self.timeout = timeout
        self._api_keys = api_keys or HARDCODED_API_KEYS
        self._key_index = 0
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
                key = self._api_keys[self._key_index % len(self._api_keys)]
                self._client = OpenAI(base_url=self.base_url, api_key=key, timeout=self.timeout)
            except ImportError:
                raise ImportError("openai package is required for API embedding")
        return self._client

    def _rotate_key(self):
        self._key_index += 1
        self._client = None

    def encode(self, texts: List[str], normalize_embeddings: bool = True) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            embedding = self._encode_batch(batch)
            all_embeddings.append(embedding)
        result = np.vstack(all_embeddings)
        if normalize_embeddings:
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            norms[norms == 0] = 1
            result = result / norms
        return result

    def _encode_batch(self, texts: List[str]) -> np.ndarray:
        client = self._get_client()
        for attempt in range(3):
            try:
                response = client.embeddings.create(
                    model=self.model_name,
                    input=texts,
                    encoding_format="float",
                )
                embeddings = [item.embedding for item in response.data]
                return np.array(embeddings, dtype=np.float32)
            except Exception as e:
                if attempt < 2:
                    self._rotate_key()
                    continue
                raise RuntimeError(f"Embedding API failed after 3 attempts: {e}")
        return np.array([], dtype=np.float32)


class APIReranker:
    def __init__(
        self,
        base_url: str = BASE_URL,
        model_name: str = RERANKER_MODEL,
        api_keys: Optional[List[str]] = None,
        timeout: float = API_TIMEOUT,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout
        self._api_keys = api_keys or HARDCODED_API_KEYS
        self._key_index = 0
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
                key = self._api_keys[self._key_index % len(self._api_keys)]
                self._client = OpenAI(base_url=self.base_url, api_key=key, timeout=self.timeout)
            except ImportError:
                raise ImportError("openai package is required for API reranker")
        return self._client

    def _rotate_key(self):
        self._key_index += 1
        self._client = None

    def rerank(self, query: str, documents: List[str], top_n: Optional[int] = None, batch_size: int = 64) -> List[Tuple[int, float]]:
        client = self._get_client()
        all_scores = []

        for batch_start in range(0, len(documents), batch_size):
            batch_docs = documents[batch_start:batch_start + batch_size]
            for attempt in range(3):
                try:
                    from httpx import Timeout
                    timeout = Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)
                    key = self._api_keys[self._key_index % len(self._api_keys)]
                    response = client._client.post(
                        "rerank",
                        json={
                            "model": self.model_name,
                            "query": query,
                            "documents": batch_docs,
                            "top_n": len(batch_docs),
                            "return_documents": False,
                        },
                        headers={"Authorization": f"Bearer {key}"},
                        timeout=timeout,
                    )
                    response.raise_for_status()
                    result = response.json() or {}
                    result_items = result.get("results") or []
                    for item in result_items:
                        if not isinstance(item, dict):
                            continue
                        item_index = item.get("index")
                        relevance_score = item.get("relevance_score")
                        if item_index is None or relevance_score is None:
                            continue
                        idx = batch_start + int(item_index)
                        score = float(relevance_score)
                        all_scores.append((idx, score))
                    break
                except Exception as e:
                    if attempt < 2:
                        self._rotate_key()
                        time.sleep(0.5 * (attempt + 1))
                        continue
                    raise RuntimeError(f"Reranker API failed after 3 attempts: {e}")

        all_scores.sort(key=lambda x: x[1], reverse=True)
        if top_n:
            all_scores = all_scores[:top_n]
        return all_scores


class FAISSNagWorkflow:
    def __init__(
        self,
        index_path: str,
        records_path: str,
        embedding_model: Any = None,
        reranker: Optional[Any] = None,
        top_k: int = 500,
        final_k: int = 20,
        use_reranker: bool = True,
        fallback_threshold: int = FALLBACK_THRESHOLD,
        fast_mode: bool = False,
    ):
        self.top_k = top_k
        self.final_k = final_k
        self.use_reranker = use_reranker
        self.fast_mode = fast_mode
        self.lexical_max_hits = 300 if fast_mode else 1000
        self.fulltext_max_hits = 100 if fast_mode else 500
        self.rerank_candidate_limit = 150 if fast_mode else 300
        self.embedding_model = embedding_model
        self.reranker = reranker
        self._index_path = index_path
        self._records_path = records_path
        self.fallback_threshold = fallback_threshold
        self.index = None
        self.records_df = None
        self.docs = None
        self._normalized_docs = None
        self._paper_fulltexts = None
        self._bm25 = None
        self._bm25_tokenized = None
        self._token_inverted_index = None
        self._paper_token_index = None

    def _load_index(self) -> None:
        if self.index is not None:
            return
        from concurrent.futures import ThreadPoolExecutor
        import pyarrow.parquet as pq

        preferred_columns = [
            "record_id", "pmcid", "pmid", "text",
            "paper_id", "paper_title", "doi", "section"
        ]
        parquet_schema = pq.read_schema(self._records_path)
        available_columns = [col for col in preferred_columns if col in parquet_schema.names]

        print("Loading FAISS index and records in parallel...")
        with ThreadPoolExecutor(max_workers=2) as executor:
            faiss_future = executor.submit(faiss.read_index, self._index_path)
            records_future = executor.submit(
                pq.read_table, self._records_path, columns=available_columns
            )
            self.index = faiss_future.result()
            table = records_future.result()

        print(f"  FAISS index loaded: {self.index.ntotal} vectors")
        self.records_df = table.to_pandas()
        for col in preferred_columns:
            if col not in self.records_df.columns:
                self.records_df[col] = ""
        self.docs = self.records_df[preferred_columns].to_dict("records")
        del self.records_df
        self.records_df = None

        if self._load_cache():
            print(f"  Records loaded: {len(self.docs)} docs (from cache)")
            return

        self._normalized_docs = self._normalize_docs_parallel(self.docs)
        self._paper_fulltexts = self._build_paper_fulltexts()
        self._build_bm25()
        self._build_inverted_indices()
        print(f"  Records loaded: {len(self.docs)} docs")
        self._save_cache()

    @staticmethod
    def _normalize_docs_parallel(docs: List[Dict[str, Any]]) -> List[str]:
        import os
        from concurrent.futures import ProcessPoolExecutor
        texts = [str(doc.get("text", "")) for doc in docs]
        workers = min(os.cpu_count() or 4, 8)
        chunk_size = max(1, len(texts) // workers)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(normalize_text, texts, chunksize=chunk_size))
        return results

    def ensure_loaded(self) -> None:
        self._load_index()

    def _paper_key(self, doc: Dict[str, Any]) -> str:
        return (
            str(doc.get("paper_id") or "").strip()
            or str(doc.get("pmcid") or "").strip()
            or str(doc.get("pmid") or "").strip()
            or str(doc.get("doi") or "").strip()
            or str(doc.get("paper_title") or "").strip()
            or str(doc.get("record_id") or "").strip()
        )

    def _build_paper_fulltexts(self) -> Dict[str, Dict[str, Any]]:
        papers: Dict[str, Dict[str, Any]] = {}
        for idx, doc in enumerate(self.docs):
            paper_id = self._paper_key(doc)
            if paper_id not in papers:
                papers[paper_id] = {
                    "paper_id": paper_id,
                    "pmcid": doc.get("pmcid", ""),
                    "pmid": doc.get("pmid", ""),
                    "doi": doc.get("doi", ""),
                    "paper_title": doc.get("paper_title", ""),
                    "record_indices": [],
                    "texts": [],
                    "sections": [],
                    "normalized_text": "",
                }
            paper = papers[paper_id]
            paper["record_indices"].append(idx)
            paper["texts"].append(str(doc.get("text", "")))
            section = str(doc.get("section", ""))
            if section and section not in paper["sections"]:
                paper["sections"].append(section)
        for paper in papers.values():
            full_text = "\n".join(text for text in paper["texts"] if text)
            paper["full_text"] = full_text
            paper["normalized_text"] = normalize_text_cached(full_text)
        return papers

    def _build_bm25(self) -> None:
        if self._bm25 is not None:
            return
        print("Building BM25 index...")
        tokenized = []
        for norm_text in self._normalized_docs:
            tokens = re.findall(r"[a-z0-9]+", norm_text)
            tokenized.append(tokens)
        self._bm25_tokenized = tokenized

        token_to_docs: Dict[str, List[int]] = defaultdict(list)
        for idx, tokens in enumerate(tokenized):
            seen = set(tokens)
            for token in seen:
                token_to_docs[token].append(idx)
        self._token_inverted_index = dict(token_to_docs)

        self._bm25 = _SimpleBM25(tokenized, inverted_index=self._token_inverted_index)
        print(f"  BM25 index built: {len(tokenized)} docs, {len(self._token_inverted_index)} tokens")

    def _build_inverted_indices(self) -> None:
        if self._paper_token_index is not None:
            return
        print("Building paper-level inverted index...")
        paper_token_to_papers: Dict[str, List[str]] = defaultdict(list)
        for paper_id, paper in self._paper_fulltexts.items():
            full_norm = paper.get("normalized_text", "")
            tokens = set(re.findall(r"[a-z0-9]+", full_norm))
            for token in tokens:
                paper_token_to_papers[token].append(paper_id)
        self._paper_token_index = dict(paper_token_to_papers)
        print(f"  Paper inverted index built: {len(self._paper_token_index)} tokens")

    def _get_cache_dir(self) -> str:
        records_dir = os.path.dirname(os.path.abspath(self._records_path))
        return os.path.join(records_dir, ".rag_cache")

    def _get_cache_key(self) -> str:
        import hashlib
        mtime = os.path.getmtime(self._records_path)
        key = f"{self._records_path}:{mtime}"
        return hashlib.md5(key.encode()).hexdigest()[:16]

    def _save_cache(self) -> None:
        import pickle
        cache_dir = self._get_cache_dir()
        os.makedirs(cache_dir, exist_ok=True)
        cache_key = self._get_cache_key()

        bm25_path = os.path.join(cache_dir, f"bm25_{cache_key}.pkl")
        with open(bm25_path, "wb") as f:
            pickle.dump(self._bm25, f, protocol=pickle.HIGHEST_PROTOCOL)

        token_idx_path = os.path.join(cache_dir, f"token_index_{cache_key}.pkl")
        with open(token_idx_path, "wb") as f:
            pickle.dump(self._token_inverted_index, f, protocol=pickle.HIGHEST_PROTOCOL)

        paper_idx_path = os.path.join(cache_dir, f"paper_index_{cache_key}.pkl")
        with open(paper_idx_path, "wb") as f:
            pickle.dump(self._paper_token_index, f, protocol=pickle.HIGHEST_PROTOCOL)

        ft_path = os.path.join(cache_dir, f"paper_fulltexts_{cache_key}.pkl")
        ft_cache = {}
        for pid, paper in self._paper_fulltexts.items():
            ft_cache[pid] = {
                "paper_id": paper["paper_id"],
                "pmcid": paper["pmcid"],
                "pmid": paper["pmid"],
                "doi": paper["doi"],
                "paper_title": paper["paper_title"],
                "record_indices": paper["record_indices"],
                "sections": paper["sections"],
                "normalized_text": paper["normalized_text"],
            }
        with open(ft_path, "wb") as f:
            pickle.dump(ft_cache, f, protocol=pickle.HIGHEST_PROTOCOL)

        norm_path = os.path.join(cache_dir, f"normalized_docs_{cache_key}.pkl")
        with open(norm_path, "wb") as f:
            pickle.dump(self._normalized_docs, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"  Indices cached to {cache_dir} (key={cache_key})")

    def _load_cache(self) -> bool:
        import pickle
        cache_dir = self._get_cache_dir()
        cache_key = self._get_cache_key()

        bm25_path = os.path.join(cache_dir, f"bm25_{cache_key}.pkl")
        token_idx_path = os.path.join(cache_dir, f"token_index_{cache_key}.pkl")
        paper_idx_path = os.path.join(cache_dir, f"paper_index_{cache_key}.pkl")
        ft_path = os.path.join(cache_dir, f"paper_fulltexts_{cache_key}.pkl")
        norm_path = os.path.join(cache_dir, f"normalized_docs_{cache_key}.pkl")

        if not all(os.path.exists(p) for p in [bm25_path, token_idx_path, paper_idx_path, ft_path, norm_path]):
            return False

        print("Loading cached indices...")
        with open(bm25_path, "rb") as f:
            self._bm25 = pickle.load(f)
        with open(token_idx_path, "rb") as f:
            self._token_inverted_index = pickle.load(f)
        with open(paper_idx_path, "rb") as f:
            self._paper_token_index = pickle.load(f)
        with open(ft_path, "rb") as f:
            ft_cache = pickle.load(f)
        with open(norm_path, "rb") as f:
            self._normalized_docs = pickle.load(f)

        self._bm25_tokenized = self._bm25.tokenized_docs

        self._paper_fulltexts = {}
        for pid, cached in ft_cache.items():
            full_text = "\n".join(
                str(self.docs[idx].get("text", ""))
                for idx in cached["record_indices"]
            )
            self._paper_fulltexts[pid] = {
                "paper_id": cached["paper_id"],
                "pmcid": cached["pmcid"],
                "pmid": cached["pmid"],
                "doi": cached["doi"],
                "paper_title": cached["paper_title"],
                "record_indices": cached["record_indices"],
                "texts": [str(self.docs[idx].get("text", "")) for idx in cached["record_indices"]],
                "sections": cached["sections"],
                "normalized_text": cached["normalized_text"],
                "full_text": full_text,
            }

        print(f"  Cached indices loaded: {len(self._bm25_tokenized)} docs, {len(self._paper_fulltexts)} papers")
        return True

    def _bm25_retrieve(
        self,
        cell_synonyms: List[str],
        gene_aliases: List[str],
        tissue: Optional[str] = None,
        species: Optional[str] = None,
        max_hits: int = 2000,
    ) -> List[Dict[str, Any]]:
        if not self._bm25 or not self._bm25_tokenized:
            return []

        query_terms = [normalize_text_cached(term) for term in cell_synonyms + gene_aliases if term]
        if tissue:
            query_terms.append(normalize_text_cached(tissue))
        if species:
            query_terms.append(normalize_text_cached(species))
        query_tokens = re.findall(r"[a-z0-9]+", " ".join(query_terms))
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:max_hits]

        hits = []
        for rank, idx in enumerate(top_indices, 1):
            score = float(scores[idx])
            if score <= 0.0:
                continue
            doc = self.docs[idx]
            hits.append({
                "doc": doc,
                "best_faiss_rank": 999999,
                "query": "bm25",
                "queries": ["bm25"],
                "query_hit_count": 1,
                "distance": 0.0,
                "lexical_score": score,
                "retrieval_sources": ["bm25"],
            })
        return hits

    def search(
        self,
        cell_type: str,
        genes: List[str],
        tissue: Optional[str] = None,
        species: Optional[str] = None,
        target_pmcid: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.ensure_loaded()

        parsed = parse_input(cell_type, genes, tissue, species)
        cell_type = parsed["cell_type"]
        genes = parsed["genes"]
        tissue = parsed["tissue"]
        species = parsed["species"]

        gene_aliases_map = expand_gene_aliases(genes)
        all_gene_aliases = [alias for aliases in gene_aliases_map.values() for alias in aliases]
        cell_synonyms = get_cell_synonyms(cell_type)

        queries = build_query_variants(cell_type, genes, tissue, species)
        semantic_hits = self._faiss_retrieve(queries)
        strict_hits = [h for h in semantic_hits if hard_filter_strict(h, cell_type, all_gene_aliases)]
        relaxed_hits = [h for h in semantic_hits if hard_filter_relaxed(h, cell_synonyms, all_gene_aliases)]
        bm25_hits = self._bm25_retrieve(
            cell_synonyms,
            all_gene_aliases,
            tissue=tissue,
            species=species,
            max_hits=self.lexical_max_hits,
        )
        lexical_hits = self._lexical_retrieve(
            cell_synonyms,
            all_gene_aliases,
            tissue=tissue,
            species=species,
            max_hits=self.lexical_max_hits,
        )
        lexical_paper_ids = set()
        for hit in lexical_hits:
            doc = hit.get("doc", {})
            lexical_paper_ids.add(
                doc.get("paper_id") or doc.get("pmcid") or doc.get("pmid") or doc.get("doi") or doc.get("paper_title") or ""
            )
        fulltext_hits = self._fulltext_retrieve(
            cell_synonyms,
            all_gene_aliases,
            tissue=tissue,
            species=species,
            max_hits=self.fulltext_max_hits,
            exclude_paper_ids=lexical_paper_ids,
        )
        hits = reciprocal_rank_fusion(strict_hits, relaxed_hits, bm25_hits, lexical_hits, fulltext_hits)
        scored_hits = self._extract_evidence_spans_parallel(hits, cell_type, all_gene_aliases)

        if len(scored_hits) < self.fallback_threshold:
            print(f"  Hybrid retrieval returned {len(scored_hits)} hits (< {self.fallback_threshold}), triggering fallback...")
            fallback_queries = build_fallback_queries(cell_type, genes, tissue, species)
            fallback_hits = self._faiss_retrieve(fallback_queries)
            fallback_hits = [h for h in fallback_hits if hard_filter_relaxed(h, cell_synonyms, all_gene_aliases)]
            fallback_scored = self._extract_evidence_spans_parallel(fallback_hits, cell_type, all_gene_aliases)
            scored_hits = merge_hits(scored_hits, fallback_scored)
            scored_hits.sort(
                key=lambda x: (
                    x.get("rrf_score", 0),
                    x.get("lexical_score", 0),
                    x.get("query_hit_count", 0),
                    x.get("span_proximity", 0),
                    x.get("distance", 0),
                ),
                reverse=True,
            )

        if self.use_reranker and self.reranker and scored_hits:
            scored_hits = self._limit_candidates_for_rerank(scored_hits, target_pmcid=target_pmcid)
            gene_text = " and ".join(genes)
            rerank_query = f"Does this evidence explicitly support a positive association or expression relationship between {cell_type} and {gene_text}, excluding negated or unrelated mentions?"
            documents = [
                f"Title: {h['doc'].get('paper_title', '')}\nSection: {h['doc'].get('section', '')}\nEvidence: {h['evidence_span']}"
                for h in scored_hits
            ]
            ranked = self.reranker.rerank(rerank_query, documents)
            for idx, score in ranked:
                scored_hits[idx]["rerank_score"] = score
            scored_hits.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)

        paper_results = self._aggregate_and_validate(scored_hits, cell_type, genes)
        response = {
            "query": {
                "cell_type": cell_type,
                "genes": genes,
                "tissue": tissue,
                "species": species,
            },
            "results": paper_results[:self.final_k],
        }
        if target_pmcid:
            response["target_diagnostics"] = self._diagnose_target_pmcid(
                target_pmcid,
                cell_synonyms,
                all_gene_aliases,
                paper_results,
                scored_hits,
            )
        return response

    def _limit_candidates_for_rerank(
        self,
        scored_hits: List[Dict[str, Any]],
        target_pmcid: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if len(scored_hits) <= self.rerank_candidate_limit:
            return scored_hits

        scored_hits = sorted(
            scored_hits,
            key=lambda x: (
                x.get("rrf_score", 0),
                x.get("lexical_score", 0),
                x.get("query_hit_count", 0),
                x.get("span_proximity", 0),
                x.get("distance", 0),
            ),
            reverse=True,
        )
        selected = scored_hits[:self.rerank_candidate_limit]
        if target_pmcid:
            target = str(target_pmcid).strip()
            selected_ids = {h["doc"].get("record_id") for h in selected}
            for hit in scored_hits[self.rerank_candidate_limit:]:
                if str(hit.get("doc", {}).get("pmcid", "")).strip() != target:
                    continue
                record_id = hit["doc"].get("record_id")
                if record_id not in selected_ids:
                    selected.append(hit)
                    selected_ids.add(record_id)
        return selected

    def _diagnose_target_pmcid(
        self,
        target_pmcid: str,
        cell_synonyms: List[str],
        gene_aliases: List[str],
        paper_results: List[Dict[str, Any]],
        scored_hits: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        target = str(target_pmcid).strip()
        target_docs = [doc for doc in self.docs if str(doc.get("pmcid", "")).strip() == target]
        target_paper = next((paper for paper in (self._paper_fulltexts or {}).values() if str(paper.get("pmcid", "")).strip() == target), None)
        ranked = next((r for r in paper_results if str(r.get("pmcid", "")).strip() == target), None)
        candidate_hits = [h for h in scored_hits if str(h.get("doc", {}).get("pmcid", "")).strip() == target]

        cell_terms = [normalize_text_cached(term) for term in cell_synonyms if term]
        gene_terms = [normalize_text_cached(term) for term in gene_aliases if term]
        fulltext_norm = target_paper.get("normalized_text", "") if target_paper else ""
        fulltext_matched_cells = [term for term in cell_terms if term in fulltext_norm]
        fulltext_matched_genes = [term for term in gene_terms if get_gene_pattern(term).search(fulltext_norm)]
        doc_checks = []
        for doc in target_docs[:50]:
            text_norm = normalize_text_cached(str(doc.get("text", "")))
            matched_cells = [term for term in cell_terms if term in text_norm]
            matched_genes = [term for term in gene_terms if get_gene_pattern(term).search(text_norm)]
            if matched_cells or matched_genes:
                doc_checks.append({
                    "record_id": doc.get("record_id", ""),
                    "section": doc.get("section", ""),
                    "matched_cells": matched_cells,
                    "matched_genes": matched_genes,
                    "text_preview": str(doc.get("text", ""))[:400],
                })

        return {
            "target_pmcid": target,
            "exists_in_records": bool(target_docs),
            "record_count": len(target_docs),
            "fulltext_has_cell": bool(fulltext_matched_cells),
            "fulltext_has_gene": bool(fulltext_matched_genes),
            "fulltext_matched_cells": fulltext_matched_cells,
            "fulltext_matched_genes": fulltext_matched_genes,
            "appears_in_ranked_results": ranked is not None,
            "rank": ranked.get("rank") if ranked else None,
            "result": ranked,
            "candidate_chunk_count": len(candidate_hits),
            "matching_record_previews": doc_checks[:10],
            "reason_if_missing": None if ranked else "target PMCID exists, but even fulltext-level matching did not find both requested cell type/synonym and gene alias" if target_docs and not (fulltext_matched_cells and fulltext_matched_genes) else "target PMCID is not present in records.parquet" if not target_docs else "target PMCID has fulltext-level cell and gene matches but did not pass downstream evidence/ranking checks",
        }

    def _faiss_retrieve(self, queries: List[str]) -> List[Dict[str, Any]]:
        query_vecs = self.embedding_model.encode(queries)
        if hasattr(query_vecs, "numpy"):
            query_vecs = query_vecs.numpy()
        query_vecs = np.asarray(query_vecs, dtype="float32")
        faiss.normalize_L2(query_vecs)

        distances, indices = self.index.search(query_vecs, self.top_k)

        all_hits = {}
        for q_idx, query in enumerate(queries):
            for rank, idx in enumerate(indices[q_idx]):
                if idx < 0:
                    continue
                distance = float(distances[q_idx][rank])
                if idx not in all_hits:
                    all_hits[idx] = {
                        "doc": self.docs[idx],
                        "best_faiss_rank": rank + 1,
                        "query": query,
                        "queries": [query],
                        "query_hit_count": 1,
                        "distance": distance,
                        "lexical_score": 0,
                        "retrieval_sources": ["semantic"],
                    }
                else:
                    hit = all_hits[idx]
                    hit["query_hit_count"] += 1
                    hit["queries"].append(query)
                    if distance > hit["distance"]:
                        hit["distance"] = distance
                        hit["best_faiss_rank"] = rank + 1
                        hit["query"] = query
        return list(all_hits.values())

    def _lexical_retrieve(
        self,
        cell_synonyms: List[str],
        gene_aliases: List[str],
        tissue: Optional[str] = None,
        species: Optional[str] = None,
        max_hits: int = 2000,
    ) -> List[Dict[str, Any]]:
        if not self.docs or not self._normalized_docs:
            return []

        cell_terms = [normalize_text_cached(term) for term in cell_synonyms if term]
        gene_terms = [normalize_text_cached(term) for term in gene_aliases if term]
        context_terms = [normalize_text_cached(term) for term in [tissue, species] if term]

        if self._token_inverted_index is None:
            return self._lexical_retrieve_fallback(cell_terms, gene_terms, context_terms, max_hits)

        candidate_indices = self._resolve_gene_candidates_chunk(gene_terms)
        if candidate_indices is None:
            candidate_indices = range(len(self._normalized_docs))

        hits = []
        for idx in candidate_indices:
            text_norm = self._normalized_docs[idx]
            matched_cells = [term for term in cell_terms if term and term in text_norm]
            if not matched_cells:
                continue

            matched_genes = []
            for gene in gene_terms:
                if gene and get_gene_pattern(gene).search(text_norm):
                    matched_genes.append(gene)
            if not matched_genes:
                continue

            context_bonus = sum(1 for term in context_terms if term in text_norm) * 0.5
            lexical_score = len(set(matched_genes)) * 2.0 + len(set(matched_cells)) + context_bonus
            hits.append({
                "doc": self.docs[idx],
                "best_faiss_rank": 999999,
                "query": "lexical co-occurrence",
                "queries": ["lexical co-occurrence"],
                "query_hit_count": 1,
                "distance": 0.0,
                "lexical_score": lexical_score,
                "retrieval_sources": ["lexical"],
            })
            if len(hits) >= max_hits:
                break

        hits.sort(key=lambda x: x["lexical_score"], reverse=True)
        return hits[:max_hits]

    def _resolve_gene_candidates_chunk(self, gene_terms: List[str]) -> Optional[set]:
        if not gene_terms or self._token_inverted_index is None:
            return None
        all_candidates = None
        for gene in gene_terms:
            gene_tokens = re.findall(r"[a-z0-9]+", gene)
            if not gene_tokens:
                continue
            gene_candidates = None
            for token in gene_tokens:
                doc_list = self._token_inverted_index.get(token)
                if doc_list is None:
                    gene_candidates = set()
                    break
                token_set = set(doc_list)
                if gene_candidates is None:
                    gene_candidates = token_set
                else:
                    gene_candidates &= token_set
                if not gene_candidates:
                    break
            if gene_candidates is None:
                continue
            if all_candidates is None:
                all_candidates = set(gene_candidates)
            else:
                all_candidates |= gene_candidates
        return all_candidates

    def _lexical_retrieve_fallback(
        self,
        cell_terms: List[str],
        gene_terms: List[str],
        context_terms: List[str],
        max_hits: int,
    ) -> List[Dict[str, Any]]:
        hits = []
        for idx, text_norm in enumerate(self._normalized_docs):
            matched_cells = [term for term in cell_terms if term and term in text_norm]
            if not matched_cells:
                continue
            matched_genes = []
            for gene in gene_terms:
                if gene and get_gene_pattern(gene).search(text_norm):
                    matched_genes.append(gene)
            if not matched_genes:
                continue
            context_bonus = sum(1 for term in context_terms if term in text_norm) * 0.5
            lexical_score = len(set(matched_genes)) * 2.0 + len(set(matched_cells)) + context_bonus
            hits.append({
                "doc": self.docs[idx],
                "best_faiss_rank": 999999,
                "query": "lexical co-occurrence",
                "queries": ["lexical co-occurrence"],
                "query_hit_count": 1,
                "distance": 0.0,
                "lexical_score": lexical_score,
                "retrieval_sources": ["lexical"],
            })
            if len(hits) >= max_hits:
                break
        hits.sort(key=lambda x: x["lexical_score"], reverse=True)
        return hits[:max_hits]

    def _fulltext_retrieve(
        self,
        cell_synonyms: List[str],
        gene_aliases: List[str],
        tissue: Optional[str] = None,
        species: Optional[str] = None,
        max_hits: int = 2000,
        exclude_paper_ids: Optional[set] = None,
    ) -> List[Dict[str, Any]]:
        if not self._paper_fulltexts:
            return []

        cell_terms = [normalize_text_cached(term) for term in cell_synonyms if term]
        gene_terms = [normalize_text_cached(term) for term in gene_aliases if term]
        context_terms = [normalize_text_cached(term) for term in [tissue, species] if term]
        excluded = exclude_paper_ids or set()

        if self._paper_token_index is not None:
            candidate_paper_ids = self._resolve_gene_candidates_paper(gene_terms)
            if candidate_paper_ids is not None:
                candidate_papers = [
                    paper for pid, paper in self._paper_fulltexts.items()
                    if pid in candidate_paper_ids and pid not in excluded
                ]
            else:
                candidate_papers = [
                    paper for pid, paper in self._paper_fulltexts.items()
                    if pid not in excluded
                ]
        else:
            candidate_papers = [
                paper for pid, paper in self._paper_fulltexts.items()
                if pid not in excluded
            ]

        hits = []
        for paper in candidate_papers:
            paper_id = paper.get("paper_id", "")
            full_text_norm = paper.get("normalized_text", "")
            matched_cells = [term for term in cell_terms if term and term in full_text_norm]
            if not matched_cells:
                continue

            matched_genes = []
            for gene in gene_terms:
                if gene and get_gene_pattern(gene).search(full_text_norm):
                    matched_genes.append(gene)
            if not matched_genes:
                continue

            best_idx = self._select_best_fulltext_record(paper, matched_cells, matched_genes)
            doc = dict(self.docs[best_idx])
            doc["text"] = paper.get("full_text", "")
            doc["record_id"] = f"{paper_id}_fulltext"
            doc["section"] = "fulltext"
            doc["paper_id"] = paper_id
            doc["pmcid"] = paper.get("pmcid", "")
            doc["pmid"] = paper.get("pmid", "")
            doc["doi"] = paper.get("doi", "")
            doc["paper_title"] = paper.get("paper_title", "")

            context_bonus = sum(1 for term in context_terms if term in full_text_norm) * 0.5
            lexical_score = len(set(matched_genes)) * 2.5 + len(set(matched_cells)) * 1.2 + context_bonus
            hits.append({
                "doc": doc,
                "best_faiss_rank": 999999,
                "query": "fulltext co-occurrence",
                "queries": ["fulltext co-occurrence"],
                "query_hit_count": len(paper.get("record_indices", [])),
                "distance": 0.0,
                "lexical_score": lexical_score,
                "retrieval_sources": ["fulltext"],
            })
            if len(hits) >= max_hits:
                break

        hits.sort(key=lambda x: x["lexical_score"], reverse=True)
        return hits[:max_hits]

    def _resolve_gene_candidates_paper(self, gene_terms: List[str]) -> Optional[set]:
        if not gene_terms or self._paper_token_index is None:
            return None
        all_candidates = None
        for gene in gene_terms:
            gene_tokens = re.findall(r"[a-z0-9]+", gene)
            if not gene_tokens:
                continue
            gene_candidates = None
            for token in gene_tokens:
                paper_list = self._paper_token_index.get(token)
                if paper_list is None:
                    gene_candidates = set()
                    break
                token_set = set(paper_list)
                if gene_candidates is None:
                    gene_candidates = token_set
                else:
                    gene_candidates &= token_set
                if not gene_candidates:
                    break
            if gene_candidates is None:
                continue
            if all_candidates is None:
                all_candidates = set(gene_candidates)
            else:
                all_candidates |= gene_candidates
        return all_candidates

    def _select_best_fulltext_record(
        self,
        paper: Dict[str, Any],
        matched_cells: List[str],
        matched_genes: List[str],
    ) -> int:
        best_idx = paper["record_indices"][0]
        best_score = -1
        for idx in paper.get("record_indices", []):
            text_norm = self._normalized_docs[idx]
            cell_count = sum(1 for term in matched_cells if term in text_norm)
            gene_count = sum(1 for term in matched_genes if get_gene_pattern(term).search(text_norm))
            score = cell_count * 2 + gene_count
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx

    def _extract_evidence_spans_parallel(
        self,
        hits: List[Dict[str, Any]],
        cell_type: str,
        gene_aliases: list[str],
    ) -> List[Dict[str, Any]]:
        texts = [h["doc"]["text"] for h in hits]
        args_list = [(text, cell_type, gene_aliases) for text in texts]

        if len(hits) < 5:
            results = [_extract_evidence_span_worker(args) for args in args_list]
        else:
            from concurrent.futures import ThreadPoolExecutor
            import os
            workers = min(os.cpu_count() or 4, 8)
            with ThreadPoolExecutor(max_workers=workers) as executor:
                results = list(executor.map(_extract_evidence_span_worker, args_list))

        scored_hits = []
        for h, (span, span_prox, span_genes) in zip(hits, results):
            if span_prox == 0:
                continue
            h["evidence_span"] = span
            h["span_proximity"] = span_prox
            h["span_genes"] = span_genes
            h["evidence_polarity"] = evidence_polarity(span)[0]
            h["section_bonus"] = section_quality_weight(h["doc"].get("section", ""))
            scored_hits.append(h)
        return scored_hits

    def _aggregate_and_validate(
        self,
        scored_hits: List[Dict[str, Any]],
        cell_type: str,
        genes: List[str],
    ) -> List[Dict[str, Any]]:
        papers = defaultdict(list)
        for hit in scored_hits:
            paper_id = (
                hit["doc"].get("paper_id")
                or hit["doc"].get("pmcid")
                or hit["doc"].get("pmid")
                or hit["doc"].get("doi")
                or hit["doc"].get("paper_title")
            )
            papers[paper_id].append(hit)

        paper_results = []
        for paper_id, hits in papers.items():
            hits = sorted(
                hits,
                key=lambda x: (
                    x.get("rerank_score", 0),
                    x.get("lexical_score", 0),
                    x.get("query_hit_count", 0),
                    x.get("span_proximity", 0),
                    x.get("distance", 0),
                ),
                reverse=True,
            )
            best_hit = hits[0]
            evidence_span = best_hit["evidence_span"]
            span_prox = best_hit["span_proximity"]
            evidence_polarity_label = best_hit.get("evidence_polarity", "neutral")

            all_matched_aliases = set()
            for h in hits:
                all_matched_aliases.update(h.get("span_genes", []))

            input_gene_alias_to_original = {}
            for original_gene in genes:
                for alias in GENE_ALIASES.get(original_gene, [original_gene]):
                    input_gene_alias_to_original[normalize_text_cached(alias)] = original_gene

            matched_genes = []
            for alias in all_matched_aliases:
                original = input_gene_alias_to_original.get(normalize_text_cached(alias), alias)
                if original not in matched_genes:
                    matched_genes.append(original)
            matched_genes = [g for g in genes if g in matched_genes]
            gene_hits = len(matched_genes)
            gene_coverage = gene_hits / len(genes) if genes else 0.0

            section_bonus = best_hit.get("section_bonus", 0.0)
            status, reason, evidence_level = determine_status(gene_hits, span_prox, len(genes), evidence_polarity_label)
            rerank_score = best_hit.get("rerank_score")
            confidence = compute_confidence(
                status,
                gene_coverage,
                evidence_level,
                rerank_score,
                evidence_polarity_label,
                section_bonus,
            )

            support_bonus = min(np.log1p(len(hits)) * 0.03, 0.12)
            query_hit_bonus = min(best_hit.get("query_hit_count", 1) * 0.01, 0.05)
            lexical_bonus = min(best_hit.get("lexical_score", 0) * 0.015, 0.08)
            multi_gene_bonus = 0.0
            if len(genes) > 1:
                multi_gene_bonus = min(gene_hits * 0.06, 0.18)
            polarity_bonus = 0.06 if evidence_polarity_label == "positive" else 0.0
            polarity_penalty = -0.18 if evidence_polarity_label == "negative" else 0.0
            composite_score = (
                confidence * 0.35
                + gene_coverage * 0.35
                + multi_gene_bonus
                + (evidence_level / 3.0) * 0.06
                + support_bonus
                + query_hit_bonus
                + lexical_bonus
                + section_bonus
                + polarity_bonus
                + polarity_penalty
            )
            if rerank_score is not None:
                composite_score += rerank_score * 0.18
            composite_score = max(composite_score, 0.0)

            paper_results.append({
                "paper_id": paper_id,
                "paper_title": best_hit["doc"].get("paper_title", ""),
                "pmcid": best_hit["doc"].get("pmcid", ""),
                "pmid": best_hit["doc"].get("pmid", ""),
                "doi": best_hit["doc"].get("doi", ""),
                "matched_cell_type": cell_type,
                "matched_genes": matched_genes,
                "evidence_sentence": evidence_span,
                "confidence": confidence,
                "status": status,
                "reason": reason,
                "matched_chunks": len(hits),
                "gene_coverage": round(gene_coverage, 2),
                "multi_gene_bonus": round(multi_gene_bonus, 4),
                "evidence_level": evidence_level,
                "evidence_polarity": evidence_polarity_label,
                "section_bonus": round(section_bonus, 4),
                "query_hit_count": best_hit.get("query_hit_count", 1),
                "lexical_score": round(best_hit.get("lexical_score", 0), 4),
                "retrieval_sources": best_hit.get("retrieval_sources", []),
                "rerank_score": round(rerank_score, 4) if rerank_score is not None else None,
                "composite_score": round(composite_score, 4),
            })

        paper_results.sort(key=lambda x: x["composite_score"], reverse=True)
        for i, r in enumerate(paper_results, 1):
            r["rank"] = i
        return paper_results


_WORKFLOW_CACHE: Dict[Tuple[str, str], FAISSNagWorkflow] = {}


def get_cached_workflow(
    index_path: str,
    records_path: str,
    embedding_model: Any,
    reranker: Optional[Any],
    top_k: int = 500,
    final_k: int = 20,
    use_reranker: bool = True,
    fallback_threshold: int = FALLBACK_THRESHOLD,
    fast_mode: bool = False,
) -> FAISSNagWorkflow:
    key = (index_path, records_path, top_k, final_k, use_reranker, fallback_threshold, fast_mode)
    if key not in _WORKFLOW_CACHE:
        _WORKFLOW_CACHE[key] = FAISSNagWorkflow(
            index_path=index_path,
            records_path=records_path,
            embedding_model=embedding_model,
            reranker=reranker,
            top_k=top_k,
            final_k=final_k,
            use_reranker=use_reranker,
            fallback_threshold=fallback_threshold,
            fast_mode=fast_mode,
        )
    return _WORKFLOW_CACHE[key]


TEST_QUERIES = [
    ("airway fibroblasts", ["TWIST1", "NFIX", "ZEB1"], None, None),
    ("stromal cells", ["COL1A1", "COL1A2"], None, None),
    ("Schwann cells", ["NRXN1", "S100B", "PLP1"], None, None),
    ("immune cells", ["CD74", "CD3", "NKG7"], None, None),
    ("lipofibroblasts", ["TCF21"], None, None),
    ("lipofibroblasts", ["JUN", "FOS", "STAT3"], None, None),
    ("lipofibroblast precursors", ["MACF1", "TCF21"], None, None),
    ("Lipofibroblast", ["EGR1", "ATF3", "IRF1"], None, None),
    ("human and mouse airway epithelium", ["miR-141"], None, None),
    ("basal cells", ["NGFR"], None, None),
    ("goblet cells", ["MUC5AC", "MUC5B", "MUC1", "SCGB1A1", "TFF3", "CEACAM6", "SPDEF"], None, None),
    ("goblet cells", ["CLCA1"], None, None),
    ("lung fibroblasts", ["P2rx4"], None, None),
    ("macrophages", ["TNFα", "TGFβ", "PDGF"], None, None),
    ("macrophages", ["TNF", "TGF", "PDGF"], None, None),
    ("macrophages", ["Cx43", "GJA1"], None, None),
    ("basal cell subset", ["MALAT1", "HBB", "DDX17", "SYEN2", "F3"], None, None),
]


def run_test_queries(
    workflow: FAISSNagWorkflow,
    queries: List[Tuple[str, List[str], Optional[str], Optional[str]]],
    log_path: str = "/share/users/zqguan_claf/RAG/test_queries_log.jsonl",
) -> None:
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    logger = logging.getLogger("test_queries")

    for i, (cell_type, genes, tissue, species) in enumerate(queries, 1):
        logger.info(f"=== Query {i}/17 ===")
        logger.info(f"cell_type={cell_type}, genes={genes}")

        try:
            results = workflow.search(
                cell_type=cell_type,
                genes=genes,
                tissue=tissue,
                species=species,
            )
            result_summary = {
                "query_id": i,
                "cell_type": cell_type,
                "genes": genes,
                "total_results": len(results.get("results", [])),
                "top_results": [
                    {
                        "rank": r.get("rank"),
                        "pmcid": r.get("pmcid", ""),
                        "paper_title": r.get("paper_title", "")[:100],
                        "status": r.get("status"),
                        "confidence": r.get("confidence"),
                        "gene_coverage": r.get("gene_coverage"),
                        "evidence_level": r.get("evidence_level"),
                        "rerank_score": r.get("rerank_score"),
                        "composite_score": r.get("composite_score"),
                        "matched_genes": r.get("matched_genes", []),
                    }
                    for r in results.get("results", [])[:5]
                ],
            }
            logger.info(f"Results: {json.dumps(result_summary, ensure_ascii=False)}")
        except Exception as e:
            logger.error(f"Query {i} failed: {e}")

    logger.info(f"All queries completed. Log saved to {log_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FAISS Cell Type + Gene RAG Search Workflow")
    parser.add_argument("--index_path", type=str, default="/share/users/zqguan_claf/RAG/dataset/faiss.index")
    parser.add_argument("--records_path", type=str, default="/share/users/zqguan_claf/RAG/dataset/records.parquet")
    parser.add_argument("--cell_type", type=str, default=None)
    parser.add_argument("--genes", type=str, default=None, help="Comma-separated genes")
    parser.add_argument("--tissue", type=str, default=None)
    parser.add_argument("--species", type=str, default=None)
    parser.add_argument("--top_k", type=int, default=500)
    parser.add_argument("--final_k", type=int, default=20)
    parser.add_argument("--embedding_model", type=str, default=MODEL_NAME, help="Embedding model name")
    parser.add_argument("--base_url", type=str, default=BASE_URL, help="API base URL")
    parser.add_argument("--reranker_model", type=str, default=RERANKER_MODEL, help="Reranker model name")
    parser.add_argument("--no_reranker", action="store_true", help="Disable reranker")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    parser.add_argument("--run_tests", action="store_true", help="Run all 17 test queries")
    parser.add_argument("--log_path", type=str, default="/share/users/zqguan_claf/RAG/test_queries_log.jsonl", help="Test log path")
    parser.add_argument("--fallback_threshold", type=int, default=FALLBACK_THRESHOLD, help="Fallback trigger threshold")
    parser.add_argument("--target_pmcid", type=str, default=None, help="Optional target PMCID for diagnostics")
    parser.add_argument("--fast_mode", action="store_true", help="Use smaller candidate pools and rerank fewer hits for faster search")
    args = parser.parse_args()

    print(f"Using API embedding: {args.embedding_model}")
    embedding_model = APIEmbeddingModel(base_url=args.base_url, model_name=args.embedding_model)

    reranker = None
    if not args.no_reranker:
        print(f"Using API reranker: {args.reranker_model}")
        reranker = APIReranker(base_url=args.base_url, model_name=args.reranker_model)

    workflow = get_cached_workflow(
        index_path=args.index_path,
        records_path=args.records_path,
        embedding_model=embedding_model,
        reranker=reranker,
        top_k=args.top_k,
        final_k=args.final_k,
        use_reranker=not args.no_reranker,
        fallback_threshold=args.fallback_threshold,
        fast_mode=args.fast_mode,
    )

    if args.run_tests:
        print("Running all 17 test queries...")
        run_test_queries(workflow, TEST_QUERIES, log_path=args.log_path)
    else:
        if not args.cell_type or not args.genes:
            parser.error("--cell_type and --genes are required unless --run_tests is set")
        genes_list = [g.strip() for g in args.genes.split(",")]
        print(f"Searching for: cell_type={args.cell_type}, genes={genes_list}")
        results = workflow.search(
            cell_type=args.cell_type,
            genes=genes_list,
            tissue=args.tissue,
            species=args.species,
            target_pmcid=args.target_pmcid,
        )
        output = json.dumps(results, ensure_ascii=False, indent=2)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(output)
            print(f"Results saved to {args.output}")
        else:
            print(output)
