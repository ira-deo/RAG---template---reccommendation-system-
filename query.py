"""
query.py — Take a product description, classify category, retrieve via
BM25 + dense hybrid with RRF fusion, generate scope suggestions via llama3.2.
"""

import os
import sys
import argparse
import re
from pathlib import Path
from typing import Optional

import requests
import chromadb
from rank_bm25 import BM25Okapi

# ── Config ─────────────────────────────────────────────────────────────────────

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL   = "llama3.2"
CHROMA_PATH = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "scope_docs"

TOP_K_DENSE = 10
TOP_K_BM25  = 10
TOP_K_FINAL = 6

# ── Category classifier ────────────────────────────────────────────────────────

CATEGORIES = ["fmcg", "physical_products", "regulated_gov", "services", "software_tech"]

CATEGORY_KEYWORDS = {
    "fmcg": ["fmcg", "consumer goods", "grocery", "food", "beverage", "retail", "packaged", "cpg", "supermarket"],
    "physical_products": ["hardware", "device", "manufacturing", "product design", "supply chain",
                          "prototype", "electronics", "gadget", "machinery", "iot"],
    "regulated_gov": ["government", "compliance", "regulation", "public sector", "gdpr", "hipaa",
                      "audit", "certification", "federal", "municipal", "healthcare", "pharma", "finance"],
    "services": ["consulting", "managed service", "outsourcing", "support", "agency",
                 "professional services", "staffing", "advisory", "bpo", "helpdesk"],
    "software_tech": ["software", "saas", "api", "platform", "mobile app", "web app", "cloud",
                      "tech", "application", "system", "integration", "dashboard", "ai", "ml"],
}

CATEGORY_LABELS = {
    "fmcg": "FMCG",
    "physical_products": "Physical Products",
    "regulated_gov": "Regulated / Gov",
    "services": "Services",
    "software_tech": "Software / Tech",
}


def classify_category(product_description: str) -> tuple[str, dict[str, int]]:
    """Score product description against keyword lists; return best match + scores."""
    lower = product_description.lower()
    scores = {}
    for cat, keywords in CATEGORY_KEYWORDS.items():
        scores[cat] = sum(lower.count(k) for k in keywords)
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        best = "software_tech"
    return best, scores


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed(text: str) -> list[float]:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


# ── Retrieval ─────────────────────────────────────────────────────────────────

def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_collection(COLLECTION_NAME)


def dense_retrieve(query_emb: list[float], category: str, top_k: int) -> list[dict]:
    col = get_collection()
    results = col.query(
        query_embeddings=[query_emb],
        n_results=top_k,
        where={"category": category},
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    if not results["ids"][0]:
        # Fallback: no category filter
        results = col.query(
            query_embeddings=[query_emb],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
    for doc_id, doc, meta, dist in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "id": doc_id,
            "text": doc,
            "meta": meta,
            "score": 1.0 - dist,  # cosine similarity
        })
    return hits


def bm25_retrieve(query: str, category: str, top_k: int) -> list[dict]:
    col = get_collection()
    # Pull all docs for the category
    results = col.get(where={"category": category}, include=["documents", "metadatas"])
    if not results["ids"]:
        results = col.get(include=["documents", "metadatas"])

    corpus = results["documents"]
    ids    = results["ids"]
    metas  = results["metadatas"]

    if not corpus:
        return []

    tokenized = [doc.lower().split() for doc in corpus]
    bm25 = BM25Okapi(tokenized)
    query_tokens = query.lower().split()
    raw_scores = bm25.get_scores(query_tokens)

    ranked = sorted(
        zip(raw_scores, ids, corpus, metas),
        key=lambda x: x[0],
        reverse=True,
    )[:top_k]

    return [
        {"id": doc_id, "text": doc, "meta": meta, "score": score}
        for score, doc_id, doc, meta in ranked
    ]


def rrf_fuse(dense_hits: list[dict], bm25_hits: list[dict], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    docs:   dict[str, dict]  = {}

    for rank, hit in enumerate(dense_hits):
        did = hit["id"]
        scores[did] = scores.get(did, 0) + 1.0 / (k + rank + 1)
        docs[did] = hit

    for rank, hit in enumerate(bm25_hits):
        did = hit["id"]
        scores[did] = scores.get(did, 0) + 1.0 / (k + rank + 1)
        docs[did] = hit

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [docs[did] for did, _ in ranked]


def retrieve(product_description: str, category: str, top_k: int = TOP_K_FINAL) -> list[dict]:
    query_emb   = embed(product_description)
    dense_hits  = dense_retrieve(query_emb, category, TOP_K_DENSE)
    bm25_hits   = bm25_retrieve(product_description, category, TOP_K_BM25)
    fused       = rrf_fuse(dense_hits, bm25_hits)
    return fused[:top_k]


# ── Generation ────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a senior business analyst who specializes in writing scope documents.
Given a product description and retrieved examples from similar scope documents,
suggest what sections and content to include in a new scope document.

Output format — respond ONLY with this structure, no preamble:

## Suggested Scope Document Sections

### [Section Name]
- [What to include / cover]
- [What to include / cover]
...

### [Section Name]
- ...

Include 6–10 sections. Be specific to the product. Each bullet should be a concrete item to address."""


def build_context(hits: list[dict]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        src  = h["meta"].get("source", "unknown")
        sec  = h["meta"].get("section", "")
        label = f"[{i}] {src}" + (f" — {sec}" if sec else "")
        parts.append(f"{label}\n{h['text']}")
    return "\n\n---\n\n".join(parts)


def generate(product_description: str, context: str, category: str) -> str:
    cat_label = CATEGORY_LABELS.get(category, category)
    user_msg = (
        f"Product: {product_description}\n\n"
        f"Category: {cat_label}\n\n"
        f"Retrieved context from similar {cat_label} scope documents:\n\n"
        f"{context}\n\n"
        f"Based on the above, suggest what sections and content to include in a scope document for this product."
    )

    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


# ── Pretty print ──────────────────────────────────────────────────────────────

def print_result(product: str, category: str, hits: list[dict], suggestions: str) -> None:
    cat_label = CATEGORY_LABELS.get(category, category)
    width = 70
    print("\n" + "═" * width)
    print(f"  Product : {product}")
    print(f"  Category: {cat_label}")
    print(f"  Sources : {len(hits)} chunks retrieved")
    print("═" * width)
    print(suggestions)
    print("═" * width + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def run(product: str, category_override: Optional[str] = None, verbose: bool = False) -> dict:
    # 1. Classify
    if category_override:
        category = category_override
        scores = {}
    else:
        category, scores = classify_category(product)

    if verbose:
        print(f"[classify] → {category}  scores={scores}")

    # 2. Retrieve
    hits = retrieve(product, category)
    if verbose:
        print(f"[retrieve] → {len(hits)} chunks after RRF fusion")
        for h in hits:
            print(f"  • {h['meta'].get('source','?')} / {h['meta'].get('section','?')}")

    # 3. Generate
    context     = build_context(hits)
    suggestions = generate(product, context, category)

    # 4. Output
    print_result(product, category, hits, suggestions)

    return {
        "product": product,
        "category": category,
        "hits": hits,
        "suggestions": suggestions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query scope doc RAG system")
    parser.add_argument("product", nargs="?", help="Product description")
    parser.add_argument("--category", help="Override detected category")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    if not args.product:
        parser.print_help()
        sys.exit(1)

    run(args.product, args.category, args.verbose)
