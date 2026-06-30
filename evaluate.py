"""
evaluate.py — RAGAS 0.1.7 evaluation with Ollama-generated synthetic testset.
Metrics: context_recall, faithfulness, answer_relevancy
Output: per-category scores + overall average table.

Pin: pip install ragas==0.1.7
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Optional

import requests
import chromadb
from datasets import Dataset

# ── Config ─────────────────────────────────────────────────────────────────────

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL   = "llama3.2"
CHROMA_PATH = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "scope_docs"

CATEGORIES = ["fmcg", "physical_products", "regulated_gov", "services", "software_tech"]
CATEGORY_LABELS = {
    "fmcg": "FMCG",
    "physical_products": "Physical Products",
    "regulated_gov": "Regulated / Gov",
    "services": "Services",
    "software_tech": "Software / Tech",
}
QA_PER_CATEGORY = 4  # 3–5 synthetic pairs per category

# ── Ollama helpers ─────────────────────────────────────────────────────────────

def ollama_chat(system: str, user: str, model: str = LLM_MODEL, timeout: int = 90) -> str:
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def ollama_embed(text: str) -> list[float]:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


# ── RAGAS Ollama wrappers ─────────────────────────────────────────────────────

def make_ragas_llm():
    """Return a RAGAS-compatible LLM wrapper using Ollama."""
    from ragas.llms import BaseRagasLLM
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class OllamaChatModel(BaseChatModel):
        model: str = LLM_MODEL

        @property
        def _llm_type(self) -> str:
            return "ollama-chat"

        def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
            system = ""
            human  = ""
            for m in messages:
                if isinstance(m, SystemMessage):
                    system = m.content
                elif isinstance(m, HumanMessage):
                    human = m.content

            content = ollama_chat(system or "You are a helpful assistant.", human)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            return self._generate(messages, stop=stop)

    return OllamaChatModel()


def make_ragas_embeddings():
    """Return a RAGAS-compatible embeddings wrapper using Ollama."""
    from langchain_core.embeddings import Embeddings

    class OllamaEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [ollama_embed(t) for t in texts]

        def embed_query(self, text: str) -> list[float]:
            return ollama_embed(text)

    return OllamaEmbeddings()


# ── ChromaDB access ───────────────────────────────────────────────────────────

def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_collection(COLLECTION_NAME)


def get_chunks_for_category(category: str, limit: int = 30) -> list[dict]:
    col = get_collection()
    results = col.get(
        where={"category": category},
        include=["documents", "metadatas"],
        limit=limit,
    )
    chunks = []
    for doc, meta in zip(results["documents"], results["metadatas"]):
        chunks.append({"text": doc, "meta": meta})
    return chunks


# ── Synthetic QA generation ───────────────────────────────────────────────────

QA_SYSTEM = """You are a business analyst creating evaluation questions for a scope document RAG system.
Given a chunk of text from a scope document, generate a question-answer pair.

Output ONLY valid JSON with this exact structure, no markdown, no preamble:
{"question": "...", "answer": "..."}

The question should ask about what to include in a scope document.
The answer should be derivable from the provided text.
Keep the answer factual and concise (1-3 sentences)."""


def generate_qa_pair(chunk_text: str, category: str) -> Optional[dict]:
    cat_label = CATEGORY_LABELS.get(category, category)
    user = (
        f"Category: {cat_label}\n\n"
        f"Scope document chunk:\n{chunk_text[:800]}\n\n"
        f"Generate a question-answer pair about what to include in a {cat_label} scope document."
    )
    try:
        raw = ollama_chat(QA_SYSTEM, user, timeout=60)
        # Strip any accidental markdown fences
        raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        qa  = json.loads(raw)
        if "question" in qa and "answer" in qa:
            return qa
    except Exception as e:
        print(f"    ⚠ QA generation failed: {e}")
    return None


def build_synthetic_testset(n_per_cat: int = QA_PER_CATEGORY) -> list[dict]:
    """Generate synthetic QA pairs per category from ingested chunks."""
    testset = []
    for cat in CATEGORIES:
        print(f"  Generating QA for {CATEGORY_LABELS[cat]} …")
        chunks = get_chunks_for_category(cat, limit=40)
        if not chunks:
            print(f"    ⚠ No chunks found for {cat}, skipping")
            continue

        # Sample evenly across available chunks
        step = max(1, len(chunks) // n_per_cat)
        sampled = [chunks[i] for i in range(0, len(chunks), step)][:n_per_cat]

        for chunk in sampled:
            qa = generate_qa_pair(chunk["text"], cat)
            if qa:
                testset.append({
                    "question":  qa["question"],
                    "answer":    qa["answer"],
                    "contexts":  [chunk["text"]],
                    "category":  cat,
                    "ground_truth": qa["answer"],
                })
                print(f"    ✓ Q: {qa['question'][:60]}…")
            time.sleep(0.5)  # Rate limit Ollama

    return testset


# ── Answer generation for eval ─────────────────────────────────────────────────

ANSWER_SYSTEM = """You are a scope document advisor. Given a question about what to include
in a scope document and some retrieved context, provide a concise answer (2-4 sentences).
Answer only from the provided context."""


def generate_answer(question: str, contexts: list[str]) -> str:
    context_text = "\n\n".join(contexts[:3])
    user = f"Context:\n{context_text}\n\nQuestion: {question}"
    try:
        return ollama_chat(ANSWER_SYSTEM, user, timeout=90)
    except Exception as e:
        return f"[generation failed: {e}]"


# ── RAGAS evaluation ──────────────────────────────────────────────────────────

def run_ragas_eval(testset: list[dict]) -> dict:
    """Run RAGAS evaluation. Returns per-category and overall scores."""
    from ragas import evaluate
    from ragas.metrics import (
        context_recall,
        faithfulness,
        answer_relevancy,
    )

    llm    = make_ragas_llm()
    embeds = make_ragas_embeddings()

    # Patch metrics to use Ollama
    for metric in [context_recall, faithfulness, answer_relevancy]:
        metric.llm = llm
        if hasattr(metric, "embeddings"):
            metric.embeddings = embeds

    # Generate answers if missing
    print("\n  Generating answers for eval questions …")
    for item in testset:
        if "generated_answer" not in item:
            item["generated_answer"] = generate_answer(item["question"], item["contexts"])

    results_by_cat: dict[str, list] = {cat: [] for cat in CATEGORIES}

    for cat in CATEGORIES:
        cat_items = [i for i in testset if i["category"] == cat]
        if not cat_items:
            continue
        print(f"\n  Evaluating {CATEGORY_LABELS[cat]} ({len(cat_items)} items) …")

        ds = Dataset.from_list([
            {
                "question":   i["question"],
                "answer":     i["generated_answer"],
                "contexts":   i["contexts"],
                "ground_truth": i["ground_truth"],
            }
            for i in cat_items
        ])

        try:
            result = evaluate(
                ds,
                metrics=[context_recall, faithfulness, answer_relevancy],
            )
            results_by_cat[cat] = result.to_pandas().to_dict(orient="records")
        except Exception as e:
            print(f"    ⚠ RAGAS eval failed for {cat}: {e}")

    return results_by_cat


# ── Score table ───────────────────────────────────────────────────────────────

def print_score_table(results_by_cat: dict) -> None:
    metrics = ["context_recall", "faithfulness", "answer_relevancy"]
    col_w = 20

    # Header
    header = f"{'Category':<22}" + "".join(f"{m:>{col_w}}" for m in metrics)
    print("\n" + "=" * (22 + col_w * len(metrics)))
    print("RAGAS EVALUATION RESULTS")
    print("=" * (22 + col_w * len(metrics)))
    print(header)
    print("-" * (22 + col_w * len(metrics)))

    all_scores: dict[str, list[float]] = {m: [] for m in metrics}

    for cat in CATEGORIES:
        rows = results_by_cat.get(cat, [])
        if not rows:
            label = CATEGORY_LABELS.get(cat, cat)
            print(f"{label:<22}" + "".join(f"{'N/A':>{col_w}}" for _ in metrics))
            continue

        avg = {}
        for m in metrics:
            vals = [r.get(m, 0) for r in rows if r.get(m) is not None]
            avg[m] = sum(vals) / len(vals) if vals else 0.0
            all_scores[m].extend(vals)

        label = CATEGORY_LABELS.get(cat, cat)
        row = f"{label:<22}" + "".join(f"{avg[m]:>{col_w}.4f}" for m in metrics)
        print(row)

    # Overall
    print("-" * (22 + col_w * len(metrics)))
    overall_row = f"{'OVERALL AVERAGE':<22}"
    for m in metrics:
        vals = all_scores[m]
        overall = sum(vals) / len(vals) if vals else 0.0
        overall_row += f"{overall:>{col_w}.4f}"
    print(overall_row)
    print("=" * (22 + col_w * len(metrics)) + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate scope RAG with RAGAS 0.1.7")
    parser.add_argument("--testset",  help="Path to existing testset JSON (skip generation)")
    parser.add_argument("--save",     help="Save generated testset to JSON path")
    parser.add_argument("--n-per-cat", type=int, default=QA_PER_CATEGORY,
                        help=f"Synthetic QA pairs per category (default: {QA_PER_CATEGORY})")
    args = parser.parse_args()

    # Load or generate testset
    if args.testset and Path(args.testset).exists():
        print(f"Loading testset from {args.testset} …")
        with open(args.testset) as f:
            testset = json.load(f)
    else:
        print("Generating synthetic testset from ingested chunks …")
        testset = build_synthetic_testset(n_per_cat=args.n_per_cat)
        if not testset:
            print("No testset items generated. Ensure corpus is ingested first.")
            sys.exit(1)

    if args.save:
        with open(args.save, "w") as f:
            json.dump(testset, f, indent=2)
        print(f"Testset saved to {args.save}")

    print(f"\n✓ Testset: {len(testset)} items across {len(set(i['category'] for i in testset))} categories")

    # Run RAGAS
    print("\nRunning RAGAS evaluation (this may take a few minutes) …")
    results = run_ragas_eval(testset)

    # Print table
    print_score_table(results)
