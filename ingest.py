"""
ingest.py — Parse PDF/DOCX/PPTX scope docs, chunk by section/slide,
embed via nomic-embed-text (Ollama), store in ChromaDB with category metadata.
"""

import os
import sys
import hashlib
import argparse
from pathlib import Path
from typing import Optional

import chromadb
import requests

# ── Format parsers ────────────────────────────────────────────────────────────

def parse_pdf(path: str) -> list[dict]:
    """Extract text chunks from PDF, one chunk per page."""
    import pdfplumber
    chunks = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if len(text) < 30:
                continue
            chunks.append({
                "text": text,
                "source": path,
                "page": i + 1,
                "section": f"Page {i + 1}",
            })
    return chunks


def parse_docx(path: str) -> list[dict]:
    """Extract text chunks from DOCX, grouped by heading-delimited sections."""
    from docx import Document
    doc = Document(path)
    chunks = []
    current_section = "Introduction"
    current_text: list[str] = []

    for para in doc.paragraphs:
        style = para.style.name or ""
        text = para.text.strip()
        if not text:
            continue

        is_heading = style.startswith("Heading") or style.startswith("Title")
        if is_heading:
            if current_text:
                chunks.append({
                    "text": "\n".join(current_text),
                    "source": path,
                    "section": current_section,
                })
            current_section = text
            current_text = []
        else:
            current_text.append(text)

    if current_text:
        chunks.append({
            "text": "\n".join(current_text),
            "source": path,
            "section": current_section,
        })
    return chunks


def parse_pptx(path: str) -> list[dict]:
    """Extract text chunks from PPTX, one chunk per slide."""
    from pptx import Presentation
    prs = Presentation(path)
    chunks = []
    for i, slide in enumerate(prs.slides):
        texts = []
        title = f"Slide {i + 1}"
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            for j, para in enumerate(shape.text_frame.paragraphs):
                t = para.text.strip()
                if not t:
                    continue
                if j == 0 and i == 0 or (shape.shape_type == 13):
                    title = t
                texts.append(t)
        combined = "\n".join(texts).strip()
        if len(combined) < 30:
            continue
        chunks.append({
            "text": combined,
            "source": path,
            "section": title,
            "slide": i + 1,
        })
    return chunks


# ── Embedding via Ollama ───────────────────────────────────────────────────────

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = "nomic-embed-text"


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Call Ollama embedding endpoint for a batch of texts."""
    embeddings = []
    for text in texts:
        resp = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=60,
        )
        resp.raise_for_status()
        embeddings.append(resp.json()["embedding"])
    return embeddings


# ── Category detection ─────────────────────────────────────────────────────────

CATEGORIES = ["fmcg", "physical_products", "regulated_gov", "services", "software_tech"]

CATEGORY_KEYWORDS = {
    "fmcg": ["fmcg", "consumer goods", "grocery", "food", "beverage", "retail", "packaged"],
    "physical_products": ["hardware", "device", "manufacturing", "product design", "supply chain", "prototype"],
    "regulated_gov": ["government", "compliance", "regulation", "public sector", "gdpr", "hipaa", "audit", "certification"],
    "services": ["consulting", "managed service", "outsourcing", "support", "agency", "professional services"],
    "software_tech": ["software", "saas", "api", "platform", "mobile app", "web app", "cloud", "tech"],
}


def detect_category_from_filename(filename: str) -> Optional[str]:
    """Guess category from filename."""
    lower = filename.lower()
    for cat, keywords in CATEGORY_KEYWORDS.items():
        if any(k in lower for k in keywords):
            return cat
    # Fallback: match folder name
    for cat in CATEGORIES:
        if cat.replace("_", "") in lower.replace("_", "").replace("-", ""):
            return cat
    return None


def detect_category_from_text(text: str) -> str:
    """Score text against keyword lists, return best match."""
    lower = text.lower()
    scores = {cat: 0 for cat in CATEGORIES}
    for cat, keywords in CATEGORY_KEYWORDS.items():
        scores[cat] = sum(lower.count(k) for k in keywords)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "software_tech"


# ── ChromaDB setup ─────────────────────────────────────────────────────────────

CHROMA_PATH = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "scope_docs"


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    col = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return col


# ── Main ingestion ─────────────────────────────────────────────────────────────

def chunk_id(source: str, section: str, idx: int) -> str:
    raw = f"{source}::{section}::{idx}"
    return hashlib.md5(raw.encode()).hexdigest()


def ingest_file(path: str, category: Optional[str] = None) -> int:
    p = Path(path)
    suffix = p.suffix.lower()

    print(f"  Parsing {p.name} …")
    if suffix == ".pdf":
        chunks = parse_pdf(path)
    elif suffix == ".docx":
        chunks = parse_docx(path)
    elif suffix in (".pptx", ".ppt"):
        chunks = parse_pptx(path)
    else:
        print(f"  ⚠ Unsupported format: {suffix}")
        return 0

    if not chunks:
        print(f"  ⚠ No content extracted from {p.name}")
        return 0

    # Detect category
    if not category:
        category = detect_category_from_filename(p.name)
    if not category:
        all_text = " ".join(c["text"] for c in chunks[:5])
        category = detect_category_from_text(all_text)

    print(f"  Category → {category}")
    print(f"  Embedding {len(chunks)} chunks …")

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    col = get_collection()
    ids, docs, metas, embeds = [], [], [], []
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        cid = chunk_id(path, chunk.get("section", ""), i)
        meta = {
            "category": category,
            "source": p.name,
            "section": chunk.get("section", ""),
        }
        if "page" in chunk:
            meta["page"] = chunk["page"]
        if "slide" in chunk:
            meta["slide"] = chunk["slide"]

        ids.append(cid)
        docs.append(chunk["text"])
        metas.append(meta)
        embeds.append(emb)

    # Upsert in batches of 50
    batch = 50
    for start in range(0, len(ids), batch):
        col.upsert(
            ids=ids[start : start + batch],
            documents=docs[start : start + batch],
            metadatas=metas[start : start + batch],
            embeddings=embeds[start : start + batch],
        )

    print(f"  ✓ Stored {len(ids)} chunks")
    return len(ids)


def ingest_corpus(corpus_dir: str = "corpus") -> None:
    corpus = Path(corpus_dir)
    if not corpus.exists():
        print(f"Corpus directory '{corpus_dir}' not found.")
        sys.exit(1)

    files = list(corpus.rglob("*.pdf")) + \
            list(corpus.rglob("*.docx")) + \
            list(corpus.rglob("*.pptx"))

    if not files:
        print("No supported files found in corpus/")
        sys.exit(1)

    total = 0
    for f in sorted(files):
        # Allow per-subfolder category override
        cat = None
        for part in f.parts:
            if part.lower().replace("-", "_") in CATEGORIES:
                cat = part.lower().replace("-", "_")
                break
        print(f"\n[{f.relative_to(corpus)}]")
        total += ingest_file(str(f), category=cat)

    print(f"\n✓ Ingestion complete — {total} total chunks stored.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest scope docs into ChromaDB")
    parser.add_argument("--corpus", default="corpus", help="Path to corpus directory")
    parser.add_argument("--file", help="Ingest a single file")
    parser.add_argument("--category", help="Override category for --file")
    args = parser.parse_args()

    if args.file:
        ingest_file(args.file, args.category)
    else:
        ingest_corpus(args.corpus)
