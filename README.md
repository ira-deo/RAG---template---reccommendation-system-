# Scope Doc RAG — Local Suggestion System

Local RAG system for scope document section suggestions.
Input a product description → get structured section suggestions grounded in your corpus.

**Stack:** pdfplumber / python-docx / python-pptx → nomic-embed-text (Ollama) → ChromaDB → BM25 + dense RRF → llama3.2

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Pull Ollama models

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

### 3. Add your scope documents

Drop your files into `corpus/`. Supported formats: `.pdf`, `.docx`, `.pptx`

**Category auto-detection** — filename keywords take priority, then text scoring:

| Category | Detected by keywords |
|---|---|
| `fmcg` | fmcg, consumer goods, retail, grocery, beverage |
| `physical_products` | hardware, device, manufacturing, prototype, iot |
| `regulated_gov` | government, compliance, hipaa, gdpr, public sector |
| `services` | consulting, managed service, outsourcing, agency |
| `software_tech` | software, saas, api, platform, mobile app, cloud |

**Override via subfolder name:**
```
corpus/
  software_tech/   ← all files here tagged as software_tech
    my_doc.pdf
  services/
    another.docx
```

**No real docs?** Generate a sample corpus for testing:
```bash
python generate_sample_corpus.py
```

---

## Usage

### Ingest

```bash
# Ingest entire corpus/
python ingest.py

# Single file with explicit category
python ingest.py --file my_doc.pdf --category services

# Custom corpus dir
python ingest.py --corpus /path/to/my/docs
```

### Query

```bash
# Auto-detect category
python query.py "B2B inventory management SaaS with ERP integration"

# Override category
python query.py "Mobile app for field agents" --category software_tech

# Verbose (shows retrieval details)
python query.py "FMCG snack launch in tier-2 cities" --verbose
```

**Example output:**
```
══════════════════════════════════════════════════════════════════════
  Product : B2B inventory management SaaS with ERP integration
  Category: Software / Tech
  Sources : 6 chunks retrieved
══════════════════════════════════════════════════════════════════════

## Suggested Scope Document Sections

### Executive Summary
- Business problem and solution overview
- Key stakeholders and decision makers
- Project objectives and success metrics

### Functional Requirements
- Module breakdown: inventory, orders, reporting
- ERP integration points (SAP, Oracle, Tally)
- User roles and permission matrix
...
```

### Evaluate (RAGAS 0.1.7)

```bash
# Generate synthetic testset + run evaluation
python evaluate.py

# Control QA pairs per category
python evaluate.py --n-per-cat 5

# Save testset for reuse
python evaluate.py --save testset.json

# Reuse saved testset (skip generation)
python evaluate.py --testset testset.json
```

**Example output:**
```
══════════════════════════════════════════════════════════════════════════
RAGAS EVALUATION RESULTS
══════════════════════════════════════════════════════════════════════════
Category                  context_recall       faithfulness  answer_relevancy
------------------------------------------------------------------------------
FMCG                              0.8125             0.8833            0.7960
Physical Products                 0.7500             0.8200            0.8100
Regulated / Gov                   0.8333             0.7900            0.7800
Services                          0.8000             0.8500            0.8250
Software / Tech                   0.8750             0.9100            0.8600
------------------------------------------------------------------------------
OVERALL AVERAGE                   0.8142             0.8507            0.8142
══════════════════════════════════════════════════════════════════════════
```

---

## Architecture

```
corpus/
├── *.pdf / *.docx / *.pptx

ingest.py
├── parse_pdf()      → pdfplumber, page-level chunks
├── parse_docx()     → heading-delimited sections
├── parse_pptx()     → one chunk per slide
├── embed_texts()    → nomic-embed-text via Ollama
└── ChromaDB upsert  → with {category, source, section} metadata

query.py
├── classify_category()  → keyword scoring → category label
├── dense_retrieve()     → ChromaDB cosine, filtered by category
├── bm25_retrieve()      → BM25Okapi on category-filtered corpus
├── rrf_fuse()           → Reciprocal Rank Fusion (k=60)
└── generate()           → llama3.2, suggestion-style prompt

evaluate.py
├── build_synthetic_testset()  → llama3.2 generates QA from chunks
├── run_ragas_eval()           → RAGAS 0.1.7 with Ollama LLM+embeddings
└── print_score_table()        → per-category + overall table
```

---

## File Reference

| File | Purpose |
|---|---|
| `ingest.py` | Parse → chunk → embed → store |
| `query.py` | Classify → retrieve (BM25+dense RRF) → generate |
| `evaluate.py` | Synthetic QA → RAGAS eval → score table |
| `generate_sample_corpus.py` | Create test .docx files if no real docs |
| `requirements.txt` | Pinned dependencies |
| `corpus/` | Drop your scope docs here |
| `chroma_db/` | Persistent vector store (auto-created) |
