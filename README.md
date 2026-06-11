# Privacy-Preserving Local RAG Pipeline

> Query your sensitive documents with AI — fully offline, zero cloud, zero data leakage.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU--Optimized-orange?style=flat-square&logo=pytorch)
![LangChain](https://img.shields.io/badge/LangChain-Modular-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## What Is This?

A fully **air-gapped Retrieval-Augmented Generation (RAG)** system built from scratch with Python, PyTorch, and LangChain. It lets you ask plain-English questions about your local PDF or TXT documents and get precise, factual answers — all on your own machine, with no API keys, no cloud calls, and no data ever leaving your device.

Designed to run comfortably on standard consumer hardware (8GB+ RAM, CPU-only).

---

## Features

- **100% Offline** — Embeddings, retrieval, and inference all run locally. Nothing touches the internet.
- **Extractive QA** — Answers are exact spans extracted from your documents, not generated guesses. Hallucinations are architecturally impossible.
- **Lightweight** — The entire inference model is ~260MB. Loads in seconds alongside your other apps.
- **Commodity Hardware Ready** — No GPU required. Runs on any modern laptop with 8GB+ RAM.
- **Modern Stack** — Uses `langchain_huggingface` (not the deprecated `langchain_community`) and direct PyTorch tensor execution instead of deprecated HuggingFace pipeline wrappers.

---

## Architecture

```
Your Document (PDF / TXT)
        │
        ▼
 RecursiveCharacterTextSplitter   ← Preserves paragraph & sentence boundaries
        │
        ▼
  all-MiniLM-L6-v2 Embeddings    ← Hugging Face sentence transformer
        │
        ▼
     ChromaDB (local)             ← Persisted vector store on disk
        │
   [Query Time]
        │
        ▼
  Semantic Vector Search          ← Top-k relevant chunks retrieved
        │
        ▼
  distilbert-base-cased-distilled-squad
  (Direct PyTorch tensor execution)
        │
        ▼
      Answer + Source Span
```

| Component | Technology |
|---|---|
| Orchestration | LangChain |
| Text Chunking | `RecursiveCharacterTextSplitter` |
| Embeddings | `all-MiniLM-L6-v2` (Hugging Face) |
| Vector Store | ChromaDB (local persistence) |
| QA Model | `distilbert-base-cased-distilled-squad` |
| Inference | Direct PyTorch tensor execution |

---

## Quick Start

### Prerequisites

- Python 3.10+
- 8GB+ RAM
- No GPU required

### 1. Clone the Repository

```bash
[[git clone https://github.com/aayush391/local-rag-pipeline.git
cd local-rag-pipeline]
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows (PowerShell)**
```powershell
.\venv\Scripts\activate
```
> If you hit an execution policy error, run this first (scoped to your current terminal only):
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
> ```

**macOS / Linux**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add Your Document

Place any `.pdf` or `.txt` file in the project root, then update the `sample_file` path at the bottom of `app.py` to point to it.

### 5. Run

```bash
python app.py
```

---

## Engineering Decisions

### DistilBERT over Llama / Mistral

Generative LLMs like Llama-3 8B require 5–8GB just for model weights, causing severe memory swapping on 8GB consumer machines. Since the goal here is **factual precision and speed, not conversational generation**, DistilBERT is the right tool — it's 260MB, loads instantly, and extracts exact answer spans directly from your text rather than generating anything.

### Manual Tensor Execution

HuggingFace `transformers` v5 deprecated the high-level `pipeline("question-answering")` wrapper. Rather than pinning to legacy versions, the `LocalInference` class bypasses the wrapper entirely — manually tokenizing input, running the forward pass, extracting `start_logits` / `end_logits`, and decoding the result. This gives precise control over CPU inference and future-proofs the codebase.

### Dependency Decoupling

Migrated off the monolithic `langchain_community` package to `langchain_huggingface`, aligning with LangChain's current modular ecosystem and avoiding future deprecation breakage.

---

## Roadmap

- [ ] **Streamlit UI** — Web interface for non-technical users
- [ ] **Auto GPU Detection** — Dynamically route tensor ops to CUDA/MPS when available
- [ ] **Multi-document support** — Query across an entire folder of files
- [ ] **Answer confidence scores** — Surface model confidence alongside extracted spans

---

## Contributing

PRs and issues are welcome. Please open an issue first to discuss major changes.

---

## License

MIT
