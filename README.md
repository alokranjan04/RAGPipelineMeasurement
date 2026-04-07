# RAG Pipeline

## Overview

This repository contains an experimental Retrieval-Augmented Generation (RAG) pipeline built as a Streamlit app.
It can load PDF documents, split them into context chunks, embed them, and answer user questions using local and cloud language models.

The app also supports evaluation workflows with split datasets and optional telemetry via Langfuse.

## Architecture

The project is built around these components:

- `app.py` — Streamlit application and main runtime.
- `prompts.py` — System prompt configuration for citation-aware answer generation.
- `data/` — Contains evaluation data and split dataset files.

### Core flow

1. User uploads a PDF.
2. `PyPDFLoader` reads the PDF pages.
3. `RecursiveCharacterTextSplitter` converts the document into overlapping text chunks.
4. `OllamaEmbeddings` converts chunks into semantic vectors.
5. Two retrievers are created:
   - `BM25Retriever` for keyword-style retrieval.
   - `QdrantVectorStore` for dense semantic retrieval.
6. The app queries one or more LLMs to answer the user's question.

### Models and backends

- Local models via `langchain_ollama`: Llama 3.2, Mistral 7B, Phi-4 Mini.
- Cloud model via `langchain_openai`: GPT-4o Mini.
- Optional Langfuse telemetry using `langfuse.langchain.CallbackHandler`.

## Data

The `data/` directory includes:

- `evaluation.md` — evaluation notes and instructions.
- `evaluationData1.json` — raw evaluation dataset.
- `split_json.py` — helper script for splitting evaluation data.
- `split_eval_data/` — dataset shards created for evaluation.

The app itself is document-driven: users upload PDFs at runtime, and the app dynamically builds retrieval indexes from the uploaded document.

## Why this project exists

This repo is designed to demonstrate how retrieval-augmented generation can be built with a mix of local and cloud LLMs.
It is useful for:

- Testing local embedding + retrieval workflows.
- Comparing retrieval performance between BM25 and vector-based search.
- Measuring answer faithfulness, relevance, and citations.
- Running a lightweight interactive QA demo over PDF content.

## Installation

1. Clone the repository:

```bash
git clone <repo-url>
cd "RAG Pipeline"
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create or update `.env.local` with your environment values.

5. Start the app:

```bash
streamlit run app.py
```

## Environment configuration

Use `.env.local` to store secrets and local service endpoints.
Do not commit `.env.local` to git.

Required / optional variables:

```env
# Required for OpenAI GPT-4o Mini
OPENAI_API_KEY="your-openai-api-key"

# Optional Langfuse telemetry
LANGFUSE_PUBLIC_KEY="your-public-key"
LANGFUSE_SECRET_KEY="your-secret-key"

# Optional Qdrant endpoint if not using the default local service
QDRANT_URL="http://localhost:6333"
```

If you do not use OpenAI or Langfuse, you can leave those fields blank and rely on the local Ollama models.

## Running with Docker

A lightweight `docker-compose.yml` is included for Langfuse and PostgreSQL.
It is optional and only required if you want to run Langfuse locally.

Start the stack with:

```bash
docker-compose up -d
```

## Screenshots

### Main Application Interface
![Screenshot 1](images/Screenshot%202026-04-04%20114244.png)

### Document Processing and Retrieval
![Screenshot 2](images/Screenshot%202026-04-04%20115004.png)

### Model Comparison and Analysis
![Screenshot 3](images/Screenshot%202026-04-04%20115615.png)

### Advanced Features and Metrics
![Screenshot 4](images/Screenshot%202026-04-04%20115945.png)

## Notes

- Make sure a Qdrant service is available at `http://localhost:6333` if you plan to use the vector store.
- Install and configure Ollama locally for the local model backends.
- The system prompt in `prompts.py` enforces citation-aware output and reduces hallucinations.

## File summary

- `app.py` — main Streamlit app.
- `prompts.py` — prompt template and citation rules.
- `.env.local` — local environment configuration guide.
- `requirements.txt` — Python dependencies.
- `.gitignore` — ignores local files and secrets.
- `docker-compose.yml` — optional Langfuse/PostgreSQL services.
- `data/` — evaluation dataset and helper scripts.
# RAGPipelineMeasurement
