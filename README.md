# Neom's Medical Chatbot

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green?logo=chainlink&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-black?logo=flask&logoColor=white)
![Pinecone](https://img.shields.io/badge/Pinecone-VectorDB-purple)
![Gemini](https://img.shields.io/badge/Google-Gemini%201.5%20Flash-blue?logo=google&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

A production-ready medical question-answering chatbot built with **Retrieval-Augmented Generation (RAG)**. It answers health-related questions by retrieving relevant passages from your own medical PDF library and grounding every response in that source material — eliminating hallucinations and keeping answers traceable to real medical literature.

> **Disclaimer:** This chatbot is intended for informational and educational purposes only. It does not constitute medical advice. Always consult a qualified healthcare professional for personal health decisions.

---

## Table of Contents

- [Why RAG for a Medical Chatbot?](#why-rag-for-a-medical-chatbot)
- [Architecture Overview](#architecture-overview)
- [Tech Stack](#tech-stack)
- [Prerequisites](#prerequisites)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [1. Clone and set up the environment](#1-clone-and-set-up-the-environment)
  - [2. Install dependencies](#2-install-dependencies)
  - [3. Configure API keys](#3-configure-api-keys)
  - [4. Add your medical PDFs](#4-add-your-medical-pdfs)
  - [5. Ingest documents into Pinecone](#5-ingest-documents-into-pinecone)
  - [6. Run the application](#6-run-the-application)
- [How the RAG Pipeline Works](#how-the-rag-pipeline-works)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

---

## Why RAG for a Medical Chatbot?

Large language models like Gemini are trained on general internet data. While they have broad medical knowledge, they have two critical limitations in a healthcare context:

1. **Hallucination** — LLMs can confidently generate plausible-sounding but factually incorrect medical information.
2. **Knowledge cutoff** — They cannot access proprietary, specialized, or recently published medical literature.

**Retrieval-Augmented Generation (RAG)** solves both problems. Instead of relying on the model's parametric memory, RAG retrieves the most relevant passages from a trusted document store and supplies them as context at inference time. The LLM then generates an answer *grounded in those specific passages* — making responses both accurate and auditable.

This architecture is particularly well-suited for medical applications where correctness is non-negotiable.


## Getting Started

### 1. Clone and set up the environment

```bash
git clone https://github.com/WisdomAnalyst/NeomsMedicalChatbot-.git
cd NeomsMedicalChatbot-

conda create -n medibot python=3.10 -y
conda activate medibot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Expected output: all packages resolve without conflicts. The install includes LangChain, Flask, sentence-transformers, and the Pinecone client.

### 3. Configure API keys

Open `.env` and replace the placeholder values with your actual keys:

```
PINECONE_API_KEY="your-pinecone-api-key"
GOOGLE_API_KEY="AIzaSyXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
```

Your Google API key is free and available at [aistudio.google.com](https://aistudio.google.com) — it starts with `AIza`.

> Never commit `.env` to version control. It is already listed in `.gitignore`.

### 4. Add your medical PDFs

Create a `data/` folder in the project root and place your PDF files inside it:

```bash
mkdir data
# Copy your medical PDFs into data/
```

The ingestion script will recursively load all `*.pdf` files from this folder. Any standard medical textbook, clinical guideline, or research paper in PDF format will work.

### 5. Ingest documents into Pinecone

This step only needs to be run **once** (or whenever you add new documents):

```bash
python store_index.py
```

What this does:
1. Loads all PDFs from `data/`
2. Splits them into 500-token chunks with a 20-token overlap
3. Generates a 384-dimensional embedding for each chunk using `all-MiniLM-L6-v2`
4. Uploads all vectors to your Pinecone `medibot` index

Expected output:
```
Loaded 2,240 text chunks. Uploading to Pinecone...
Index created and documents stored successfully.
```

> **Note:** Ingestion time depends on the size of your PDF library. A 400-page medical textbook typically produces ~800–1,000 chunks and takes 2–4 minutes to embed and upload.

### 6. Run the application

```bash
python app.py
```

Open your browser and navigate to `http://localhost:8080`. You should see the chat interface. Type a medical question to test the pipeline end-to-end.

---

## How the RAG Pipeline Works

Understanding the pipeline helps you tune it for your use case.

### Ingestion (offline)

When you run `store_index.py`, the following happens:

**Load** — `DirectoryLoader` walks the `data/` folder and uses `PyPDFLoader` to extract raw text from each page of every PDF.

**Split** — `RecursiveCharacterTextSplitter` breaks the full document text into overlapping chunks of 500 tokens. The 20-token overlap ensures that sentences split across chunk boundaries are still retrievable.

**Embed** — Each chunk is passed through `sentence-transformers/all-MiniLM-L6-v2`, a lightweight but highly capable model that produces a 384-dimensional semantic vector. This model runs locally — no API call required at ingestion time.

**Store** — `PineconeVectorStore.from_documents()` uploads all vectors along with their source text as metadata to your Pinecone index.

### Retrieval and Generation (online, per query)

When a user submits a question:

**Embed the query** — The same `all-MiniLM-L6-v2` model embeds the user's question into a 384-dim vector.

**Retrieve** — Pinecone performs a cosine similarity search and returns the top-3 most semantically similar document chunks.

**Prompt construction** — LangChain assembles a prompt combining the system instruction (defined in `src/prompt.py`), the 3 retrieved chunks as context, and the user's question.

**Generate** — `ChatGoogleGenerativeAI` sends the assembled prompt to `gemini-1.5-flash`. The model is instructed to answer *only from the provided context* and to acknowledge when the answer is not available.

**Respond** — The answer is returned to the Flask `/get` endpoint and displayed in the chat UI.

### Why these specific design choices?

- **`all-MiniLM-L6-v2`** was chosen over larger embedding models because it runs locally (no cost, no latency), produces high-quality semantic embeddings for medical text, and its 384-dim output keeps Pinecone storage costs low.
- **Chunk size of 500 tokens** balances retrieval precision (smaller chunks are more targeted) against context completeness (too small and you lose surrounding meaning).
- **Top-3 retrieval** provides enough context for nuanced answers without exceeding the model's context window or introducing irrelevant content.

---

## Troubleshooting

**`PineconeException: index not found`**
The index name in `app.py` and `store_index.py` must exactly match the index you created in the Pinecone dashboard. Both are set to `"medibot"`. If you named your index differently, update the `index_name` argument in both files.

**`DefaultCredentialsError` or `API_KEY_INVALID` from Google**
Your `GOOGLE_API_KEY` in `.env` is missing or incorrect. Keys must start with `AIza` and come from [aistudio.google.com](https://aistudio.google.com) — not Google Cloud Console. Regenerate the key if needed.

**`No documents found` during ingestion**
Ensure your PDF files are inside the `data/` folder (not a subfolder) and that the filenames end with `.pdf`. Run `python store_index.py` from the project root directory.

**Slow embedding during ingestion**
The first run downloads the `all-MiniLM-L6-v2` model (~90 MB) from HuggingFace Hub. Subsequent runs use the cached model and are significantly faster.

**Chat UI loads but answers are generic or hallucinated**
This usually means the retriever is not finding relevant chunks. Check that `store_index.py` completed successfully and that the Pinecone index has vectors in it (visible in the Pinecone dashboard under the `medibot` index stats).

---

## Contributing

Contributions are welcome. To propose a change:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes with a descriptive message
4. Open a pull request against `main`

Please keep pull requests focused on a single concern. For significant changes, open an issue first to discuss the approach.

---

## License

This project is licensed under the [MIT License](LICENSE).
