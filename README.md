# 📄 DocBot — RAG-Powered Document Q&A Assistant

DocBot is a full-stack Retrieval-Augmented Generation (RAG) chatbot that answers
questions about your own documents (resumes, project write-ups, policy docs,
manuals, etc.) using **Azure OpenAI** for embeddings + generation and
**ChromaDB** as the vector store — instead of relying on an LLM's generic,
possibly outdated or hallucinated knowledge.

Built as a hands-on demonstration of the RAG pattern I worked with in
production at McKesson (clinical documentation Q&A using Azure OpenAI +
Azure Service Bus).

---

## Why RAG?

A raw LLM only knows what it was trained on — it has never seen your private
documents. RAG fixes this by:

1. **Retrieving** the most relevant chunks of your own documents for a given question
2. **Augmenting** the LLM's prompt with that retrieved context
3. **Generating** an answer that's grounded in your actual data, not a guess

This means the model can correctly answer "What RAG experience does this
person have?" from a resume it has never been trained on, and — just as
importantly — say "I don't have that information" instead of hallucinating
when the answer isn't in the documents.

---

## Architecture

```
                         ┌─────────────────────────┐
                         │   Documents (PDF/TXT)    │
                         └────────────┬─────────────┘
                                      │
                              1. Chunking
                       (token-based, with overlap)
                                      │
                                      ▼
                       2. Embedding (Azure OpenAI)
                                      │
                                      ▼
                        3. Store in ChromaDB (vector DB)
                                      │
        ═══════════════════════════════════════════════════
                    (everything below runs LIVE per question)
        ═══════════════════════════════════════════════════
                                      │
     User question ───► 4. Embed question ───► 5. Similarity search in Chroma
                                      │
                          6. Build prompt (question + retrieved chunks)
                                      │
                          7. Azure OpenAI chat completion
                                      │
                                      ▼
                            Grounded, cited answer
```

**Stack:**

| Layer | Technology |
|---|---|
| Embeddings + LLM | Azure OpenAI (`text-embedding-3-small`, `gpt-4o-mini`) |
| Vector store | ChromaDB (local, persistent) |
| Backend API | FastAPI (Python) |
| Frontend | React (CDN, no build step) |
| Document parsing | pypdf |
| Tokenization | tiktoken (for accurate token-based chunking) |

---

## Project structure

```
docbot-rag/
├── backend/
│   ├── main.py           # FastAPI app: /chat and /upload endpoints
│   ├── config.py         # env config + Azure OpenAI client factory
│   ├── chunking.py       # token-based chunking with overlap
│   ├── ingest.py         # document -> chunks -> embeddings -> ChromaDB
│   ├── rag_pipeline.py   # retrieval + prompt construction + generation
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   └── index.html        # React chat UI (CDN-based, just open in browser)
├── sample_docs/
│   └── resume_sample.txt # replace with your own resume/docs
└── README.md
```

---

## Setup

### 1. Prerequisites
- Python 3.10+
- An Azure OpenAI resource with two deployments created:
  - an **embedding** model (e.g. `text-embedding-3-small`)
  - a **chat** model (e.g. `gpt-4o-mini` or `gpt-4o`)

### 2. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env with your Azure OpenAI key, endpoint, and deployment names
```

### 3. Ingest your documents

Drop your resume/project docs (`.pdf`, `.txt`, or `.md`) into `sample_docs/`,
then run:

```bash
python ingest.py ../sample_docs
```

This chunks each file, embeds every chunk via Azure OpenAI, and stores the
vectors in a local persistent ChromaDB (`backend/chroma_store/`).

### 4. Run the API

```bash
uvicorn main:app --reload --port 8000
```

### 5. Run the frontend

No build step needed — just open `frontend/index.html` directly in your
browser (or serve it with any static server). It talks to the API at
`http://localhost:8000`.

You can also upload new documents live from the chat UI's 📎 button — it
hits the `/upload` endpoint, which ingests the file on the fly.

---

## Example interaction

```
Q: What RAG experience does this person have?
A: They built HIPAA-compliant clinical systems at McKesson and integrated
   RAG pipelines with Azure OpenAI to let clinicians query internal clinical
   documentation using natural language.
   Sources: resume_sample.txt

Q: Do they know Kubernetes?
A: I don't have that information in the documents provided.
```

Note the second answer — the model refuses to guess when the document
doesn't cover something. That's the whole point of grounding generation in
retrieved context: **accuracy over confident-sounding guesses.**

---

## Design decisions worth calling out (useful in interviews)

- **Token-based chunking, not character-based** (`chunking.py`): chunk size
  is measured in the same units the embedding model actually consumes,
  which gives more predictable, model-aware chunk boundaries.
- **Chunk overlap**: prevents meaning from being severed when a sentence
  falls across a chunk boundary.
- **Low temperature (0.2) on generation**: RAG answers should be grounded
  and consistent, not "creative."
- **Explicit "say you don't know" instruction in the system prompt**: the
  single most effective way to reduce hallucination in a RAG system.
- **Source citations returned alongside the answer**: lets a user verify
  where an answer came from — important for any real-world (e.g. clinical,
  compliance, legal) RAG application.
- **Live `/upload` endpoint**: shows the ingestion pipeline isn't just a
  one-time offline script — it can run incrementally as new documents arrive.

---

## Possible next steps

- Swap ChromaDB for **Azure AI Search** for a fully Azure-native production stack
- Add **hybrid search** (semantic + keyword/BM25) for exact-term queries
- Add a **re-ranking** step (e.g. Cohere rerank) before generation
- Add **evaluation** (retrieval precision/recall on a small labeled test set)
- Deploy backend to **Azure App Service** and frontend to **Azure Static Web Apps**

---

## License

MIT — feel free to fork and adapt.
