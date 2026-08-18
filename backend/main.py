"""
FastAPI server for DocBot.

Endpoints:
    GET  /health          -> simple health check
    POST /chat            -> ask a question, get a RAG-grounded answer
    POST /upload           -> upload a new .pdf/.txt/.md file and ingest it live

Run:
    uvicorn main:app --reload --port 8000
"""
import os
import shutil
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config
from ingest import ingest_directory
from rag_pipeline import generate_answer

app = FastAPI(title="DocBot RAG API")

# Allow the local React dev server to call this API.
# In production, replace "*" with your actual frontend domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")
    try:
        result = generate_answer(req.question)
        return ChatResponse(**result)
    except RuntimeError as e:
        # Typically a missing-credentials error from config.get_azure_client()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    """
    Accepts a single file, saves it to a temp dir, and runs it through
    the ingestion pipeline immediately (chunk -> embed -> store in Chroma).
    """
    if not file.filename.lower().endswith((".pdf", ".txt", ".md")):
        raise HTTPException(status_code=400, detail="Only .pdf, .txt, .md files are supported")

    with tempfile.TemporaryDirectory() as tmp_dir:
        dest_path = os.path.join(tmp_dir, file.filename)
        with open(dest_path, "wb") as out_file:
            shutil.copyfileobj(file.file, out_file)
        ingest_directory(tmp_dir)

    return {"status": "ingested", "filename": file.filename}
