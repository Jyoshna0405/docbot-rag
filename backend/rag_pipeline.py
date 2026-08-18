"""
Step B of RAG — runs live, on every user question.

    question -> embed -> retrieve top-k chunks -> build prompt -> LLM -> answer
"""
import chromadb

import config
from ingest import embed_texts, get_chroma_collection

SYSTEM_PROMPT = """You are DocBot, a helpful assistant that answers questions \
using ONLY the provided context below. 

Rules:
- If the answer isn't in the context, say "I don't have that information in \
the documents provided" — do not guess or use outside knowledge.
- Keep answers concise and direct.
- When useful, mention which source document the info came from.
"""


def retrieve(question: str, top_k: int = None) -> list[dict]:
    """
    Embeds the question and finds the most semantically similar chunks
    previously stored by ingest.py.
    """
    top_k = top_k or config.TOP_K
    azure_client = config.get_azure_client()
    collection = get_chroma_collection()

    question_embedding = embed_texts(azure_client, [question])[0]

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
    )

    chunks = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, distances):
        chunks.append({"text": doc, "source": meta.get("source", "unknown"), "distance": dist})
    return chunks


def build_prompt(question: str, chunks: list[dict]) -> str:
    context_block = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )
    return f"""Context:
{context_block}

Question: {question}

Answer:"""


def generate_answer(question: str, top_k: int = None) -> dict:
    """
    Full live pipeline: retrieve relevant chunks, then ask the LLM to
    answer grounded strictly in that context.

    Returns the answer plus the sources used, so the UI can show citations.
    """
    chunks = retrieve(question, top_k)

    if not chunks:
        return {
            "answer": "I don't have any documents ingested yet. Run ingest.py first.",
            "sources": [],
        }

    azure_client = config.get_azure_client()
    prompt = build_prompt(question, chunks)

    response = azure_client.chat.completions.create(
        model=config.AZURE_CHAT_DEPLOYMENT,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,  # low temperature = more grounded, less "creative" answers
    )

    answer = response.choices[0].message.content
    sources = sorted({c["source"] for c in chunks})

    return {"answer": answer, "sources": sources}
