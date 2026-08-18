"""
Splits long documents into overlapping chunks before embedding.

Why chunk at all?
- Embedding a whole 10-page doc as ONE vector dilutes its meaning.
- Small, focused chunks retrieve more precisely for a given question.

Why overlap?
- Without overlap, a sentence that spans a chunk boundary gets cut in half,
  and neither chunk carries the full meaning. Overlap keeps a bit of the
  previous chunk's tail at the start of the next chunk.
"""
import tiktoken

_encoder = tiktoken.get_encoding("cl100k_base")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """
    Token-based sliding window chunking.

    chunk_size and overlap are measured in TOKENS, not characters, because
    that's what the embedding model actually consumes. This gives more
    predictable chunk sizes than a raw character count.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    tokens = _encoder.encode(text)
    chunks = []
    start = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_str = _encoder.decode(chunk_tokens).strip()
        if chunk_str:
            chunks.append(chunk_str)
        if end == len(tokens):
            break
        start = end - overlap  # step forward, but re-include the overlap window

    return chunks
