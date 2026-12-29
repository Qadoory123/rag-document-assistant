"""Regenerate data/embeddings.npz from the corpus.

Chunk embeddings are precomputed once and shipped with the repo so the
free hosting instance only encodes questions. Run this after changing
the corpus or chunking:

    python -m src.build_embeddings

Needs onnxruntime and tokenizers (in requirements.txt). The quantised
MiniLM model downloads to the local cache on first use.
"""

from __future__ import annotations

import numpy as np

from .chunker import chunk_corpus
from .engine import DEFAULT_DATA_DIR
from .index import EMBEDDINGS_PATH, OnnxMiniLm
from .loader import load_corpus


def main() -> None:
    chunks = chunk_corpus(load_corpus(DEFAULT_DATA_DIR))
    encoder = OnnxMiniLm(chunks, load_embeddings=False)
    if encoder._session is None:
        raise RuntimeError("could not load the MiniLM ONNX model")
    embeddings = []
    batch = 16
    for start in range(0, len(chunks), batch):
        texts = [c.text for c in chunks[start : start + batch]]
        embeddings.append(encoder.encode(texts))
        print(f"{min(start + batch, len(chunks))}/{len(chunks)}")
    matrix = np.vstack(embeddings).astype(np.float16)
    np.savez_compressed(
        EMBEDDINGS_PATH,
        embeddings=matrix,
        chunk_ids=np.array([c.chunk_id for c in chunks]),
    )
    print(f"Wrote {EMBEDDINGS_PATH} with shape {matrix.shape}")


if __name__ == "__main__":
    main()
