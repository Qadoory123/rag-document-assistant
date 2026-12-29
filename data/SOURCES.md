# Corpus sources and licences

The knowledge base is three public domain books. They are downloaded by the
setup script into `data/raw/` (gitignored) and are not committed to this repo.

| Book | Author | Year | Source | Licence |
| --- | --- | --- | --- | --- |
| Alice's Adventures in Wonderland | Lewis Carroll | 1865 | https://www.gutenberg.org/ebooks/11 | Public domain in the USA |
| The Time Machine | H. G. Wells | 1895 | https://www.gutenberg.org/ebooks/35 | Public domain in the USA |
| Frankenstein | Mary Shelley | 1818 | https://www.gutenberg.org/ebooks/84 | Public domain in the USA |

Notes:

- Project Gutenberg lists these eBooks as not restricted by copyright in the
  United States. The underlying book texts are public domain there; the
  Project Gutenberg name and licence header are separate. The loader strips
  the header and footer, and this repo does not redistribute the files, so
  neither issue applies to the code or the demo. Short quoted passages appear
  as citations in answers, which is the point of the assistant.
- Copyright status can differ outside the USA. All three authors died more
  than 70 years ago (Carroll 1898, Wells 1946, Shelley 1851), so the texts are
  out of copyright in life-plus-70 countries as well.
- Plain text download URLs follow the standard Project Gutenberg pattern,
  for example `https://www.gutenberg.org/files/11/11-0.txt`. The setup script
  records the exact URL it fetched for each book.

## Models and libraries

- Retrieval combines scikit-learn TF-IDF (BSD-3-Clause), a BM25
  implementation in this repo, and MiniLM embeddings.
- Dense retrieval uses `sentence-transformers/all-MiniLM-L6-v2`
  (Apache 2.0, 384-dimension embeddings). The quantised ONNX model
  (about 23 MB) downloads from Hugging Face on first use into a local
  cache. Precomputed chunk embeddings are stored in
  `data/embeddings.npz` (about 0.7 MB). If the model cannot load,
  retrieval falls back to TF-IDF plus BM25.
- The optional phrased-answer layer calls Groq only when a visitor
  supplies their own API key for that request. No key is stored in
  this repo or in the hosting environment.
