# embed_transcripts.py
import os
from sentence_transformers import SentenceTransformer
from typing import List
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

# ---------- Config ----------
TRANSCRIPTS_DIR = "transcripts"
VECTOR_DB_DIR = "vector_db"          # will be created
COLLECTION_NAME = "transcripts"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 800                     # characters per chunk
CHUNK_OVERLAP = 100                  # characters overlap between chunks

# ---------- Helpers ----------
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
    return chunks

# ---------- Main ----------
def main():
    # Load embedding model (sentence-transformers uses torch)
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print("Loaded embedding model:", EMBEDDING_MODEL_NAME)

    # Chroma persistent client
    client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    # Process each transcript
    total_chunks = 0
    for fname in sorted(os.listdir(TRANSCRIPTS_DIR)):
        if not fname.lower().endswith(".txt"):
            continue
        path = os.path.join(TRANSCRIPTS_DIR, fname)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if not text:
            continue

        chunks = chunk_text(text)
        embeddings = model.encode(chunks, show_progress_bar=True)

        # build ids and metadata
        ids = []
        metadatas = []
        docs = []
        base_id = os.path.splitext(fname)[0]
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            cid = f"{base_id}__{i}"
            ids.append(cid)
            docs.append(chunk)
            metadatas.append({"source": fname, "chunk_index": i})

        # Add to collection (store documents and embeddings)
        collection.add(documents=docs, ids=ids, metadatas=metadatas, embeddings=embeddings.tolist())
        print(f"Stored {len(chunks)} chunks from {fname}")
        total_chunks += len(chunks)

    print(f"\n Done. Total chunks stored: {total_chunks}")
    print(f"Chroma DB persisted at: {VECTOR_DB_DIR}")

if __name__ == "__main__":
    main()
