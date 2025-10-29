# query_vectors.py
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import numpy as np

VECTOR_DB_DIR = "vector_db"
COLLECTION_NAME = "transcripts"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 4

def main():
    client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)

    # load local model to embed the user query
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    while True:
        query = input("\nEnter question (or 'exit'): ").strip()
        if not query or query.lower() == "exit":
            break

        q_emb = model.encode([query])[0].tolist()
        results = collection.query(query_embeddings=[q_emb], n_results=TOP_K, include=["documents", "metadatas", "distances"])

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        print(f"\nTop {TOP_K} results:")
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
            print(f"\n[{i}] source: {meta.get('source')} chunk: {meta.get('chunk_index')} dist={dist:.4f}\n{doc[:400]}...")

if __name__ == "__main__":
    main()
