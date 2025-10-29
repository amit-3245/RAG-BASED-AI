# rag_chat.py
import os
import chromadb
from sentence_transformers import SentenceTransformer
import textwrap

# ---- CONFIG ----
VECTOR_DB_DIR = "vector_db"
COLLECTION_NAME = "transcripts"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K = 4

# Choose generator: "openai" or "hf_local"
GENERATOR = "openai"   # change to "hf_local" if you want local generation

# If using OpenAI:
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # set it in your environment variables

# If using local HF model (optional; not recommended for heavy use on CPU)
HF_LOCAL_MODEL = "gpt2"   # example small model; for meaningful answers use a larger model (needs GPU)
# -----------------

def retrieve(query):
    client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
    coll = client.get_collection(name=COLLECTION_NAME)
    model = SentenceTransformer(EMBED_MODEL)
    q_emb = model.encode([query])[0].tolist()
    res = coll.query(query_embeddings=[q_emb], n_results=TOP_K, include=["documents", "metadatas", "distances"])
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    return docs, metas

def make_prompt(query, docs):
    # build a prompt combining retrieved docs and the query
    prompt = "You are a helpful assistant. Use the following extracted transcript passages to answer the question as accurately as possible.\n\n"
    for i, d in enumerate(docs, start=1):
        prompt += f"[PASSAGE {i}]\n{d}\n\n"
    prompt += f"Question: {query}\n\nAnswer (be concise, and cite passages by index if needed):"
    return prompt

# ---------------- OpenAI generator ----------------
def generate_openai(prompt: str, max_tokens=300, temperature=0.2):
    try:
        import openai
    except Exception as e:
        raise RuntimeError("OpenAI package not installed. pip install openai") from e
    if OPENAI_API_KEY is None:
        raise RuntimeError("Set OPENAI_API_KEY environment variable (export OPENAI_API_KEY=...)")
    openai.api_key = OPENAI_API_KEY
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini" if False else "gpt-4o-mini" ,  # replace with whichever model you have access to; you can use "gpt-4o-mini" or "gpt-4o" or "gpt-4" etc.
        messages=[
            {"role":"system","content":"You are a helpful assistant that answers using the provided passages."},
            {"role":"user","content": prompt}
        ],
        temperature=0.2,
        max_tokens=max_tokens
    )
    # get assistant response
    return resp["choices"][0]["message"]["content"].strip()

# ---------------- HuggingFace local generator (optional) ----------------
def generate_hf_local(prompt: str, max_length=200):
    from transformers import pipeline, set_seed
    gen = pipeline("text-generation", model=HF_LOCAL_MODEL, device=-1)  # device=-1 forces CPU
    out = gen(prompt, max_length=max_length, do_sample=False)[0]["generated_text"]
    return out

# ---------------- Main chat function ----------------
def chat():
    print("RAG chat (type 'exit' to quit).")
    while True:
        query = input("\nYour question: ").strip()
        if query.lower() in ("exit","quit"):
            break

        docs, metas = retrieve(query)
        prompt = make_prompt(query, docs)
        print("\n--- Retrieved passages ---")
        for i,(d,m) in enumerate(zip(docs, metas), start=1):
            print(f"[{i}] {m.get('source')} (chunk {m.get('chunk_index')}) -> {d[:200].replace('\\n',' ')}...")

        print("\n--- Generating answer ---")
        try:
            if GENERATOR == "openai":
                answer = generate_openai(prompt)
            else:
                answer = generate_hf_local(prompt)
        except Exception as e:
            print("Generation error:", e)
            return

        print("\n=== Answer ===")
        print(textwrap.fill(answer, 100))
        print("\n=== End ===")

if __name__ == "__main__":
    chat()
