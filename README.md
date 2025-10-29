RAG-BASED AI (Retrieval-Augmented Generation)
📘 Overview

This project implements a Retrieval-Augmented Generation (RAG) pipeline — a modern AI architecture that combines information retrieval and large language models (LLMs) to deliver accurate, context-aware responses.

The system extracts knowledge from videos or other data sources, converts them into embeddings (vectors), and enables intelligent querying using vector search and LLMs.

Project Workflow
🔹 Step 1: Convert Video → Audio

Extracts audio from a given video file (e.g., .mp4) using libraries like moviepy.
File: video_to_audio.py

🔹 Step 2: Convert Audio → Text

Uses Whisper (OpenAI Speech-to-Text model) or any ASR (Automatic Speech Recognition) model to transcribe the audio into text.
File: audio_to_text.py

Step 3: Convert Text → Vector (Embedding Generation)

Converts text chunks into numerical vectors using SentenceTransformer (all-MiniLM-L6-v2).
These embeddings help in efficient semantic search.


File: text_to_vector.py

🔹 Step 4: Convert Query → Vector

User queries are also embedded into vectors for similarity search.
File: query_to_vector.py

Step 5: RAG Setup

The core logic retrieves the most relevant text chunks from the vector database (FAISS or similar) and combines them with the user query before sending it to an LLM.
File: rag_pipeline.py

🔹 Step 6: Generate Final Response (LLM Output)

The model generates accurate and context-aware answers using retrieved context.
File: get_response.py

Folder Structure

RAG-BASED AI/
│
├── video_to_audio.py
├── audio_to_text.py
├── text_to_vector.py
├── query_to_vector.py
├── rag_pipeline.py
├── get_response.py
├── requirements.txt
└── README.md


run commands with file names
python video_to_audio.py
python audio_to_text.py
python text_to_vector.py
python embed_transcripts.py
python rag_pipeline.py
python get_response.py


Key Technologies Used


Python 3.10+


MoviePy – For video to audio conversion


Whisper / SpeechRecognition – For audio to text


Sentence Transformers (all-MiniLM-L6-v2) – For embeddings


FAISS / Chroma / LangChain – For vector database and retrieval


OpenAI / HuggingFace Models – For generating final answers



💡 Example Use Case


Upload a lecture video → Automatically extract audio → Transcribe into text


Embed the transcript → Ask any question about the video


Get an accurate, context-aware response instantly powered by LLM



🚀 Future Enhancements


Add web interface using Streamlit / Gradio


Support multi-video knowledge base


Use local open-source LLMs (Llama, Mistral, etc.)


Improve retrieval accuracy with hybrid search (keywords + embeddings)



🧑‍💻 Author
Amit Sharma


🎓 B.Tech CSE  Student


💼 Data Science & Frontend Development Enthusiast


📫 LinkedIn | GitHub









