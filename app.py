# app.py
import streamlit as st
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import numpy as np
import os

st.set_page_config(page_title="PDF RAG Q&A", layout="centered")
st.title("📄 Local RAG — PDF Q&A (Streamlit)")

# -------- Extract text page by page --------
@st.cache_data
def pdf_to_pages(path):
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        txt = page.extract_text()
        if txt:
            pages.append(txt)
    return pages


# -------- Safe chunker (generator) --------
def chunk_text(text, chunk_size=500, overlap=100):
    if overlap >= chunk_size:
        overlap = chunk_size // 2  # prevent infinite loop

    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            yield chunk
        start += chunk_size - overlap


# -------- Load models --------
@st.cache_resource
def load_models():
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    generator = pipeline(
        task="text2text-generation",
        model="google/flan-t5-small",
        device=-1,  # CPU; change to 0 if GPU
    )
    return embed_model, generator


def compute_embeddings(embed_model, texts):
    return embed_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def cosine_similarity(a, b):
    a_norm = a / np.linalg.norm(a)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (b_norm @ a_norm)


# -------- Streamlit UI --------
uploaded = st.file_uploader("Upload a PDF file", type=["pdf"])
if not uploaded:
    st.info("Upload a PDF to start. Example: lecture notes, resume, or user manual.")
    st.stop()

temp_path = "uploaded.pdf"
with open(temp_path, "wb") as f:
    f.write(uploaded.getbuffer())

st.info("Extracting text from PDF...")
pages = pdf_to_pages(temp_path)
if not pages:
    st.error("No extractable text found in PDF.")
    st.stop()

st.success("✅ Text extracted. Loading models...")
embed_model, generator = load_models()

chunk_size = st.sidebar.slider("Chunk size (chars)", 300, 1200, 500, step=100)
overlap = st.sidebar.slider("Chunk overlap (chars)", 0, 400, 100, step=50)

# Build chunks page by page (memory safe)
chunks = []
for p in pages:
    chunks.extend(list(chunk_text(p, chunk_size=chunk_size, overlap=overlap)))

if not chunks:
    st.error("No chunks produced. Try smaller chunk size.")
    st.stop()

with st.spinner("Computing embeddings..."):
    embeddings = compute_embeddings(embed_model, chunks)

st.write(f"Document split into **{len(chunks)}** chunks.")

query = st.text_input("Ask a question about the PDF:")
top_k = st.sidebar.slider("Top K retrieved chunks", 1, 8, 4)

if query:
    with st.spinner("Retrieving relevant chunks..."):
        q_emb = embed_model.encode([query], convert_to_numpy=True)[0]
        sims = cosine_similarity(q_emb, embeddings)
        top_idx = np.argsort(-sims)[:top_k]
        retrieved_chunks = [chunks[i] for i in top_idx]
        retrieved_sims = [float(sims[i]) for i in top_idx]

    context = "\n\n###\n\n".join(retrieved_chunks)
    prompt = (
        "Use ONLY the context below to answer the question. "
        "If the answer is not in the context, say 'I don't know.'\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer concisely:"
    )

    st.write("### Retrieved (top chunks)")
    for i, (c, s) in enumerate(zip(retrieved_chunks, retrieved_sims)):
        st.markdown(f"**Chunk {i+1}** — score: `{s:.4f}`")
        st.write(c[:400] + ("..." if len(c) > 400 else ""))

    with st.spinner("Generating answer (FLAN-T5-small)..."):
        out = generator(prompt, max_length=256, do_sample=False)
        answer = out[0].get("generated_text") or out[0].get("text") or str(out[0])

    st.write("### Answer")
    st.write(answer)

try:
    os.remove(temp_path)
except Exception:
    pass
