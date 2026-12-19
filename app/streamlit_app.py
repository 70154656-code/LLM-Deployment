import os
import streamlit as st
from prometheus_client import start_http_server
from rag_pipeline import RealEstateRAGPipeline


st.set_page_config(page_title="Real Estate LLM Assistant", layout="wide")


_METRICS_STARTED = False

def init_metrics_server():
    global _METRICS_STARTED
    metrics_port = int(os.getenv("METRICS_PORT", "8002"))
    if _METRICS_STARTED:
        return metrics_port
    try:
        start_http_server(metrics_port)
        _METRICS_STARTED = True
    except OSError as exc:
        print(f"[metrics] failed to bind port {metrics_port}: {exc}", flush=True)
    return metrics_port


@st.cache_resource
def get_pipeline():
    return RealEstateRAGPipeline()


init_metrics_server()

st.title("Real Estate Document Q&A (Qwen 1.5B + ChromaDB)")
st.caption("Ask questions grounded in realestate.pdf. Out-of-scope questions will be refused.")

with st.sidebar:
    st.header("Retrieval Settings")
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=4)
    st.text(f"Collection: {os.getenv('CHROMA_COLLECTION', 'realestate_docs')}")
    st.text(f"LLM Model: {os.getenv('LLM_MODEL_NAME', 'Qwen/Qwen2.5-1.5B-Instruct')}")
    if os.getenv("MLFLOW_SERVE_URL"):
        st.text(f"Serving: {os.getenv('MLFLOW_SERVE_URL')}")
    else:
        st.text("Serving: Local Hugging Face")

question = st.text_input("Enter your real estate question:", placeholder="e.g., What is the punishment for illegal possession?")

if st.button("Ask Question") and question.strip():
    with st.spinner("Retrieving PDF context and generating answer..."):
        pipeline = get_pipeline()
        result = pipeline.answer(question=question.strip(), top_k=top_k)

    st.subheader("Response")
    st.write(result["answer"])

    if result["citations"]:
        st.subheader("PDF Citations")
        for cite in result["citations"]:
            st.markdown(f"- {cite}")

    with st.expander("Retrieved PDF Context Chunks"):
        for idx, chunk in enumerate(result["sources"], start=1):
            st.markdown(f"**Chunk {idx}** — `{chunk['source']}`, **Page {chunk['page']}**")
            st.write(chunk["text"])
