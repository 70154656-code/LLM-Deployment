import os
import time
import requests
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from prometheus_client import Counter, Histogram
from ingest import get_chroma_collection


QUERY_COUNTER = Counter("llm_rag_queries_total", "Total RAG queries processed")
REFUSAL_COUNTER = Counter("llm_rag_refusals_total", "Total queries refused due to missing context")
ERROR_COUNTER = Counter("llm_rag_errors_total", "Total errors during retrieval or generation")
RETRIEVAL_LATENCY = Histogram("llm_rag_retrieval_seconds", "ChromaDB retrieval latency in seconds")
GENERATION_LATENCY = Histogram("llm_rag_generation_seconds", "Qwen 1.5B generation latency in seconds")


class RealEstateRAGPipeline:
    def __init__(
        self,
        collection_name: str = None,
        embed_model_name: str = None,
        llm_model_name: str = None,
        mlflow_serve_url: str = None,
    ):
        self.collection_name = collection_name or os.getenv("CHROMA_COLLECTION", "realestate_docs")
        self.embed_model_name = embed_model_name or os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
        self.llm_model_name = llm_model_name or os.getenv("LLM_MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
        self.mlflow_serve_url = mlflow_serve_url if mlflow_serve_url is not None else os.getenv("MLFLOW_SERVE_URL", "")

        self.embedder = SentenceTransformer(self.embed_model_name)
        self.collection = get_chroma_collection(collection_name=self.collection_name)

        self._tokenizer = None
        self._model = None
        if not self.mlflow_serve_url:
            self._load_local_qwen()

    def _load_local_qwen(self):
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(self.llm_model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.llm_model_name, torch_dtype=dtype)
        if torch.cuda.is_available():
            self._model = self._model.to("cuda")
        self._model.eval()

    def retrieve(self, question: str, top_k: int = 4):
        start = time.time()
        query_embedding = self.embedder.encode([question], show_progress_bar=False).tolist()
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        RETRIEVAL_LATENCY.observe(time.time() - start)

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        retrieved = []
        for doc, meta, dist in zip(docs, metas, distances):
            retrieved.append({
                "text": doc,
                "source": meta.get("source", "realestate.pdf"),
                "page": meta.get("page", "?"),
                "distance": dist,
            })
        return retrieved

    def _build_prompt(self, question: str, retrieved_chunks: list) -> str:
        context_blocks = []
        for item in retrieved_chunks:
            context_blocks.append(f"[{item['source']} - Page {item['page']}]: {item['text']}")
        context_str = "\n\n".join(context_blocks)

        return (
            "You are a legal/real estate document assistant. Answer ONLY using the provided PDF context.\n"
            "Rules:\n"
            "1. If the context does not contain enough information to answer accurately, respond strictly with:\n"
            "   'Refusal: The provided real estate PDF does not contain sufficient information to answer this question.'\n"
            "2. When you answer, include exact PDF page citations such as (Page X).\n"
            "3. Do not invent facts outside the context.\n\n"
            f"Context:\n{context_str}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

    def _generate_via_mlflow(self, prompt: str) -> str:
        payload = {
            "inputs": [prompt],
            "params": {"max_new_tokens": 256, "temperature": 0.1},
        }
        resp = requests.post(self.mlflow_serve_url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and "predictions" in data:
            pred = data["predictions"][0]
            return pred if isinstance(pred, str) else str(pred)
        return str(data)

    def _generate_via_hf(self, prompt: str) -> str:
        inputs = self._tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.1,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        prompt_len = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][prompt_len:]
        return self._tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    def answer(self, question: str, top_k: int = 4):
        QUERY_COUNTER.inc()
        try:
            retrieved = self.retrieve(question=question, top_k=top_k)
            if not retrieved:
                REFUSAL_COUNTER.inc()
                return {
                    "answer": "Refusal: No relevant real estate PDF chunks were found.",
                    "citations": [],
                    "sources": [],
                }

            prompt = self._build_prompt(question=question, retrieved_chunks=retrieved)
            gen_start = time.time()
            if self.mlflow_serve_url:
                raw_answer = self._generate_via_mlflow(prompt)
            else:
                raw_answer = self._generate_via_hf(prompt)
            GENERATION_LATENCY.observe(time.time() - gen_start)

            is_refusal = raw_answer.lower().startswith("refusal:")
            if is_refusal:
                REFUSAL_COUNTER.inc()

            citations = sorted({f"{item['source']} (Page {item['page']})" for item in retrieved})
            return {
                "answer": raw_answer,
                "citations": [] if is_refusal else citations,
                "sources": retrieved,
            }
        except Exception as exc:
            ERROR_COUNTER.inc()
            raise exc
