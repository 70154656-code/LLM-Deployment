import os
import argparse
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer


def load_pdf_chunks(pdf_path: str, max_pages: int = 5, chunk_size: int = 800, overlap: int = 120):
    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    limit = total_pages if max_pages <= 0 else min(max_pages, total_pages)

    chunks = []
    for page_idx in range(limit):
        text = (reader.pages[page_idx].extract_text() or "").strip()
        if not text:
            continue
        cleaned = " ".join(text.split())
        start = 0
        chunk_num = 0
        while start < len(cleaned):
            end = min(start + chunk_size, len(cleaned))
            chunk_text = cleaned[start:end].strip()
            if chunk_text:
                chunks.append({
                    "id": f"page_{page_idx + 1}_chunk_{chunk_num}",
                    "text": chunk_text,
                    "metadata": {
                        "source": os.path.basename(pdf_path),
                        "page": page_idx + 1,
                        "chunk": chunk_num,
                    },
                })
                chunk_num += 1
            if end == len(cleaned):
                break
            start = max(0, end - overlap)
    return chunks


def get_chroma_collection(collection_name: str = "realestate_docs"):
    chroma_host = os.getenv("CHROMA_HOST", "")
    chroma_port = int(os.getenv("CHROMA_PORT", "8000"))
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

    if chroma_host:
        client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
    else:
        client = chromadb.PersistentClient(path=persist_dir)

    return client.get_or_create_collection(name=collection_name)


def ingest_pdf(pdf_path: str, collection_name: str = "realestate_docs", embed_model_name: str = "all-MiniLM-L6-v2", max_pages: int = 5):
    chunks = load_pdf_chunks(pdf_path=pdf_path, max_pages=max_pages)
    if not chunks:
        raise ValueError(f"No text extracted from {pdf_path}")

    embedder = SentenceTransformer(embed_model_name)
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=False).tolist()

    collection = get_chroma_collection(collection_name=collection_name)
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[c["metadata"] for c in chunks],
    )
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest real estate PDF into ChromaDB")
    parser.add_argument("--pdf", default=os.getenv("PDF_PATH", "data/realestate.pdf"))
    parser.add_argument("--collection", default=os.getenv("CHROMA_COLLECTION", "realestate_docs"))
    parser.add_argument("--embed-model", default=os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"))
    parser.add_argument("--max-pages", type=int, default=int(os.getenv("MAX_PAGES", "5")))
    args = parser.parse_args()

    count = ingest_pdf(
        pdf_path=args.pdf,
        collection_name=args.collection,
        embed_model_name=args.embed_model,
        max_pages=args.max_pages,
    )
    print(f"Ingested {count} chunks from {args.pdf} into collection '{args.collection}'.")
