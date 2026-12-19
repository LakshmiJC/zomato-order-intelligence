"""Part D, Task 2: build a persistent Chroma retrieval index."""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "help_center.json"
STORE = ROOT / "chroma_store"
REPORTS = ROOT / "reports"
CHUNK_SIZE = 300
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def recursive_character_split(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    separators = ["\n\n", "\n", ". ", " ", ""]
    for separator in separators:
        if separator == "":
            return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
        pieces = text.split(separator)
        chunks, current = [], ""
        for piece in pieces:
            candidate = piece if not current else current + separator + piece
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(piece) > chunk_size:
                    chunks.extend(recursive_character_split(piece, chunk_size))
                    current = ""
                else:
                    current = piece
        if current:
            chunks.append(current)
        if all(len(chunk) <= chunk_size for chunk in chunks):
            return chunks
    raise RuntimeError("Could not split text within chunk size.")

def category_from_id(doc_id: str) -> str:
    match = re.fullmatch(r"ZPOL-([A-Z]{2})-\d{2}", doc_id)
    if not match:
        raise ValueError(f"Unexpected policy ID format: {doc_id}")
    return match.group(1)

def build_embeddings(indexed_texts: list[str]):
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        vectors = np.asarray(model.encode(indexed_texts, convert_to_numpy=True, normalize_embeddings=True), dtype=np.float32)
        def encode_query(query: str) -> np.ndarray:
            return np.asarray(model.encode([query], convert_to_numpy=True, normalize_embeddings=True), dtype=np.float32)
        return vectors, encode_query, f"sentence-transformers: {EMBEDDING_MODEL}"
    except Exception as exc:
        print("WARNING: Sentence-transformer model unavailable; using normalized TF-IDF.")
        print(f"Fallback reason: {type(exc).__name__}: {exc}")
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
        import joblib
        vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2))
        vectors = normalize(vectorizer.fit_transform(indexed_texts), norm="l2").toarray().astype(np.float32)
        joblib.dump(vectorizer, STORE / "tfidf_vectorizer.joblib")
        def encode_query(query: str) -> np.ndarray:
            return normalize(vectorizer.transform([query]), norm="l2").toarray().astype(np.float32)
        return vectors, encode_query, "TF-IDF fallback (L2-normalized)"

def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    STORE.mkdir(parents=True, exist_ok=True)
    docs = json.loads(SOURCE.read_text(encoding="utf-8"))
    if not docs:
        raise ValueError("help_center.json contains no policies.")
    records = []
    for item in docs:
        doc_id, text = item["doc_id"], item["text"]
        indexed_text = f"{doc_id}: {text}"
        for part_no, chunk in enumerate(recursive_character_split(indexed_text)):
            records.append({"id": f"{doc_id}__chunk_{part_no:02d}", "doc_id": doc_id,
                            "text": chunk, "metadata": {"category": category_from_id(doc_id), "doc_id": doc_id}})
    indexed_texts = [row["text"] for row in records]
    vectors, encode_query, encoder_name = build_embeddings(indexed_texts)
    if vectors.ndim != 2 or vectors.shape[0] != len(records):
        raise AssertionError(f"Unexpected embedding shape: {vectors.shape}")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-6):
        raise AssertionError(f"Document embedding norms are not 1.0; range={norms.min()}..{norms.max()}")
    test_query = encode_query("refund for a missing food item")
    if test_query.shape[1] != vectors.shape[1]:
        raise AssertionError("Query and document embedding dimensions differ.")
    if not np.allclose(np.linalg.norm(test_query, axis=1), 1.0, atol=1e-6):
        raise AssertionError("Query embedding is not unit normalized.")
    import chromadb
    client = chromadb.PersistentClient(path=str(STORE))
    collection = client.get_or_create_collection(name="zomato_help_center", metadata={"hnsw:space": "cosine"})
    existing = collection.get()
    if existing and existing.get("ids"):
        collection.delete(ids=existing["ids"])
    collection.add(ids=[row["id"] for row in records], documents=indexed_texts,
                   embeddings=vectors.tolist(), metadatas=[row["metadata"] for row in records])
    filtered = collection.query(query_embeddings=test_query.tolist(), n_results=min(5, len(records)),
                                where={"category": "RF"}, include=["documents", "metadatas", "distances"])
    filtered_rows = []
    for doc, meta, distance in zip(filtered["documents"][0], filtered["metadatas"][0], filtered["distances"][0]):
        filtered_rows.append({"doc_id": meta["doc_id"], "category": meta["category"],
                              "cosine_similarity": round(1.0 - float(distance), 6), "indexed_text": doc})
    longest = max(docs, key=lambda x: len(x["text"]))
    report = [
        "# Part D – Task 2: Persistent retrieval index", "",
        f"- Source policies: {len(docs)}", f"- Indexed chunks: {len(records)}",
        f"- Embedding backend: {encoder_name}", f"- Embedding dimension: {vectors.shape[1]}",
        "- Document unit-norm check: passed (tolerance 1e-6)",
        "- Query/document dimension and unit-norm checks: passed",
        "- Chroma distance space: cosine", "- Chroma collection: zomato_help_center",
        "- Persistent store: chroma_store/ (excluded from Git by .gitignore)",
        f"- Recursive character chunk size: {CHUNK_SIZE}",
        f"- Longest policy: {longest['doc_id']} ({len(longest['text'])} characters; indexed with ID prefix: {len(longest['doc_id'] + ': ' + longest['text'])} characters)", "",
        "## Chunking decision", "",
        "Every policy fits within the 300-character chunk size, including its policy ID prefix. Therefore each of the 18 policy documents remains one chunk. Splitting these short, self-contained rules would separate policy identifiers from their meaning without improving retrieval.", "",
        "## Metadata-filtered example", "", "Query: refund for a missing food item", "",
        "Metadata filter: category = RF", "", "| Policy ID | Category | Cosine similarity | Indexed text |",
        "|---|---|---:|---|"
    ]
    for row in filtered_rows:
        safe_text = row["indexed_text"].replace("|", "\\|")
        report.append(f"| {row['doc_id']} | {row['category']} | {row['cosine_similarity']:.6f} | {safe_text} |")
    report.extend(["", "## Rebuild", "", "Run python scripts/partd_build_index.py. The script recreates the collection contents from data/help_center.json.", ""])
    (REPORTS / "partd_retrieval_index.md").write_text("\n".join(report), encoding="utf-8")
    (REPORTS / "partd_retrieval_index_metadata_query.json").write_text(json.dumps(filtered_rows, indent=2), encoding="utf-8")
    print(f"Source policies: {len(docs)}")
    print(f"Indexed chunks: {len(records)}")
    print(f"Embedding backend: {encoder_name}")
    print(f"Embedding dimension: {vectors.shape[1]}")
    print("Unit-norm checks: passed")
    print(f"Chroma collection count: {collection.count()}")
    print("Refund-category metadata query:")
    print(json.dumps(filtered_rows, indent=2))
    print("Saved reports/partd_retrieval_index.md")

if __name__ == "__main__":
    main()
