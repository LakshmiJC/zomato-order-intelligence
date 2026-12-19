# Part D – Task 2: Persistent retrieval index

- Source policies: 18
- Indexed chunks: 18
- Embedding backend: sentence-transformers: sentence-transformers/all-MiniLM-L6-v2
- Embedding dimension: 384
- Document unit-norm check: passed (tolerance 1e-6)
- Query/document dimension and unit-norm checks: passed
- Chroma distance space: cosine
- Chroma collection: zomato_help_center
- Persistent store: chroma_store/ (excluded from Git by .gitignore)
- Recursive character chunk size: 300
- Longest policy: ZPOL-QL-02 (130 characters; indexed with ID prefix: 142 characters)

## Chunking decision

Every policy fits within the 300-character chunk size, including its policy ID prefix. Therefore each of the 18 policy documents remains one chunk. Splitting these short, self-contained rules would separate policy identifiers from their meaning without improving retrieval.

## Metadata-filtered example

Query: refund for a missing food item

Metadata filter: category = RF

| Policy ID | Category | Cosine similarity | Indexed text |
|---|---|---:|---|
| ZPOL-RF-03 | RF | 0.558002 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |
| ZPOL-RF-01 | RF | 0.502443 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
| ZPOL-RF-02 | RF | 0.463465 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method in 5 to 7 working days. |

## Rebuild

Run python scripts/partd_build_index.py. The script recreates the collection contents from data/help_center.json.
