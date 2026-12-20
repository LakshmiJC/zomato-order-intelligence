# Part E — Architecture decisions and risk register

## Decision records

### ADR-01 — Reuse the Part B models through a shared feature transformer
- **Context:** Training and API serving must apply identical feature engineering; duplicating transformations risks parity failures.
- **Decision:** Add src.serving_features.build_features as the first step in both saved pipelines, preserving the original preprocessing and estimator steps. Verify predictions against the original Part B pipelines before saving.
- **Consequence:** API requests can contain raw order fields and the feature logic is version-controlled. Model artifacts must be loaded only with the matching trusted source module and compatible Python/scikit-learn environment.

### ADR-02 — Use local hybrid retrieval and guards
- **Context:** The project must be reproducible without paid API credentials or network model calls while improving policy retrieval beyond keyword overlap.
- **Decision:** Reuse Part D input/output guards. Retrieve from the locally persisted Chroma index using all-MiniLM-L6-v2 dense embeddings, combine dense results with BM25 using reciprocal-rank fusion (RRF), and rerank candidates with the local CrossEncoder. Apply the configured out-of-scope similarity gate and cite the selected policy source.
- **Consequence:** Retrieval is reproducible and does not require paid inference APIs. It adds local model dependencies and startup cost; relevance remains limited by the small synthetic policy corpus and must be evaluated with the golden set. Unsupported questions route to human support.

### ADR-03 — Treat cancellation scores as triage, not automated decisions
- **Context:** The positive class is rare and false negatives and false positives have different assumed costs.
- **Decision:** Use the Part B OOF-selected threshold and expose probability/flag to an operations workflow with human oversight.
- **Consequence:** More cancellation cases can be surfaced, but precision is modest and flagged orders require careful, non-punitive handling.

### ADR-04 — Keep prediction logs free of raw payloads and identifiers
- **Context:** Operational observability must not unnecessarily duplicate personal or order data.
- **Decision:** Log endpoint, UTC timestamp, model version, prediction/confidence, latency, error and cancellation flag only.
- **Consequence:** Lower privacy exposure; debugging an individual request requires a separate access-controlled trace mechanism rather than raw payload logging.

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Feature drift or serving/training skew | Medium | High | Shared pipeline transformer, parity tests, PSI/KS monitoring and release gates |
| False-positive cancellation flags | High | Medium | Human review, neutral confirmation, monitor precision and segment metrics |
| Poor ETA for missing distance | Medium | Medium | Track missingness and error by segment; request better input data |
| Prompt injection or unsafe support output | Medium | High | Input guard, harmful-content routing, output sanitisation and human handoff |
| Personal data in logs | Low | High | No raw request body or IDs; log file excluded from version control |
| Synthetic-data to production gap | High | High | Treat metrics as proof-of-concept only; validate on governed real data before deployment |
| Model artifact/runtime incompatibility | Medium | High | Pin runtime dependencies and run API parity tests in deployment image |
