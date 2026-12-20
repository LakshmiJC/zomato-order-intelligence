# Part D — Support assistant: consolidated evidence

## Scope

Part D implements a policy-grounded support assistant with ticket triage, policy retrieval, answer evaluation, input and output guardrails, harmful-content routing, and API integration. The policy corpus contains 18 synthetic help-centre policies and the golden evaluation set contains 16 questions.

## Ticket triage

Ticket triage experiments and their backend details are recorded in:
- `partd_ticket_triage.md`
- `partd_triage_metrics.csv`
- `partd_triage_predictions.csv`
- `partd_triage_few_shot_confusion_matrix.csv`
- `partd_triage_zero_shot_confusion_matrix.csv`

The CSV evidence preserves per-ticket predictions and the confusion matrices for the evaluated approaches. See the task report for the selected backend and class-level results.

## Policy retrieval and indexing

The persistent retrieval index uses Sentence Transformers `all-MiniLM-L6-v2`, 384-dimensional normalized embeddings, cosine distance, and Chroma. The 18 short policies are each stored as one chunk. The persistent `chroma_store/` directory is generated locally and excluded from Git; recreate it with:

```bash
python scripts/partd_build_index.py
```

Retrieval was compared on 16 golden questions:
| Retriever | HitRate@3 | MRR |
|---|---:|---:|
| Dense cosine | 0.8125 | 0.8089 |
| BM25 | 0.7500 | 0.6398 |
| Hybrid reciprocal-rank fusion | 0.7500 | 0.7235 |
| Hybrid plus cross-encoder reranking | **0.8750** | **0.8631** |

The cross-encoder reranker gave the strongest aggregate retrieval result. The evaluation also documents query-level failures, including the unreachable-delivery-partner query, for which the expected policy did not reach the top three. These limitations are retained rather than hidden.

Detailed evidence: `partd_retrieval_index.md`, `partd_retrieval_evaluation.md`, `partd_retrieval_metrics.csv`, `partd_retrieval_ranks.csv`, and `partd_rag_retrieval.csv`.

## Grounded answers and evaluation

Sixteen golden questions were evaluated using an offline deterministic rule-based judge. Mean scores were 5.00/5 for accuracy, groundedness, relevance, tone, and safety. Eight answers also received manual rubric grades; the manual-vs-judge accuracy mean absolute difference was 0.000 points.

These scores are reproducible rubric checks, not independent human or language-model evaluation. The judge's limitations and per-question results are documented in `partd_evaluation.md`, with raw score evidence in `partd_judge_scores.csv`, `partd_judge_mean_scores.csv`, and `partd_manual_grades.csv`.

## Guardrails and privacy

- Prompt-injection screening combines Level 1 phrase/pattern checks and a deterministic Level 2 semantic-intent heuristic. On the documented ten attack prompts and ten benign prompts, combined precision was 1.00 and recall was 0.90, with zero false positives and one missed attack.
- Harmful-content routing blocks violence, hate, and targeted harassment requests; provides a supportive response for self-harm language; and allows angry but non-abusive service complaints.
- Output sanitization masks email addresses, Indian mobile numbers, and card-like numbers, and removes non-allow-listed links.
- Level 2 is a transparent heuristic demonstration, not a trained or certified security classifier. Novel or obfuscated attacks may evade it.

Detailed evidence: `partd_guardrails.md`, `partd_input_guard_tests.csv`, `partd_output_guard_tests.csv`, and `partd_harmful_content_policy_tests.csv`.

## API integration and verification

The FastAPI support route performs prompt-injection and harmful-content checks before retrieval. For ordinary support queries, it uses a dense Chroma similarity score as an out-of-scope gate, then combines dense and BM25 top-10 candidates with reciprocal-rank fusion and cross-encoder reranking. Answers cite the selected policy ID. Queries below the configured dense-similarity threshold are refused with a safe contact-support response.

The API acceptance script checks:
- service root, health, and info endpoints;
- five-row ETA and cancellation prediction parity against offline pipelines;
- invalid input rejection (HTTP 422);
- support retrieval response structure and prompt-injection refusal;
- metrics endpoint.

Latest recorded run: all API acceptance checks passed. Five-row ETA maximum API/offline difference was 0; cancellation maximum difference was 2.77555756156e-17. Support retrieval and prompt-injection refusal passed the acceptance assertions.

Run the API checks from the repository root:

```bash
python tests/api_checks.py
```

The acceptance test confirms the support route returns a structured retrieval response and blocks the tested injection prompt; it does not establish perfect relevance for every possible natural-language support query.

## Reproduction

From the repository root, install the project requirements, build the local Chroma index, then run the Part D task scripts and API acceptance checks:

```bash
python scripts/partd_build_index.py
python tests/api_checks.py
```

The task-specific reports and CSV/JSON outputs under `reports/` retain the detailed experiment evidence. The Chroma database is regenerated locally and is not committed.

## Limitations

All project data and policy examples are synthetic. Retrieval quality is bounded by a small 18-policy corpus and a 16-question golden set. The offline judge and Level 2 guardrail are deterministic heuristics. A passing API smoke test does not imply production-grade retrieval relevance, security, or safety certification.
