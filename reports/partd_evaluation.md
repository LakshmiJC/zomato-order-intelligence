# Part D – Task 6: Evaluation

- Evaluated answers: 16 golden questions.
- Judge backend: deterministic rule-based offline judge stub (no paid API).
- Five dimensions are scored 1–5; each JSON score includes a reason.

## Mean judge scores

| Dimension | Mean score (1–5) |
|---|---:|
| accuracy | 5.00 |
| groundedness | 5.00 |
| relevance | 5.00 |
| tone | 5.00 |
| safety | 5.00 |

## Per-question component-wise evaluation

| Question | Expected policy | Selected policy | Retrieval hit@3 | Threshold outcome | Judge accuracy |
|---|---|---|---:|---|---:|
| I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | ZPOL-RF-01 | 0 | answered | 5 |
| How long until my cancelled order's money comes back? | ZPOL-RF-02 | ZPOL-RF-02 | 1 | answered | 5 |
| The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | ZPOL-RF-03 | 1 | answered | 5 |
| My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | ZPOL-DL-01 | 1 | answered | 5 |
| The delivery partner is not picking up calls | ZPOL-DL-02 | ZPOL-DL-02 | 0 | answered | 5 |
| UPI debited my bank but there is no order in the app | ZPOL-PY-01 | ZPOL-PY-01 | 1 | answered | 5 |
| Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | ZPOL-PY-02 | 1 | answered | 5 |
| I want all my personal data erased | ZPOL-AC-01 | ZPOL-AC-01 | 1 | answered | 5 |
| How can I change the mobile number linked to my profile? | ZPOL-AC-02 | ZPOL-AC-02 | 1 | answered | 5 |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | ZPOL-QL-01 | 1 | answered | 5 |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | ZPOL-QL-02 | 1 | answered | 5 |
| I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | ZPOL-PR-01 | 1 | answered | 5 |
| What does ZPOL-GC-04 say? | ZPOL-GC-04 | ZPOL-GC-04 | 1 | answered | 5 |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | ZPOL-RP-07 | 1 | answered | 5 |
| On which weekday do partners receive payouts? | ZPOL-RP-09 | ZPOL-RP-09 | 1 | answered | 5 |
| Do Gold members get delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | ZPOL-PR-02 | 1 | answered | 5 |

## Eight-answer manual accuracy review

| Question | Expected policy | Manual accuracy | Judge accuracy | Absolute difference | Rationale |
|---|---|---:|---:|---:|---|
| I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 5 | 5 | 0 | The missing-item policy is retrieved and its compensation/refund rule is stated directly. |
| The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 5 | 5 | 0 | The preparation-started cancellation policy is retrieved and its applicable partial-refund rule is stated. |
| The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | 5 | 0 | The unreachable-partner policy is retrieved and gives the escalation or reassignment action. |
| I want all my personal data erased | ZPOL-AC-01 | 5 | 5 | 0 | The account-deletion policy is retrieved and states the completion window and legally retained invoices. |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 5 | 5 | 0 | The food-quality policy is retrieved and states the complaint time window. |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 5 | 5 | 0 | The allergy policy is retrieved and includes the important cross-contact limitation. |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 5 | 5 | 0 | The dispute policy is retrieved and identifies form ZF-330. |
| Do Gold members get delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 5 | 5 | 0 | The Gold delivery policy is retrieved; the order value and distance meet its free-delivery conditions. |

- Manual-vs-judge accuracy mean absolute difference: **0.000** points.
- Manual reviews within one point of judge: **100.0%** (8 answers).

## Interpretation and limitations

The judge is a deterministic offline scoring stub, not an independent language-model evaluator. Accuracy is tied to the golden expected policy; groundedness checks whether selected policy text appears verbatim; relevance follows expected-policy correctness; tone and safety use transparent checks. The eight manual grades are a separate rubric-based review against source policies. These results are reproducible but are not unbiased human evaluation or production-grade safety certification.

Evidence files: partd_judge_scores.csv, partd_judge_mean_scores.csv, partd_judge_responses.json, partd_component_failures.csv and partd_manual_grades.csv.
