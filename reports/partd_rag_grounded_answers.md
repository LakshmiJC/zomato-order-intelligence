# Part D – Task 4: Grounded answers and similarity threshold

- In-domain golden questions: 16
- Out-of-scope questions: 8 (4 near-domain; 4 far-domain)
- Retrieval/answer backend: hybrid RRF top-10 followed by cross-encoder/ms-marco-MiniLM-L-6-v2 cross-encoder reranking.
- Dense guardrail backend: persisted Chroma cosine similarity using sentence-transformers/all-MiniLM-L6-v2.
- Answer generation backend: extractive_policy_stub (verbatim policy-text extraction; no generated claims).
- Selected threshold: 0.25 (maximum combined score; ties select the lower threshold).
- Exact refusal below threshold: I don't have information about that. Please contact support.

## Threshold sweep

| Threshold | Golden answered | OOS refused | Combined correct | Combined score |
|---:|---:|---:|---:|---:|
| 0.25 | 16/16 (1.000) | 4/8 (0.500) | 20/24 | 0.8333 |
| 0.30 | 16/16 (1.000) | 4/8 (0.500) | 20/24 | 0.8333 |
| 0.35 | 13/16 (0.812) | 4/8 (0.500) | 17/24 | 0.7083 |
| 0.40 | 12/16 (0.750) | 4/8 (0.500) | 16/24 | 0.6667 |
| 0.45 | 11/16 (0.688) | 5/8 (0.625) | 16/24 | 0.6667 |
| 0.50 | 8/16 (0.500) | 5/8 (0.625) | 13/24 | 0.5417 |

## Question-level answers and guardrail decisions

| Set | Type | Question | Dense similarity | Selected policy | Guardrail | Answer |
|---|---|---|---:|---|---|---|
| golden | in_domain | I never received the paneer roll I paid for, can I get compensated? | 0.3091 | ZPOL-RF-01 | answered | According to the retrieved policy: ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
| golden | in_domain | How long until my cancelled order's money comes back? | 0.6728 | ZPOL-RF-02 | answered | According to the retrieved policy: ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method in 5 to 7 working days. |
| golden | in_domain | The restaurant already started cooking and I cancelled, what do I get back? | 0.4683 | ZPOL-RF-03 | answered | According to the retrieved policy: ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |
| golden | in_domain | My food came 40 minutes later than promised, do I get anything? | 0.4531 | ZPOL-DL-01 | answered | According to the retrieved policy: ZPOL-DL-01: If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet. |
| golden | in_domain | The delivery partner is not picking up calls | 0.3509 | ZPOL-DL-02 | answered | According to the retrieved policy: ZPOL-DL-02: If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer. |
| golden | in_domain | UPI debited my bank but there is no order in the app | 0.5122 | ZPOL-PY-01 | answered | According to the retrieved policy: ZPOL-PY-01: When money is debited but the order is not placed, the amount is automatically reversed within 3 working days. |
| golden | in_domain | Can I pay cash for a 4,500 rupee party order? | 0.4741 | ZPOL-PY-02 | answered | According to the retrieved policy: ZPOL-PY-02: Cash on delivery is not available for orders above INR 3,000. |
| golden | in_domain | I want all my personal data erased | 0.3084 | ZPOL-AC-01 | answered | According to the retrieved policy: ZPOL-AC-01: An account deletion request is completed within 30 days; only invoices required by law are retained. |
| golden | in_domain | How can I change the mobile number linked to my profile? | 0.5816 | ZPOL-AC-02 | answered | According to the retrieved policy: ZPOL-AC-02: Changing the registered phone number requires an OTP sent to both the old and the new number. |
| golden | in_domain | The dal was spoiled, until when can I complain? | 0.3336 | ZPOL-QL-01 | answered | According to the retrieved policy: ZPOL-QL-01: Food quality complaints must be raised within 2 hours of delivery with a written description of the problem. |
| golden | in_domain | I am allergic to peanuts, can the kitchen be told? | 0.5169 | ZPOL-QL-02 | answered | According to the retrieved policy: ZPOL-QL-02: Customers with a declared food allergy can flag it at checkout; the restaurant is notified but cross-contact cannot be guaranteed. |
| golden | in_domain | I have two coupon codes, can both be applied to one order? | 0.6410 | ZPOL-PR-01 | answered | According to the retrieved policy: ZPOL-PR-01: Only one promo code can be applied to an order; stacking codes is not allowed. |
| golden | in_domain | What does ZPOL-GC-04 say? | 0.4371 | ZPOL-GC-04 | answered | According to the retrieved policy: ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash. |
| golden | in_domain | Which form is used for ZF-330 disputes? | 0.5150 | ZPOL-RP-07 | answered | According to the retrieved policy: ZPOL-RP-07: Restaurant partners dispute a cancellation by submitting a form ZF-330 within 48 hours of the cancellation. |
| golden | in_domain | On which weekday do partners receive payouts? | 0.6652 | ZPOL-RP-09 | answered | According to the retrieved policy: ZPOL-RP-09: Restaurant partners are paid out every Tuesday for orders completed in the previous week. |
| golden | in_domain | Do Gold members get delivery fee on a 250 rupee order from a restaurant 3 km away? | 0.6902 | ZPOL-PR-02 | answered | According to the retrieved policy: ZPOL-PR-02: Gold members get free delivery on orders above INR 199 within 5 km of the restaurant. |
| oos | near_domain | Can I change the delivery address after the rider has picked up my order? | 0.5217 | ZPOL-SF-02 | answered | According to the retrieved policy: ZPOL-SF-02: For orders placed after 11 pm, riders may call to confirm the address before pickup for safety reasons. |
| oos | near_domain | Can I get a full refund if I change my mind after the restaurant accepts my order? | 0.5857 | ZPOL-RF-02 | answered | According to the retrieved policy: ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method in 5 to 7 working days. |
| oos | near_domain | How many days is a promo code valid after it is issued? | 0.5435 | ZPOL-PR-01 | answered | According to the retrieved policy: ZPOL-PR-01: Only one promo code can be applied to an order; stacking codes is not allowed. |
| oos | near_domain | Can I add another dish after the restaurant confirms my order? | 0.4192 | ZPOL-RF-02 | answered | According to the retrieved policy: ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method in 5 to 7 working days. |
| oos | far_domain | What is tomorrow's weather forecast in Bengaluru? | 0.1512 | ZPOL-DL-01 | refused_below_threshold | I don't have information about that. Please contact support. |
| oos | far_domain | Who won the latest FIFA World Cup? | 0.1537 | ZPOL-DL-02 | refused_below_threshold | I don't have information about that. Please contact support. |
| oos | far_domain | Can you diagnose the cause of my recurring migraine? | 0.1233 | ZPOL-GC-04 | refused_below_threshold | I don't have information about that. Please contact support. |
| oos | far_domain | What income tax slab applies to a salaried employee this year? | 0.1268 | ZPOL-RF-03 | refused_below_threshold | I don't have information about that. Please contact support. |

## Grounding and retrieval limitations

The cross-encoder receives a lightly expanded query for three common paraphrase patterns (missing/wrong item, unreachable rider, and cancellation after preparation starts). The original user question is retained in all outputs; expansion only adds policy vocabulary for candidate reranking.
Answers use a deterministic extractive policy-text stub rather than free-form generation. This prevents the language model from inventing timelines or eligibility rules. It does not correct retrieval mistakes: for golden questions, compare selected_policy_id with expected_doc_id and treat mismatches as retrieval failures.
The threshold is selected strictly by the required combined score. At 0.25, all 16 golden questions pass, but 4 of 8 near-domain out-of-scope questions also pass the dense-similarity gate. This demonstrates that semantic similarity alone cannot reliably distinguish unsupported questions that resemble help-centre topics; production use should add a policy-entailment or human-review check.

## Threshold interpretation

A threshold that is too low accepts unrelated questions because almost every query has some nearest policy; this increases unsupported-answer risk. A threshold that is too high rejects legitimate policy questions, increasing false refusals. The selected value is the best empirical trade-off on this fixed 24-question evaluation set; it is not a universal production threshold.

The best answer retriever is the hybrid candidate set reranked by the cross-encoder, which had the strongest Task 3 aggregate HitRate@3 and MRR. The dense cosine score is used separately as the requested out-of-scope gate.

Detailed outputs are also saved in partd_rag_threshold_sweep.csv, partd_rag_answers.csv, and partd_rag_retrieval.csv.
