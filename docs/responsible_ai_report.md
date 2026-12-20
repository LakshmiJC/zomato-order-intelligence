# Part E — Responsible AI evidence

Chosen cancellation threshold: **0.10**, selected using Part B training out-of-fold cost sweep.

## City-level fairness metrics

| city      |   n |   positives |   selection_rate |      tpr |      fpr |   precision |   selection_ratio_lowest_highest |   demographic_parity_difference |   equal_opportunity_difference | selection_ratio_below_0_80   |
|:----------|----:|------------:|-----------------:|---------:|---------:|------------:|---------------------------------:|--------------------------------:|-------------------------------:|:-----------------------------|
| Bengaluru | 484 |          37 |         0.206612 | 0.72973  | 0.163311 |    0.27     |                         0.732708 |                       0.0552256 |                       0.167702 | True                         |
| Delhi     | 456 |          23 |         0.153509 | 0.73913  | 0.122402 |    0.242857 |                         0.732708 |                       0.0552256 |                       0.167702 | True                         |
| Hyderabad | 444 |          28 |         0.153153 | 0.571429 | 0.125    |    0.235294 |                         0.732708 |                       0.0552256 |                       0.167702 | True                         |
| Mumbai    | 539 |          36 |         0.181818 | 0.638889 | 0.149105 |    0.234694 |                         0.732708 |                       0.0552256 |                       0.167702 | True                         |
| Pune      | 469 |          33 |         0.151386 | 0.575758 | 0.119266 |    0.267606 |                         0.732708 |                       0.0552256 |                       0.167702 | True                         |

- Demographic parity difference (max-min selection rate): **0.0552**.
- Equal opportunity difference (max-min TPR): **0.1677**.
- Selection ratio (lowest/highest city selection rate): **0.7327**; ratios below 0.80 are flagged for review.

These are synthetic city groups, not protected demographic classes. City sample sizes and positive counts are limited; TPR and precision are unstable where cancellation positives are few. A disparity is a diagnostic, not proof of unlawful discrimination. Mitigation: inspect data quality and segment error causes, collect more representative validation data, calibrate where justified, and use human review rather than city-specific automatic thresholds. This can reduce operational efficiency and increase review workload.

## Privacy inventory

| file              | column_or_key       | classification                                      | decision                                                          |
|:------------------|:--------------------|:----------------------------------------------------|:------------------------------------------------------------------|
| orders.csv        | order_id            | direct identifier                                   | exclude from serving logs; restrict access                        |
| orders.csv        | customer_id         | direct identifier                                   | exclude from serving logs; restrict access                        |
| orders.csv        | restaurant_id       | direct identifier                                   | exclude from serving logs; restrict access                        |
| orders.csv        | order_ts            | quasi-identifier                                    | minimise; generalise or redact where not needed                   |
| orders.csv        | city                | quasi-identifier                                    | minimise; generalise or redact where not needed                   |
| orders.csv        | items               | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| orders.csv        | order_value_inr     | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| orders.csv        | distance_km         | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| orders.csv        | prep_time_min       | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| orders.csv        | rider_load          | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| orders.csv        | weather             | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| orders.csv        | payment_mode        | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| orders.csv        | promo_used          | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| orders.csv        | delivery_time_min   | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| orders.csv        | cancelled           | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| orders.csv        | refund_issued       | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| customers.csv     | customer_id         | direct identifier                                   | exclude from serving logs; restrict access                        |
| customers.csv     | city                | quasi-identifier                                    | minimise; generalise or redact where not needed                   |
| customers.csv     | monthly_orders      | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| customers.csv     | avg_order_value_inr | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| customers.csv     | promo_share         | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| customers.csv     | late_night_share    | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| restaurants.csv   | restaurant_id       | direct identifier                                   | exclude from serving logs; restrict access                        |
| restaurants.csv   | cuisine             | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| restaurants.csv   | rating              | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| restaurants.csv   | avg_prep_min        | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| restaurants.csv   | price_tier          | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| interactions.csv  | user_id             | direct identifier                                   | exclude from serving logs; restrict access                        |
| interactions.csv  | restaurant_id       | direct identifier                                   | exclude from serving logs; restrict access                        |
| interactions.csv  | rating              | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| tickets.csv       | ticket_id           | direct identifier                                   | exclude from serving logs; restrict access                        |
| tickets.csv       | text                | potentially identifying free text                   | do not copy into prediction logs; redact before analytics         |
| tickets.csv       | category            | non-identifying feature/attribute                   | retain only for stated project purpose                            |
| anomaly_truth.csv | order_id            | direct identifier                                   | exclude from serving logs; restrict access                        |
| help_center.json  | doc_id              | non-identifying synthetic policy/evaluation content | retain; do not place user prompts or personal data in this corpus |
| help_center.json  | text                | non-identifying synthetic policy/evaluation content | retain; do not place user prompts or personal data in this corpus |
| golden_set.json   | expected_doc_id     | non-identifying synthetic policy/evaluation content | retain; do not place user prompts or personal data in this corpus |
| golden_set.json   | question            | non-identifying synthetic policy/evaluation content | retain; do not place user prompts or personal data in this corpus |

Direct identifiers identify a record/person; quasi-identifiers can identify someone when combined. Pseudonymisation replaces direct identifiers with controlled tokens but allows re-linkage using a separately protected key. Anonymisation irreversibly removes the ability to identify a person with reasonable means. Logs in this project contain no raw request body or customer/order identifier.

## Human oversight bands

| risk_band   | probability        | action                                                                     |
|:------------|:-------------------|:---------------------------------------------------------------------------|
| low         | below 0.08         | No action; continue normal fulfilment.                                     |
| medium      | 0.08 to below 0.20 | Proactive confirmation; do not cancel automatically.                       |
| high        | 0.20 or above      | Route to human support/operations for review; no automatic adverse action. |

The Part B threshold sweep reports a selected threshold of 0.10 and estimated cost per 1,000 orders; these are offline synthetic estimates, not guaranteed real-world costs. Risk bands are operational triage guidance, not automatic cancellation decisions.
