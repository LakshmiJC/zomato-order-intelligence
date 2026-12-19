# Part D – Task 1: Prompt-engineered ticket triage

- Tickets in source dataset: 600
- Evaluation sample: 100, selected with pandas sample(random_state=42)
- Backend: model (see partd_triage_backend.txt)
- Few-shot examples: six, one per category; examples are disjoint from evaluation text.

## Prompt comparison

| prompt    |   accuracy |   invalid_output_rate |   macro_precision |   macro_recall |   macro_f1 |   wrong_item_precision |   wrong_item_recall |   food_quality_precision |   food_quality_recall |   account_precision |   account_recall |   refund_precision |   refund_recall |   payment_failure_precision |   payment_failure_recall |   delivery_delay_precision |   delivery_delay_recall |
|:----------|-----------:|----------------------:|------------------:|---------------:|-----------:|-----------------------:|--------------------:|-------------------------:|----------------------:|--------------------:|-----------------:|-------------------:|----------------:|----------------------------:|-------------------------:|---------------------------:|------------------------:|
| zero_shot |       0.45 |                     0 |          0.658832 |       0.467097 |   0.432107 |               0.230769 |            1        |                        0 |              0        |                   1 |         0.142857 |                  1 |          0.625  |                    0.722222 |                 0.722222 |                   1        |                  0.3125 |
| few_shot  |       0.86 |                     0 |          0.886885 |       0.845536 |   0.845761 |               0.823529 |            0.933333 |                        1 |              0.952381 |                   1 |         0.5      |                  1 |          0.8125 |                    0.72     |                 1        |                   0.777778 |                  0.875  |

## Few-shot effect

On the identical 100-ticket evaluation sample, few-shot accuracy changed by +0.4100 compared with zero-shot. The invalid-output rate changed by +0.0000. Few-shot examples therefore improved accuracy on this sample. This is a single seeded sample, so the result should not be interpreted as proof of general performance.

## Per-class precision and recall

| prompt    |   wrong_item_precision |   wrong_item_recall |   food_quality_precision |   food_quality_recall |   account_precision |   account_recall |   refund_precision |   refund_recall |   payment_failure_precision |   payment_failure_recall |   delivery_delay_precision |   delivery_delay_recall |
|:----------|-----------------------:|--------------------:|-------------------------:|----------------------:|--------------------:|-----------------:|-------------------:|----------------:|----------------------------:|-------------------------:|---------------------------:|------------------------:|
| zero_shot |               0.230769 |            1        |                        0 |              0        |                   1 |         0.142857 |                  1 |          0.625  |                    0.722222 |                 0.722222 |                   1        |                  0.3125 |
| few_shot  |               0.823529 |            0.933333 |                        1 |              0.952381 |                   1 |         0.5      |                  1 |          0.8125 |                    0.72     |                 1        |                   0.777778 |                  0.875  |

## Confusion matrices

CSV files contain the required 6x6 confusion matrices. Invalid outputs are counted separately in invalid_output_rate.

## Data separation checks

- Evaluation ticket texts: 74 distinct.
- Few-shot example texts: 6 distinct.
- Evaluation/example text intersection: 0.
- Remaining unused distinct ticket texts per category: {"wrong_item": 18, "food_quality": 14, "account": 20, "refund": 15, "payment_failure": 15, "delivery_delay": 17}
