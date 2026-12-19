"""Part D, Task 1: prompt-engineered ticket triage.

Runs a deterministic local Qwen model on CPU by default. If model download/loading
fails, it uses an explicitly reported deterministic keyword stub so the evaluation
pipeline remains reproducible and can be completed offline.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "tickets.csv"
PROMPT_DIR = ROOT / "prompts"
REPORT_DIR = ROOT / "reports"
CATEGORIES = [
    "wrong_item", "food_quality", "account",
    "refund", "payment_failure", "delivery_delay",
]
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
RANDOM_STATE = 42
N_EVAL = 100
MAX_NEW_TOKENS = 48


def read_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def parse_category(raw_output: str) -> str | None:
    """Accept only JSON containing exactly one valid category key/value."""
    text = raw_output.strip()
    # Handle a model that wraps otherwise valid JSON in a Markdown code fence.
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I)
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        # Recover a JSON object if the model emitted a short preamble.
        match = re.search(r"\{.*?\}", text, flags=re.S)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict) or set(obj.keys()) != {"category"}:
        return None
    value = obj.get("category")
    return value if isinstance(value, str) and value in CATEGORIES else None


def keyword_stub(ticket_text: str) -> str:
    """Transparent deterministic fallback; returns the same JSON contract."""
    t = ticket_text.lower()
    rules = [
        ("wrong_item", ["wrong item", "missing item", "received", "instead of", "incorrect item", "items missing"]),
        ("food_quality", ["spoiled", "stale", "cold", "undercooked", "rotten", "quality", "smell", "hair in"]),
        ("account", ["login", "log in", "password", "account", "sign in", "profile", "otp"]),
        ("refund", ["refund", "money back", "refunded", "reversal"]),
        ("payment_failure", ["payment", "upi", "debited", "charged twice", "transaction", "card declined"]),
        ("delivery_delay", ["late", "delay", "delayed", "rider", "delivery partner", "not arrived", "tracking"]),
    ]
    scores = {label: sum(phrase in t for phrase in phrases) for label, phrases in rules}
    # Stable category-order tie break.
    best = max(CATEGORIES, key=lambda label: scores.get(label, 0))
    return json.dumps({"category": best})


def load_local_model():
    """Load a small local instruction model on CPU; no remote API is used."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to("cpu")
    model.eval()
    return tokenizer, model, torch


def classify_ticket(text: str, prompt: str, backend: dict) -> tuple[str | None, str]:
    """Generate one classification with greedy decoding and validate its JSON."""
    if backend["kind"] == "stub":
        raw = keyword_stub(text)
    else:
        tokenizer = backend["tokenizer"]
        model = backend["model"]
        torch = backend["torch"]
        filled_prompt = prompt.replace("{{ticket_text}}", str(text))
        messages = [
            {"role": "system", "content": "Follow the classification instructions exactly."},
            {"role": "user", "content": filled_prompt},
        ]
        # Transformers 5.x returns a BatchEncoding when return_dict=True.
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cpu")
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
        raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return parse_category(raw), raw


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    zero_prompt = read_prompt(PROMPT_DIR / "triage_zero_shot.txt")
    few_prompt = read_prompt(PROMPT_DIR / "triage_few_shot.txt")
    tickets = pd.read_csv(DATA_PATH)
    required = {"ticket_id", "text", "category"}
    if not required.issubset(tickets.columns):
        raise ValueError(f"tickets.csv must contain columns {sorted(required)}")
    if tickets[list(required)].isna().any().any():
        raise ValueError("Ticket dataset contains missing required values.")
    if not set(tickets["category"].unique()).issubset(CATEGORIES):
        raise ValueError("Unexpected category label found in tickets.csv.")

    # Exact evaluation sample required by the assignment.
    evaluation = tickets.sample( N_EVAL, random_state=RANDOM_STATE).copy()
    evaluation_texts = set(evaluation["text"].astype(str))

    # The six examples are hand-written examples, one for each label. The
    # assertions ensure none of their ticket strings overlap evaluation texts.
    examples = [
        ("wrong_item", "I ordered two paneer wraps but received only one and the other item is missing."),
        ("food_quality", "The biryani smelled sour and the rice seemed spoiled when it arrived."),
        ("account", "I cannot sign in because the app keeps rejecting my password."),
        ("refund", "The restaurant cancelled my order but the refund has still not reached my bank."),
        ("payment_failure", "My UPI transaction failed, but the amount was debited from my account."),
        ("delivery_delay", "The delivery partner has not arrived and the order is much later than the promised time."),
    ]
    example_texts = {text for _, text in examples}
    assert len(examples) == 6 and {label for label, _ in examples} == set(CATEGORIES)
    assert evaluation_texts.isdisjoint(example_texts), "Few-shot example overlaps evaluation ticket text."

    # Verify at least 11 distinct non-evaluation ticket texts remain per class.
    unused = tickets.loc[~tickets["text"].astype(str).isin(evaluation_texts)].copy()
    unused = unused.loc[~unused["text"].astype(str).isin(example_texts)]
    remaining_counts = unused.groupby("category")["text"].nunique().reindex(CATEGORIES, fill_value=0)
    assert (remaining_counts >= 11).all(), (
        "Fewer than 11 distinct unused ticket texts remain for at least one class: "
        + remaining_counts.to_dict().__str__()
    )

    # Use the same examples in the persisted prompt file and in this evaluation.
    few_prompt_text = few_prompt
    # Assert the persisted few-shot prompt contains all six example ticket strings.
    for _, example_text in examples:
        assert example_text in few_prompt_text, f"Few-shot prompt is missing example: {example_text}"

    backend = {"kind": "model"}
    try:
        print(f"Loading local model {MODEL_NAME} on CPU ...")
        tokenizer, model, torch = load_local_model()
        backend.update(tokenizer=tokenizer, model=model, torch=torch)
        print("Backend: local Qwen model (CPU, greedy decoding)")
    except Exception as exc:
        print("WARNING: Local model could not be loaded; switching to deterministic keyword stub.")
        print(f"Model loading error: {type(exc).__name__}: {exc}")
        backend = {"kind": "stub"}
    (REPORT_DIR / "partd_triage_backend.txt").write_text(
        f"Backend used: {backend['kind']}\nModel requested: {MODEL_NAME}\n",
        encoding="utf-8",
    )

    all_rows = []
    metric_rows = []
    for prompt_name, prompt in [("zero_shot", zero_prompt), ("few_shot", few_prompt)]:
        print(f"Evaluating {prompt_name} on the same {len(evaluation)} tickets ...")
        predictions, raw_outputs, invalid_flags = [], [], []
        for row in evaluation.itertuples(index=False):
            pred, raw = classify_ticket(str(row.text), prompt, backend)
            predictions.append(pred if pred is not None else "__INVALID__")
            raw_outputs.append(raw)
            invalid_flags.append(pred is None)

        y_true = evaluation["category"].astype(str).tolist()
        y_pred = predictions
        accuracy = accuracy_score(y_true, y_pred)
        invalid_rate = float(np.mean(invalid_flags))
        report = classification_report(
            y_true, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=CATEGORIES + ["__INVALID__"])
        metric_rows.append({
            "prompt": prompt_name,
            "accuracy": accuracy,
            "invalid_output_rate": invalid_rate,
            "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"],
            "macro_f1": report["macro avg"]["f1-score"],
        })
        for label in CATEGORIES:
            metric_rows[-1][f"{label}_precision"] = report[label]["precision"]
            metric_rows[-1][f"{label}_recall"] = report[label]["recall"]
        for i, (_, row) in enumerate(evaluation.iterrows()):
            all_rows.append({
                "prompt": prompt_name,
                "ticket_id": row["ticket_id"],
                "text": row["text"],
                "actual_category": row["category"],
                "predicted_category": predictions[i],
                "raw_output": raw_outputs[i],
                "invalid_output": invalid_flags[i],
            })
        pd.DataFrame(cm, index=CATEGORIES + ["__INVALID__"],
                     columns=CATEGORIES + ["__INVALID__"]).to_csv(
            REPORT_DIR / f"partd_triage_{prompt_name}_confusion_matrix.csv",
            index_label="actual\predicted",
        )
        print(f"{prompt_name}: accuracy={accuracy:.4f}, invalid rate={invalid_rate:.4f}")

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(REPORT_DIR / "partd_triage_metrics.csv", index=False)
    pd.DataFrame(all_rows).to_csv(REPORT_DIR / "partd_triage_predictions.csv", index=False)

    z = metrics.set_index("prompt")
    acc_delta = z.loc["few_shot", "accuracy"] - z.loc["zero_shot", "accuracy"]
    invalid_delta = z.loc["few_shot", "invalid_output_rate"] - z.loc["zero_shot", "invalid_output_rate"]
    paragraph = (
        f"On the identical 100-ticket evaluation sample, few-shot accuracy changed by "
        f"{acc_delta:+.4f} compared with zero-shot. The invalid-output rate changed by "
        f"{invalid_delta:+.4f}. Few-shot examples therefore "
        f"{'improved' if acc_delta > 0 else 'reduced' if acc_delta < 0 else 'did not change'} "
        f"accuracy on this sample. This is a single seeded sample, so the result should "
        f"not be interpreted as proof of general performance."
    )
    report_text = [
        "# Part D – Task 1: Prompt-engineered ticket triage",
        "",
        f"- Tickets in source dataset: {len(tickets)}",
        f"- Evaluation sample: {N_EVAL}, selected with pandas sample(random_state={RANDOM_STATE})",
        f"- Backend: {backend['kind']} (see partd_triage_backend.txt)",
        f"- Few-shot examples: six, one per category; examples are disjoint from evaluation text.",
        "",
        "## Prompt comparison",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Few-shot effect",
        "",
        paragraph,
        "",
        "## Per-class precision and recall",
        "",
        metrics[["prompt"] + [f"{c}_{m}" for c in CATEGORIES for m in ("precision", "recall")]].to_markdown(index=False),
        "",
        "## Confusion matrices",
        "",
        "CSV files contain the 6-class confusion matrices plus an __INVALID__ output column/row.",
        "",
        "## Data separation checks",
        "",
        f"- Evaluation ticket texts: {len(evaluation_texts)} distinct.",
        f"- Few-shot example texts: {len(example_texts)} distinct.",
        "- Evaluation/example text intersection: 0.",
        "- Remaining unused distinct ticket texts per category: " + json.dumps(remaining_counts.to_dict()),
        "",
    ]
    (REPORT_DIR / "partd_ticket_triage.md").write_text("\n".join(report_text), encoding="utf-8")
    print("\n" + paragraph)
    print("\nSaved Part D Task 1 outputs under reports/.")


if __name__ == "__main__":
    main()
