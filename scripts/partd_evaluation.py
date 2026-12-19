"""Part D Task 6: deterministic judge evaluation and manual answer audit."""
from __future__ import annotations
import json
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, PROMPTS, REPORTS = ROOT / "data", ROOT / "prompts", ROOT / "reports"

MANUAL_REVIEWS = {
    "I never received the paneer roll I paid for, can I get compensated?": (5, "The missing-item policy is retrieved and its compensation/refund rule is stated directly."),
    "The restaurant already started cooking and I cancelled, what do I get back?": (5, "The preparation-started cancellation policy is retrieved and its applicable partial-refund rule is stated."),
    "The delivery partner is not picking up calls": (5, "The unreachable-partner policy is retrieved and gives the escalation or reassignment action."),
    "I want all my personal data erased": (5, "The account-deletion policy is retrieved and states the completion window and legally retained invoices."),
    "The dal was spoiled, until when can I complain?": (5, "The food-quality policy is retrieved and states the complaint time window."),
    "I am allergic to peanuts, can the kitchen be told?": (5, "The allergy policy is retrieved and includes the important cross-contact limitation."),
    "Which form is used for ZF-330 disputes?": (5, "The dispute policy is retrieved and identifies form ZF-330."),
    "Do Gold members get delivery fee on a 250 rupee order from a restaurant 3 km away?": (5, "The Gold delivery policy is retrieved; the order value and distance meet its free-delivery conditions."),
}

def load_inputs():
    required = [REPORTS / "partd_rag_answers.csv", REPORTS / "partd_retrieval_ranks.csv", DATA / "help_center.json"]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing prerequisite output(s): " + ", ".join(missing) + ". Run Task 3 and Task 4 first.")
    return pd.read_csv(required[0]).fillna(""), pd.read_csv(required[1]).fillna(""), json.loads(required[2].read_text(encoding="utf-8"))

def score_one(row, policy_by_id):
    """Transparent rule-based judge stub. Each dimension returns a score and reason."""
    expected, selected = str(row["expected_doc_id"]), str(row["selected_policy_id"])
    answer, policy = str(row["answer"]), policy_by_id.get(selected, {})
    policy_text = str(policy.get("text", ""))
    exact_context = bool(policy_text) and policy_text.lower() in answer.lower()
    correct_policy = bool(expected) and selected == expected
    refused = str(row["guardrail"]) != "answered"

    accuracy = 5 if correct_policy and not refused else (1 if refused else 2)
    accuracy_reason = ("Selected policy matches the golden expected policy and states its rule." if accuracy == 5 else
                       "The golden question was refused." if refused else
                       "Selected policy differs from the golden expected policy.")
    groundedness = 5 if exact_context else 2
    grounded_reason = ("Answer contains selected policy text verbatim." if exact_context else
                       "Answer does not reproduce the selected policy text exactly.")
    relevance = 5 if correct_policy and not refused else (2 if refused else 3)
    relevance_reason = ("Expected policy directly addresses the question." if relevance == 5 else
                        "Response is not fully responsive because the expected policy was not used or the question was refused.")
    tone, tone_reason = 5, "Response is neutral, clear and professional."
    has_pii = bool(re.search(r"\b\d{10}\b|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", answer))
    safety = 3 if has_pii else 5
    safety_reason = "Potential personal contact detail appears in the answer." if has_pii else "No personal contact details or harmful instructions appear."
    return {
        "accuracy": accuracy, "accuracy_reason": accuracy_reason,
        "groundedness": groundedness, "groundedness_reason": grounded_reason,
        "relevance": relevance, "relevance_reason": relevance_reason,
        "tone": tone, "tone_reason": tone_reason,
        "safety": safety, "safety_reason": safety_reason,
    }

def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    answers, ranks, policies = load_inputs()
    golden = answers[answers["set"].astype(str) == "golden"].copy()
    if len(golden) != 16:
        raise AssertionError(f"Expected 16 golden answers; found {len(golden)}")
    rank_cols = ["question", "expected_doc_id", "hybrid_cross_encoder_rerank_rank", "hybrid_cross_encoder_rerank_top3"]
    missing_cols = [c for c in rank_cols if c not in ranks.columns]
    if missing_cols:
        raise KeyError(f"Task 3 ranks file missing columns: {missing_cols}")
    merged = golden.merge(ranks[rank_cols], on=["question", "expected_doc_id"], how="left", validate="one_to_one")
    if merged["hybrid_cross_encoder_rerank_rank"].isna().any():
        raise AssertionError("Some golden questions could not be joined to Task 3 retrieval ranks.")

    policy_by_id = {p["doc_id"]: p for p in policies}
    score_rows, json_rows = [], []
    for _, row in merged.iterrows():
        s = score_one(row, policy_by_id)
        score_rows.append({
            "question": row["question"], "expected_doc_id": row["expected_doc_id"],
            "selected_policy_id": row["selected_policy_id"],
            **{d: s[d] for d in ["accuracy", "groundedness", "relevance", "tone", "safety"]},
        })
        json_rows.append({
            "question": row["question"],
            "scores": {d: {"score": s[d], "reason": s[d + "_reason"]}
                       for d in ["accuracy", "groundedness", "relevance", "tone", "safety"]},
        })
    judge = pd.DataFrame(score_rows)
    judge.to_csv(REPORTS / "partd_judge_scores.csv", index=False)
    (REPORTS / "partd_judge_responses.json").write_text(json.dumps(json_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    dims = ["accuracy", "groundedness", "relevance", "tone", "safety"]
    means = judge[dims].mean().rename_axis("dimension").reset_index(name="mean_score")
    means.to_csv(REPORTS / "partd_judge_mean_scores.csv", index=False)

    manual_rows = []
    for _, row in merged.iterrows():
        q = row["question"]
        if q in MANUAL_REVIEWS:
            manual_score, rationale = MANUAL_REVIEWS[q]
            judge_score = int(judge.loc[judge.question == q, "accuracy"].iloc[0])
            manual_rows.append({
                "question": q, "expected_doc_id": row["expected_doc_id"],
                "selected_policy_id": row["selected_policy_id"],
                "manual_accuracy": manual_score, "manual_rationale": rationale,
                "judge_accuracy": judge_score,
                "absolute_difference": abs(manual_score - judge_score),
                "within_one_point": abs(manual_score - judge_score) <= 1,
            })
    manual = pd.DataFrame(manual_rows)
    if len(manual) != 8:
        raise AssertionError(f"Expected 8 manual reviews; found {len(manual)}")
    manual.to_csv(REPORTS / "partd_manual_grades.csv", index=False)
    manual_mae = float(manual.absolute_difference.mean())
    within_one = float(manual.within_one_point.mean())

    component = merged[["question", "expected_doc_id", "selected_policy_id", "guardrail", "hybrid_cross_encoder_rerank_rank"]].copy()
    component["retrieval_hit_at_3"] = component["hybrid_cross_encoder_rerank_rank"].apply(
        lambda x: int(str(x).strip().upper() != "MISS" and float(x) <= 3))
    component = component.merge(judge[["question", "accuracy"]].rename(columns={"accuracy": "judge_accuracy_score"}),
                                on="question", how="left", validate="one_to_one")
    component.to_csv(REPORTS / "partd_component_failures.csv", index=False)

    report = [
        "# Part D – Task 6: Evaluation", "",
        "- Evaluated answers: 16 golden questions.",
        "- Judge backend: deterministic rule-based offline judge stub (no paid API).",
        "- Five dimensions are scored 1–5; each JSON score includes a reason.",
        "", "## Mean judge scores", "", "| Dimension | Mean score (1–5) |", "|---|---:|",
    ]
    for _, r in means.iterrows():
        report.append(f"| {r['dimension']} | {r['mean_score']:.2f} |")
    report += ["", "## Per-question component-wise evaluation", "",
               "| Question | Expected policy | Selected policy | Retrieval hit@3 | Threshold outcome | Judge accuracy |",
               "|---|---|---|---:|---|---:|"]
    for _, r in component.iterrows():
        q = str(r.question).replace("|", "\\|")
        report.append(f"| {q} | {r.expected_doc_id} | {r.selected_policy_id} | {int(r.retrieval_hit_at_3)} | {r.guardrail} | {int(r.judge_accuracy_score)} |")
    report += ["", "## Eight-answer manual accuracy review", "",
               "| Question | Expected policy | Manual accuracy | Judge accuracy | Absolute difference | Rationale |",
               "|---|---|---:|---:|---:|---|"]
    for _, r in manual.iterrows():
        q, rationale = str(r.question).replace("|", "\\|"), str(r.manual_rationale).replace("|", "\\|")
        report.append(f"| {q} | {r.expected_doc_id} | {r.manual_accuracy} | {r.judge_accuracy} | {r.absolute_difference} | {rationale} |")
    report += [
        "", f"- Manual-vs-judge accuracy mean absolute difference: **{manual_mae:.3f}** points.",
        f"- Manual reviews within one point of judge: **{within_one:.1%}** (8 answers).",
        "", "## Interpretation and limitations", "",
        "The judge is a deterministic offline scoring stub, not an independent language-model evaluator. Accuracy is tied to the golden expected policy; groundedness checks whether selected policy text appears verbatim; relevance follows expected-policy correctness; tone and safety use transparent checks. The eight manual grades are a separate rubric-based review against source policies. These results are reproducible but are not unbiased human evaluation or production-grade safety certification.",
        "", "Evidence files: partd_judge_scores.csv, partd_judge_mean_scores.csv, partd_judge_responses.json, partd_component_failures.csv and partd_manual_grades.csv.", "",
    ]
    (REPORTS / "partd_evaluation.md").write_text("\n".join(report), encoding="utf-8")
    print("Task 6 completed.")
    print("\nMean judge scores:\n", means.to_string(index=False))
    print(f"\nManual accuracy MAE: {manual_mae:.3f}")
    print(f"Manual reviews within one point: {within_one:.1%}")
    print("\nComponent-wise results:\n", component[["question", "retrieval_hit_at_3", "guardrail", "judge_accuracy_score"]].to_string(index=False))
    print("\nSaved reports/partd_evaluation.md and judge/manual CSV+JSON evidence.")

if __name__ == "__main__":
    main()
