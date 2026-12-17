# Zomato Order Intelligence Platform

A reproducible, synthetic-data capstone implementing delivery-time estimation, cancellation-risk modelling, customer/restaurant intelligence, a support assistant, and an API/MLOps layer.

> **Project status:** In progress. This repository is being built in stages against the supplied capstone brief. Do not treat it as a completed submission until every acceptance check and the fresh-clone verification run pass.

## Assignment constraints

- Use only the synthetic data produced by the supplied generator.
- Keep the generator at `data/generate_data.py` unchanged.
- Keep all final work on the `main` branch.
- Submit one public repository URL pointing to `main`.
- Commit Python source files, generated CSV/JSON data, Markdown reports, saved model artefacts, tests, and verification logs.
- Do not commit Jupyter/Colab `.ipynb` notebooks, plots, screenshots, PDFs, slides, videos, credentials, or API keys.
- Run scripts from the repository root unless a script explicitly documents otherwise.
- Pin the exact dependency versions used in `requirements.txt`.

## Work with Google Colab

Colab may be used as a temporary coding and execution environment. The final deliverables must still be ordinary repository files (especially `.py` scripts and Markdown reports), not notebook files.

1. Open Google Colab and create a temporary notebook for development.
2. Use the Files panel to upload or create the project files, or mount Google Drive for temporary working storage.
3. Run the project scripts from the repository root.
4. Download the resulting source/data/report files or push them to this GitHub repository.
5. Before submission, verify the repository from a fresh clone and confirm that no `.ipynb` files are committed.

Colab sessions can reset. Save outputs outside the temporary runtime before disconnecting.

## Project roadmap

| Part | Scope | Weight |
|---|---|---:|
| A | Data foundation and statistical audit | 10 |
| B | ETA regression, cancellation-risk classification, neural challenger | 42 |
| C | Customer segmentation, anomaly detection, restaurant recommendation | 12 |
| D | Ticket triage and retrieval-augmented support assistant | 20 |
| E | API serving, release gates, monitoring, drift, fairness, documentation | 16 |

## Planned repository layout

- `data/` — unchanged generator, generated source data, cleaned data, and fixed train/test splits
- `src/` — reusable feature engineering and model code
- `scripts/` — executable stage scripts
- `reports/` — Markdown reports with actual reproducible results
- `models/` — saved model artefacts
- `app/` — API application
- `tests/` — automated checks
- `docs/` — design and operational notes
- `logs/` — verification and run logs

## Reproducibility

The generator uses seed 2026. Each stage will document its command, inputs, outputs, random seeds, and checks. Reported metrics must be produced by code in this repository; illustrative or fabricated scores are not acceptable.

## Responsible use and authorship

This is an educational project. The implementation and analysis should be understood by the student who submits it. AI assistance may be used where allowed by the brief, but design choices and conclusions should be reviewed and explained in the student's own words.
