# BillIn Vision Model Accuracy Test

Evaluates the `llama.cpp` vision model against manually labeled receipt JSONs using the exact prompt template from `../billin/assets/prompts/receipt_extraction.json`.

## Setup

```bash
cd accuracy_test
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Adding Test Cases

1. Copy `template.json` to `cases/<name>.json` and fill in the ground-truth values.
2. Put the matching receipt image at `cases/<name>.jpg` (also supports `.jpeg`, `.png`, `.webp`, `.bmp`).

## Single-Case Mode

To iterate on one receipt without scanning all of `cases/`:
1. Copy 1 image + 1 JSON file into `case/`.
2. Run `.venv/bin/python evaluate.py` as usual — it automatically runs only `case/` and skips overwriting `results/overall.md`.
3. Delete the files from `case/` when done to return to running all of `cases/`.

## Running

```bash
# Default: character-level scoring on text & numbers
# Saves per-case results to results/<name>.md and overall summary to results/overall.md
.venv/bin/python evaluate.py

# Disable saving .md result files
.venv/bin/python evaluate.py --no-save-results

# Compare character-level vs. relative numeric scoring side-by-side
.venv/bin/python evaluate.py --numeric-mode both

# Strip whitespace when comparing text characters
.venv/bin/python evaluate.py --ignore-whitespace

# Save model predictions so you can re-score later without re-running inference
.venv/bin/python evaluate.py --save-predictions outputs
.venv/bin/python evaluate.py --from-predictions outputs --numeric-mode both
```

## External Models (OpenRouter, etc.) via `.env`

1. Copy `.env.example` to `.env` and set `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`.
2. Run `.venv/bin/python evaluate.py` as usual (or override per-run with `--base-url`, `--api-key`, `--model`).
3. `llama.cpp`-only fields (`top_k`, `chat_template_kwargs`, `thinking_budget_tokens`, `reasoning_budget_message`) are stripped automatically when calling external APIs.
