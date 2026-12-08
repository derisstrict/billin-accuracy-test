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

## Running

```bash
# Default: character-level scoring on text & numbers
# Saves per-case results to results/<name>.txt and overall summary to results/overall.txt
.venv/bin/python evaluate.py

# Disable saving .txt result files
.venv/bin/python evaluate.py --no-save-results

# Compare character-level vs. relative numeric scoring side-by-side
.venv/bin/python evaluate.py --numeric-mode both

# Strip whitespace when comparing text characters
.venv/bin/python evaluate.py --ignore-whitespace

# Save model predictions so you can re-score later without re-running inference
.venv/bin/python evaluate.py --save-predictions outputs
.venv/bin/python evaluate.py --from-predictions outputs --numeric-mode both
```
