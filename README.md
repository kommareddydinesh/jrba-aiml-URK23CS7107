# Malligai Fibernet — AI/ML Developer Assessment

Python utilities for customer churn preparation and modelling, plus support-ticket
classification. Add the official `customers.csv` and `tickets.csv` to `data/`
without editing them before running the commands below.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Commands

| File | Command | Purpose |
|---|---|---|
| `prep.py` | `python prep.py` | Clean customer data and create the EDA chart |
| `train.py` | `python train.py` | Compare churn models and write metrics |
| `tickets.py` | `python tickets.py "Net not working"` | Classify a ticket or refer it to a person |

Run tests with `python -m pytest`. Generated files are written under `out/` and
are excluded from Git.

## Before submission

- Add the unchanged official CSV files under `data/`.
- Review every AI-assisted line, run the assessment commands against the official
  files, and record your own verified results.
- Write `MODEL_CARD.md`, `BUGS.md`, the report, and AI usage log in your own words.
- Record the required demo video and add the Google Drive folder link to your
  submission materials.
