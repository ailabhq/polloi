# Laws

## no-secrets-committed
Law: No commit contains a `.env` file or any value from the local `.env`.
Enforced by: lint
Check: `bash scripts/check-no-secrets.sh`
Source: the user, "make sure it is never committed"

## report-model-gets-no-panel-numbers
Law: The Report model never receives a figure the run computed: no Panel label list, split, probability, lift, Stance, Shift, vote, or count.
Enforced by: assertion
Check: `uv run pytest -q -p no:cacheprovider tests/test_report_model_law.py`
Source: spec "Report model never receives Panel numbers"; architecture review candidate 2
