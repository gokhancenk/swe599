# Contributing & Engineering Workflow (SWE 573 / SWE 599)

This repository follows structured software engineering practices aligned with Boğaziçi University **SWE 573** guidelines.

## Branching & Pull Request Policy
- `main` is always clean, documented, and passing CI (`ruff` + `pytest`).
- Never commit directly to `main` for new features or experiments; create a scoped branch:
  - `feat/<short-name>` — new detector, pipeline module, or UI component
  - `fix/<short-name>` — bug fix or robustness improvement
  - `docs/<short-name>` — SRS, design diagrams, report, or Wiki updates
  - `exp/<short-name>` — experiment configs and metric artifacts
- Keep Pull Requests small and focused (target **≤ 350–400 non-generated lines** including tests).
- Link each PR to its tracking GitHub Issue and fill out `.github/PULL_REQUEST_TEMPLATE.md`.

## Code Quality & Testing
Before opening a PR, run locally:
```bash
ruff check src tests app
pytest -q
```
All detector and preprocessing unit tests must run on CPU using lightweight synthetic tensors so GitHub Actions CI remains fast and deterministic.

## Data & Binary Hygiene
- **Never commit** `.mp4` videos, raw image dumps, `.pt`/`.ckpt` weights, or temporary SQLite/cache files.
- Store media and checkpoints in Google Drive (`MyDrive/swe599_data/`) and reference clips via `data/manifest.csv`.
- Only small tabular results (`results/*.csv`) and publication figures (`*.png`) belong in git.

## Commit Convention
Use concise imperative messages with prefixes: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`.
