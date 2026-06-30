# Task 27 Report: Tests & CI

**Status:** DONE

## Test Summary
- **Total tests:** 419
- **Passed:** 419
- **Failed:** 0
- **Warnings:** 15 (deprecation warnings from vaderSentiment, datetime.utcnow, and matplotlib plt.show)

## CI Pipeline
Created `.github/workflows/ci.yml` with:
- Triggers on push/PR to `main`
- Python 3.11 on ubuntu-latest
- Installs dependencies from `requirements.txt`
- Runs `pytest -v`

## Files Created
- `.github/workflows/ci.yml`

## Commit
`ci: add GitHub Actions workflow and fix test issues`
