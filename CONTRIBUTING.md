# Contributing to wnirs

Thank you for considering a contribution. Bug reports, questions, documentation
fixes and new methods are all welcome.

## Reporting a bug or asking a question

Open an issue on GitHub with:

- what you ran (a minimal code snippet),
- what you expected and what happened (the full error or output),
- your Python version, operating system and `wnirs` version.

**Never attach participant data** to an issue or pull request, even
de-identified. If a bug needs data to reproduce, build a small synthetic
example instead (the test suite shows how).

## Setting up a development copy

```bash
git clone https://github.com/arahimpourjoungha/wnirs.git
cd wnirs
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Install the optional extras (`pip install -e ".[dev,ml]"`) to run the learning tests as well.

## Making a change

- **Tests.** Every change that affects results needs a test. Prefer tests
  against analytically known or planted ground truth over snapshot values.
- **Synthetic data only.** Tests, examples and figures in this repository use
  simulated data.
- **Changelog.** Add a line under `[Unreleased]` in `CHANGELOG.md`.
- **Style.** Follow the surrounding code: NumPy-style docstrings, plain
  explicit names, and warnings or refusals (not silent fallbacks) when an
  analysis cannot be supported by the data.

Open a pull request against `main`. Continuous integration must pass before
it is merged.

## Code of conduct

Everyone taking part in this project is expected to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).
