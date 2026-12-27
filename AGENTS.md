# Agent Instructions — `rogueweights/scry`

`CLAUDE.md` is a symlink to this file.

## Scientific Discipline

1. **Zero-data first, honest operating limits:** Default scans inspect static checkpoint weights only and produce *candidate* geometric signatures, not causal proof. Always state operating limits and validate claims with matched causal interventions.
2. **Exact gauge invariance:** Report exact transformation groups (`O(D)`, `GL(d_h)`, permutation) and test every invariant to numerical precision (`1e-11`–`1e-13`) in pure FP64 CPU tests.
3. **Zero private dependencies & zero hardcoded machine paths:** Pure-CPU scanning modules must run with only `numpy`, `scipy`, and `safetensors` (no `mlx` or `torch` imports at module top level; optional `[mlx]` and `[hf]` extras load lazily). Never hardcode user-home, external-volume, or internal research-corpus paths.

## Code Structure & Hygiene Rules

- Every authored `.py` file stays **under 400 lines** and opens with a 2-line `# Depends on:` / `# Provides:` header.
- Every `tests/test_*.py` file must define at least one `unittest.TestCase` discovered by `python -m unittest discover -s tests -v`.
- Keep version strings synchronized across `pyproject.toml`, `src/scry/__init__.py`, `CITATION.cff`, and `README.md` (enforced by `tests/test_hygiene.py`).
- Run `python -m unittest discover -s tests -v` before committing.
