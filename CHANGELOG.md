# Changelog

Changes after the tagged release `v1.0-pids-bench`. The frozen data, its
checksums and the published numbers have not changed.

## Unreleased

### Added
- Tests (`python -m pytest`): checksums, row counts and label counts of every
  frozen file against `FREEZE_MANIFEST.txt`; the 664 withheld LMSYS rows; and a
  re-training of TF-IDF + LR that must give the README values at τ = 0.5
  (IID F1 0.9656, ROC-AUC 0.9941, IID benign FPR 0.0514, real-source F1 0.9467,
  curated hard-benign FPR 0.3317).
- GitHub Actions workflow that runs the tests on Python 3.11.

### Fixed
- Rows of `hard_benign_test.csv` without text were scored as the string "nan".
  The baselines and `scripts/run_external_multiaxis.py` now skip them and warn.
  With the restricted text rebuilt, nothing is skipped and results are the same
  as before.
- Scripts that used a fixed cluster path or a Google Drive path now resolve
  paths from the repository root.

### Removed
- `reports/`: working notes from before the paper, with numbers that differ
  from the published tables and a GPT-4o-mini evaluation that is not in the
  paper. They remain in the history and in the `v1.0-pids-bench` tag.

### Documentation
- The README named Python 3.10, on which `requirements.txt` does not install.
  It now names 3.11 and 3.12 for `requirements.txt`, and lists the paper's own
  environment (Python 3.10, Section IV-B) separately.
- README rewritten around the paper. Every number is now copied from the
  paper's tables. Three values in the external-detector table did not match
  Table 7 and were corrected: ProtectAI IID F1 0.936 → 0.9036 and domain-shift
  F1 0.903 → 0.9103, PromptGuard 2 obfuscated recall 0.325 → 0.3235. Removed
  statements the paper does not make (a homoglyph check with scikit-learn
  1.9.1) and commands that do not run the paper's detectors. Figure 2 of the
  paper is shown as the main result.
- The obfuscated set is described as in the paper (leetspeak, homoglyph and
  zero-width transforms), with the seven labels used in the released file.
