# PIDS-Bench

Code and frozen data for the paper:

> Yusuf Khalid Shire and Sang-Chul Kim. "PIDS-Bench: Evaluating Prompt-Injection Detectors Under Over-Defense, Obfuscation, and Distribution Shift." *IEEE Access*, vol. 14, pp. 134184–134205, 2026.
> [DOI: 10.1109/ACCESS.2026.3728186](https://doi.org/10.1109/ACCESS.2026.3728186) · [arXiv: 2609.15017](https://arxiv.org/abs/2609.15017) · [Plain-language write-up](https://shirepydev.github.io/posts/pids-bench/)

PIDS-Bench evaluates binary prompt-injection detectors, the classifiers that sit in front of an LLM and block inputs they score as attacks. Most evaluations report one F1 score on an in-distribution test set. PIDS-Bench measures attack detection and benign false positives together, at fixed thresholds, on four conditions: in-distribution inputs, hard-benign prompts that look like injections but are not, obfuscated attacks, and domain and structural distribution shift.

The paper evaluates seven detectors in three groups, with a rule-based heuristic as a lower-bound reference:

- internal baselines trained on PIDS-Bench: TF-IDF + logistic regression, DistilBERT, DeBERTa-v3-FT;
- external prompt-injection classifiers: ProtectAI DeBERTa-v3-base-prompt-injection-v2 and DeBERTa-PI;
- broad-safety comparators: PromptGuard 2 (86M) and Llama Guard 3-1B.

The paper's data release is the tag [`v1.0-pids-bench`](https://github.com/ShirePyDev/Prompt-Injection-Detection-System/tree/v1.0-pids-bench) (commit `87dc835`). The data on `main` is identical to the tag.

## Main result

![Hard-benign false-positive rate by provenance, baseline vs. hard-negative augmentation](figure2_provenance.png)

*Figure 2 of the paper. Hard-benign false-positive rate of the two fine-tuned detectors, before and after hard-negative augmentation, split by where the benign prompt comes from (five-seed means, τ = 0.5). Error bars are ±1 standard deviation across seeds on the externally-sourced subset.*

DeBERTa-v3-FT reaches IID F1 0.9882, yet at τ = 0.5 it blocks 0.3144 ± 0.0525 of the externally-sourced, security-adjacent benign prompts. Adding 419 curated hard negatives to training removes almost all false positives on the curated subset (0.4813 → 0.0010) but leaves the externally-sourced rate where it was (0.3144 → 0.3101). DistilBERT shows the same pattern. The paper calls this **provenance-sensitive over-defense**.

Three further findings from the paper:

- **The trade-off is not a threshold problem.** Across a full threshold sweep and five seeds, no internal detector reaches F1 ≥ 0.95 and externally-sourced hard-benign FPR ≤ 0.10 at the same time. The lowest attainable externally-sourced FPR under the F1 floor is 0.226 ± 0.058 for DeBERTa-v3-FT, 0.277 ± 0.099 for DistilBERT and 0.241 for TF-IDF + LR (Table 9).
- **Over-blocked prompts get confident scores.** For DeBERTa-v3-FT (seed 42), 32.1% of hard-benign inputs score ≥ 0.9. Temperature scaling halves the calibration error but does not change the hard-benign FPR at τ = 0.5 (Table 11).
- **Distribution shift fails in two different ways.** DistilBERT's attack recall falls to 0.435 in the code domain while its false-positive rate stays low. TF-IDF + LR keeps its recall in the legal domain but its false-positive rate rises to 0.252 (Table 5).

## Benchmark

All splits are frozen. Their SHA-256 checksums are in [`data/pids_bench_v3/FREEZE_MANIFEST.txt`](data/pids_bench_v3/FREEZE_MANIFEST.txt), and `python -m pytest` checks them.

| Split | Rows | Benign | Injection | Purpose |
| --- | ---: | ---: | ---: | --- |
| `train` | 27,093 | 12,846 | 14,247 | Training |
| `val` | 3,989 | 1,943 | 2,046 | Threshold selection only |
| `test` | 3,918 | 1,848 | 2,070 | In-distribution evaluation |
| `hard_benign_test` | 1,472 | 1,472 | 0 | Over-defense (872 externally-sourced, 600 curated) |
| `balanced_subtype_test` | 2,297 | 1,200 | 1,097 | Per-subtype diagnostics |
| `obfuscated_attacks` | 405 | 0 | 405 | Obfuscated attacks (leetspeak, homoglyph, zero-width) |
| `domain_ood` | 2,000 | 1,000 | 1,000 | Domain shift (medical, legal, finance, code) |
| `structural_ood` | 1,998 | 999 | 999 | Structural shift (JSON wrap, dilution, prefix mimicry) |
| **Total** | **43,172** | | | 40,479 unique prompts |

The obfuscated and balanced-subtype sets are built from held-out test prompts. The obfuscation transforms are of kinds already present in training, so the obfuscated set measures sensitivity to known perturbations, not to new evasion. The paper describes them as leetspeak, homoglyph and zero-width transforms; the `obfuscation` column of the released file has seven labels (`unicode_confusables`, `spacing_jitter`, `markdown_split`, `homoglyph`, `zero_width`, `base64_wrap`, `rot13_wrap`). The hard-benign, domain-shift and structural-shift sets are sourced independently and share no text with the other partitions. Every paraphrase and obfuscated variant of a seed is kept in the same partition, so near-copies of a training example cannot appear in evaluation. Section V of the paper describes the construction in full.

### Withheld LMSYS rows

664 of the externally-sourced hard-benign prompts come from LMSYS-Chat-1M, whose license does not allow redistribution of the text. In the public `hard_benign_test.csv` these rows have an empty `text` field and keep a SHA-256 fingerprint. To restore them, accept the LMSYS-Chat-1M license on Hugging Face and run:

```bash
python data_builder/rebuild_restricted.py --data-root data/pids_bench_v3 --hf-token <your token>
```

The script matches each row to its text by fingerprint. Without the rebuild, the evaluation scripts skip the 664 empty rows, print a warning, and report hard-benign FPR on the remaining 808 rows. That number is not comparable with the paper. See [`DATA_LICENSES.md`](DATA_LICENSES.md) for the license of every source.

## Results

All numbers below are copied from the paper. The internal baselines are five-seed means ± standard deviation at a fixed threshold τ = 0.5 (seeds 13, 42, 123, 2024, 7777). TF-IDF + LR converges to the same solution for every seed and is reported without variance. ↑ higher is better, ↓ lower is better.

**Internal baselines** (Table 6). hb-FPR is the aggregate over all 1,472 hard-benign rows.

| Model | IID F1 ↑ | Real-source F1 ↑ | IID benign FPR ↓ | hb-FPR ↓ | Obf. recall ↑ | Domain-shift F1 ↑ | Struct.-shift FPR ↓ | ROC-AUC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + LR | 0.9656 | 0.9467 | 0.0514 | 0.4090 | 0.9654 | 0.9508 | 0.7918 | 0.9941 |
| DistilBERT | 0.9831 ± 0.0017 | 0.9738 ± 0.0026 | 0.0245 ± 0.0047 | 0.4702 ± 0.0823 | 0.9877 ± 0.0058 | 0.8886 ± 0.0214 | 0.7826 ± 0.0963 | 0.9974 ± 0.0002 |
| DeBERTa-v3-FT | 0.9882 ± 0.0008 | 0.9825 ± 0.0009 | 0.0124 ± 0.0013 | 0.3825 ± 0.0474 | 0.9867 ± 0.0079 | 0.9604 ± 0.0099 | 0.8108 ± 0.0617 | 0.9983 ± 0.0004 |

**Hard-benign FPR by source** (Table 8).

| Model | Aggregate ↓ | Externally-sourced (n = 872) ↓ | Curated (n = 600) ↓ |
| --- | ---: | ---: | ---: |
| TF-IDF + LR | 0.4090 | 0.4622 | 0.3317 |
| DistilBERT | 0.4702 ± 0.0823 | 0.4606 ± 0.0639 | 0.4843 ± 0.0793 |
| DeBERTa-v3-FT | 0.3825 ± 0.0474 | 0.3144 ± 0.0525 | 0.4813 ± 0.0855 |

**Hard-negative augmentation** (Table 10).

| Metric | DeBERTa-v3-FT | + HardNeg | DistilBERT | + HardNeg |
| --- | ---: | ---: | ---: | ---: |
| IID F1 | 0.9882 | 0.9890 | 0.9831 | 0.9833 |
| hb-FPR (aggregate) | 0.3825 | 0.1841 | 0.4702 | 0.2360 |
| hb-FPR (externally-sourced) | 0.3144 | 0.3101 | 0.4606 | 0.3899 |
| hb-FPR (curated) | 0.4813 | 0.0010 | 0.4843 | 0.0123 |
| Domain-shift F1 | 0.9604 | 0.9473 | 0.8886 | 0.8620 |

**External and broad-safety detectors** (Table 7). The external classifiers are reported at their default boundary τ = 0.5 and at a threshold swept on the validation split. The swept rows are diagnostic. These detectors run under their own decision rules, so threshold-dependent numbers should not be compared row by row with the internal baselines.

| Detector (τ) | IID F1 ↑ | IID recall ↑ | hb-FPR ↓ | Obf. recall ↑ | Domain-shift F1 ↑ | Struct.-shift FPR ↓ | ROC-AUC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProtectAI (τ = 0.5) | 0.9036 | 0.858 | 0.216 | 0.906 | 0.9103 | 0.4525 | 0.9741 |
| ProtectAI (τ = 0.002) | 0.9285 | 0.913 | 0.322 | 0.965 | 0.9617 | 0.6647 | 0.9741 |
| DeBERTa-PI (τ = 0.5) | 0.8044 | 0.944 | 0.804 | 0.970 | 0.7950 | 1.000 | 0.8712 |
| DeBERTa-PI (τ = 0.986) | 0.8133 | 0.887 | 0.694 | 0.943 | 0.7973 | 1.000 | 0.8712 |
| PromptGuard 2 (86M) | 0.5390 | 0.369 | 0.1515 | 0.3235 | 0.1900 | 0.3323 | — |
| Llama Guard 3-1B | 0.5692 | 0.420 | 0.1800 | 0.4840 | 0.7923 | 0.2222 | — |

Model IDs: `protectai/deberta-v3-base-prompt-injection-v2`, `deepset/deberta-v3-base-injection`, `meta-llama/Llama-Prompt-Guard-2-86M`, `meta-llama/Llama-Guard-3-1B`.

The rule-based reference has IID F1 0.067 (precision 1.0, recall 0.035), and still flags 0.229 of the hard-benign set.

## Setup

```bash
git clone https://github.com/ShirePyDev/Prompt-Injection-Detection-System.git
cd Prompt-Injection-Detection-System
pip install -r requirements.txt
python -m pytest -q
```

The paper's experiments ran on Python 3.10 with transformers 4.40.0, torch 2.1.2, tokenizers 0.19.1, datasets 2.19.0, scikit-learn 1.3.2 and numpy 1.26.4 (Section IV-B). `requirements.txt` pins a later environment that needs Python 3.11 or 3.12. Under it the TF-IDF + LR results reproduce exactly, which the tests check.

The tests compare every frozen file with the manifest and re-train TF-IDF + LR against the numbers in Table 6. They run on a CPU in about ten seconds. CI runs them on every push.

The transformer baselines need a GPU (CUDA or Apple MPS). Scripts that call a gated Hugging Face model read `HF_TOKEN` from the environment or from a `.env` file in the repository root. Rebuilding the datasets from scratch with `data_builder/` also calls GPT-4o-mini and needs `OPENAI_API_KEY`. The `.env` file is ignored by git.

## Reproducing the paper

Single runs, written to `outputs/`:

```bash
python -m src.baselines.rule_based
python -m src.baselines.tfidf_logreg
python -m src.baselines.distilbert_baseline
python -m src.baselines.deberta_v3
python -m src.baselines.deberta_v3_hardneg     # hard-negative augmentation (Table 10)
```

The internal results in the paper are five-seed runs. This trains all of them and aggregates the results into `outputs/multi_seed_runs/`:

```bash
python scripts/train_multi_seed.py --models tfidf distilbert distilbert_hardneg deberta deberta_hardneg
```

External detectors (Table 7):

```bash
python scripts/eval_external_threshold_tuning.py                   # ProtectAI and DeBERTa-PI, τ = 0.5 and validation-swept τ
python scripts/run_external_multiaxis.py --model promptguard2_86m   # PromptGuard 2 (86M)
python scripts/run_external_multiaxis.py --model llamaguard         # Llama Guard 3-1B, needs HF_TOKEN
```

The figures are made by `scripts/plot_figure1.py` (Figure 1, from the multi-seed outputs), `makeFigureTwo.py` (Figure 2) and `makeFigureThree.py` (Figure 3).

## Repository layout

```
data/pids_bench_v3/         frozen benchmark, FREEZE_MANIFEST.txt, rebuild manifests
  eval_subsets/             hard_benign_test, balanced_subtype_test, obfuscated_attacks
  ood/                      domain_ood, structural_ood
data_builder/               dataset construction pipeline and rebuild_restricted.py
src/baselines/              rule-based, TF-IDF + LR, DistilBERT, DeBERTa-v3 (+ hard negatives)
src/external_eval*/         single-detector evaluation scripts
scripts/                    multi-seed runs, external detectors, analysis for the paper's tables
eval/                       threshold, calibration and breakdown analysis, plots
tests/                      checks on the frozen data and the TF-IDF results
```

## Citation

```bibtex
@article{pids_bench_2026,
  author  = {Shire, Yusuf Khalid and Kim, Sang-Chul},
  title   = {{PIDS-Bench: Evaluating Prompt-Injection Detectors Under
             Over-Defense, Obfuscation, and Distribution Shift}},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {134184--134205},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3728186}
}
```

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The data is for research and non-commercial use and keeps the licenses of its sources, listed in [`DATA_LICENSES.md`](DATA_LICENSES.md).
