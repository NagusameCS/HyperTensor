# Cached evaluation data

Local snapshots used by the benchmark and verification scripts.

| Path | Contents |
|---|---|
| `wikitext2_train.txt` | WikiText-2 training text (full split) |
| `wikitext2_train_5k.txt` | First 5,000 lines of WikiText-2, for quick runs |
| `gsm8k_test.jsonl` | GSM8K test split (JSONL) |
| `mmlu/` | MMLU evaluation data |
| `decisions.json` | Axiom Survey per-model manifold decisions (k, explained variance, architecture) |
| `decisions_dim4.json` | Same decisions, 4-dimensional probe variant |

These files are inputs only — benchmark outputs live under `benchmarks/`.
