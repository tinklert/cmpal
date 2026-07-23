# CMPAL — Thermodynamic Consumer–Policy Alignment for Conversational Ordering

Reference implementation of **CMPAL** (thermodynamic **C**onsu**m**er–**P**olicy **AL**ignment),
*"Recommendation as Temperature Matching."*

CMPAL models a consumer's momentary, facet-specific exploration intensity as the
**temperature** of a per-axis Gibbs choice model, and aligns a conversational
LLM ordering policy to that state.

- **Stage A** learns an amortized causal state model that emits, per consumer and
  per decision axis, an identifiable preference-potential / temperature pair, and
  scores next-order candidates with a temperature-gated dual-channel Gibbs head.
- **Stage B** freezes the Stage-A state and aligns a 1.5B LLM policy **offline**
  (game-signal DPO) so its induced choice temperature matches the consumer's, with
  an online GRPO variant kept as a negative control.

> **Data availability.** The datasets in the paper are proprietary instant-retail
> order logs and are **not** released. This repository ships a **synthetic order
> generator** (`make_synthetic_data.py`) that reproduces the exact on-disk schema,
> so the full pipeline runs end-to-end without any proprietary data. Synthetic
> numbers are for smoke-testing the code path, **not** for reproducing the paper's
> tables.

## Install

```bash
pip install -r requirements.txt
```

Stage A needs only `numpy / pandas / scipy / scikit-learn / torch`. Stage B
(`stage_b/*.py`) additionally needs `transformers / peft / trl / datasets` and a
local base checkpoint (the paper uses **Qwen2.5-1.5B-Instruct**).

Experiments in the paper ran on a single NVIDIA RTX 5090 (PyTorch 2.11, CUDA 12.8).

## Quickstart (synthetic, CPU-friendly)

```bash
# 1) generate a synthetic dataset with the real schema
python make_synthetic_data.py --out synth_data --n_users 5000 --V 200

# 2) train the full thermodynamic model for a few epochs
python train.py --data synth_data --out /tmp/cmpal_synth.json --model CMPAL_full --epochs 5

# 3) run an ablation (drop the temperature)
python train.py --data synth_data --out /tmp/cmpal_notemp.json --model CMPAL_notemp --epochs 5
```

`train.py` prints Recall/NDCG/MRR/NLL on the held-out test split and writes them to `--out`.

## Models

`--model` accepts the ten baselines and CMPAL variants used in the paper:

| Group | Names |
|-------|-------|
| Heuristics | `POP`, `RepeatLast` |
| Sequential | `GRU4Rec`, `Caser`, `NARM`, `STAMP`, `SASRec`, `BERT4Rec`, `SRGNN` |
| Equal-capacity bypass | `BlackBoxSSM` |
| **CMPAL (full)** | `CMPAL_full` |
| Ablations | `CMPAL_notemp`, `CMPAL_noexploit`, `CMPAL_globalT`, `CMPAL_staticT`, `CMPAL_nodecouple`, `CMPAL_nognn`, `CMPAL_novarw`, `CMPAL_gru`, `CMPAL_addou` |

Key hyperparameters (defaults in `train.py`): embedding `d=128`, `K=4` axes,
2-layer / 2-head Transformer encoder, AdamW `lr=1e-3` (weight decay `1e-5`),
cosine schedule, batch `2048`, ≤30 epochs, early-stopping patience `4`,
`λ_φ=1e-4`, `λ_T=1e-3`.

## Repository layout

```
models.py              # all architectures: baselines, CausalEncoder, CMPAL, build_model()
train.py               # unified trainer/evaluator for one (model, seed) config
build_dataset.py       # builds the tensor splits from proprietary order logs (reference only)
make_synthetic_data.py # synthetic generator matching build_dataset.py's schema
econ_eval.py           # captured-GMV / economic-value analysis
interp_extract.py      # per-axis temperature spectra & interpretability probes
agg_*.py, report.py    # aggregation of per-seed result JSONs into tables
mains.py               # pretty-print the main comparison table
stage_b/
  freeze_stagea.py     # export the frozen Stage-A state for pre-cutoff contexts
  sft.py               # LoRA SFT of the base LLM -> pi_ref
  build_prefs.py       # sample replies, score with the game reward, build DPO pairs
  dpo.py               # offline game-signal DPO (the paper's Stage B)
  grpo.py              # online GRPO control (the negative-control drift scenario)
  eval_stageb.py       # effective-temperature fit, hit@1, win rate, correlations
  cmp_sb.py            # side-by-side Stage-B comparison
scripts/               # the exact server launch scripts (absolute paths; server-specific)
results/               # aggregate metrics only (RESULTS.md, agg_final.json) — no raw data
```

> `stage_b/*.py` and the aggregation scripts assume the **repository root** as the
> working directory (e.g. `from models import build_model`). Run them from the repo
> root, or set `PYTHONPATH=.`. The scripts under `scripts/` contain absolute paths
> from the original server and are provided for transparency, not turnkey reuse.

## Reproducing the full experiment suite (with your own data)

1. Produce per-seller tensor splits with `build_dataset.py` (or point `train.py`
   at any directory containing `meta.json`, `items.npz`, `train/val/test.npz`).
2. `scripts/run_all.sh` / `scripts/canon.sh` launch the main table + ablations
   across seeds; `scripts/topup_baselines.sh` fills baselines to five seeds.
3. Aggregate with `python mains.py` and the `agg_*.py` helpers.
4. Stage B: `freeze_stagea.py` → `sft.py` → `build_prefs.py` → `dpo.py`
   (and `grpo.py` for the control) → `eval_stageb.py`.

## License

Released under the MIT License (see `LICENSE`).
