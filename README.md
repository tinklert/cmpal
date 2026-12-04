# CMPAL — Recommendation as Temperature Matching: Thermodynamic Consumer–Policy Alignment for Conversational Ordering

Official reference implementation for the **KDD '27 Research Track** paper:

> **Recommendation as Temperature Matching: Thermodynamic Consumer–Policy Alignment for Conversational Ordering**  
> Juntao Wu, Hefu Liu, Chengjie Zeng, and Yifan Shi  
> *Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)*, August 01–05, 2027, San Jose, CA, USA.  
> DOI: [10.1145/3862868.3871121](https://doi.org/10.1145/3862868.3871121)

---

## Overview

**CMPAL** (thermodynamic **C**onsu**m**er–**P**olicy **AL**ignment) models occasion-level, facet-specific choice dispersion via a context-dependent parameter—the **choice temperature** of a per-axis Gibbs distribution—and aligns a conversational LLM ordering policy offline toward that consumer-side dispersion target:

- **Stage A (Per-Axis State & Catalog-Normalized Dual-Channel Choice Head):** Maps causal order histories to unit-norm per-axis preference potentials $\phi_{u,t,k}$, dispersion temperatures $T_{u,t,k}$, and reliability weights $\omega_{u,t,k}$ via an amortized causal encoder with thin-history graph shrinkage, predicting next orders over the valid SKU catalog by combining tempered code affinities $a_{u,t,k}/T_{u,t,k}$ with shared-state-gated repeat scores $g_{u,t,k}(h_{u,t}) R_{u,t,k}$.
- **Stage B (Targeted Offline Policy Alignment):** Freezes all Stage-A representations and aligns a 1.5B conversational ordering LLM (**Qwen2.5-1.5B-Instruct**) offline via anchored Direct Preference Optimization (DPO) on game-signal preference pairs ($P_{\mathrm{accept}}$ + explicit novelty–temperature matching $\mathrm{ExploreMatch}$ + popularity value $-$ out-of-menu penalty), alongside reward-ablation ($w_2=0$, removing $\mathrm{ExploreMatch}$) and online GRPO controls.

> **Data availability.** In accordance with our institutional data-use agreement (Section 6 of the paper), raw proprietary transaction logs (`FastFood` / seller `211302`, `TeaBev` / seller `217930`, and `Retail-L` / seller `50161`) cannot be redistributed. This repository ships a **synthetic order generator** (`make_synthetic_data.py`) reproducing the exact on-disk tensor schema (`meta.json`, `items.npz`, `train/val/test.npz`) so the end-to-end training and evaluation pipeline can be verified without proprietary logs. Synthetic data are strictly for pipeline verification rather than reproducing the empirical tables; full-precision 5-seed summary metrics from the paper are provided in `results/agg_final.json` and `results/RESULTS.md`.

---

## Installation

```bash
pip install -r requirements.txt
```

- **Stage A** requires `numpy`, `pandas`, `scipy`, `scikit-learn`, and `torch`.
- **Stage B** (`stage_b/*.py`) additionally requires `transformers`, `peft`, `trl`, `datasets`, and a local **Qwen2.5-1.5B-Instruct** checkpoint.
- Experiments in the paper were conducted on a single NVIDIA RTX 5090 (PyTorch 2.11, CUDA 12.8).

---

## Quickstart (Synthetic Pipeline Verification, CPU/GPU)

```bash
# 1) Generate a synthetic dataset matching the exact tensor schema
python make_synthetic_data.py --out synth_data --n_users 5000 --V 200

# 2) Train & evaluate canonical CMPAL (Stage A)
python train.py --data synth_data --out /tmp/cmpal_synth.json --model CMPAL_full --epochs 5

# 3) Run a component ablation (remove temperature scaling & repeat gating)
python train.py --data synth_data --out /tmp/cmpal_notemp.json --model CMPAL_notemp --epochs 5
```

`train.py` selects the checkpoint with maximum validation `NDCG@10`, evaluates full-catalog `Recall@k / NDCG@k / MRR / NLL` with tie-safe mid-ranks on the test split, and writes per-run JSON outputs to `--out`.

---

## Supported Stage-A Models & Ablations

`train.py --model <NAME>` supports all ten baselines, canonical CMPAL, component ablations, and design variants reported in Tables 1–2:

| Category | `--model` argument | Paper label |
|----------|--------------------|-------------|
| Heuristics | `POP`, `RepeatLast` | `POP`, `Repeat-Last` |
| Neural sequential | `GRU4Rec`, `Caser`, `NARM`, `STAMP`, `SASRec`, `BERT4Rec`, `SRGNN` | `GRU4Rec`, `Caser`, `NARM`, `STAMP`, `SASRec`, `BERT4Rec`, `SR-GNN` |
| Shared-encoder control | `BlackBoxSSM` | `Black-box SSM` |
| **Canonical full model** | `CMPAL_full` | **CMPAL** (explicit OU branch off) |
| Component ablations | `CMPAL_notemp`, `CMPAL_noexploit`, `CMPAL_globalT`, `CMPAL_nognn`, `CMPAL_nodecouple`, `CMPAL_novarw` | `− temperature`, `− exploit channel`, `− per-axis T (global T)`, `− GNN shrinkage`, `− φ–T decoupling`, `− variational weighting` |
| Design variants | `CMPAL_addou`, `CMPAL_gru` | `+ OU recursion (design)`, `GRU backbone (design)` |

**Shared Stage-A protocol (`train.py` defaults):** embedding width `d=128`, `K=4` axes (`d_b=32`), 2-layer / 2-head pre-norm causal Transformer encoder, dropout `0.2`, AdamW (`lr=1e-3`, weight decay `1e-5`, gradient clip `5.0`), cosine LR schedule, batch size `2048`, up to `30` epochs, early stopping (`patience=4`) on validation `NDCG@10`, potential-drift weight `λ_φ=1e-4` (and `λ_T=1e-3` when the explicit OU branch is enabled via `CMPAL_addou`).

---

## Repository Structure

```text
models.py              # All Stage-A baselines, CausalEncoder, graph shrinkage, and CMPAL dual-channel head
train.py               # Unified Stage-A trainer & full-catalog tie-safe evaluator
build_dataset.py       # Pre-cutoff temporal split & tensor builder for raw logs (reference schema)
make_synthetic_data.py # Synthetic data generator reproducing build_dataset.py's exact schema
econ_eval.py           # Offline targeting-value (captured GMV@k) evaluation (§5.4)
interp_extract.py      # Per-axis temperature spectra, linear probes & tenure analysis (§5.5)
agg_*.py, report.py    # Multi-seed aggregation, paired t-tests, and sensitivity summaries
mains.py               # Pretty-printer for per-seed canonical run directories
stage_b/
  freeze_stagea.py     # Export frozen Stage-A probabilities P, per-axis T, and pure-Gibbs P_cat
  sft.py               # LoRA SFT initialization of Qwen2.5-1.5B-Instruct -> pi_ref
  build_prefs.py       # Sample replies, compute 4-term game reward, construct anchored DPO pairs
  dpo.py               # Offline game-signal DPO training (full reward and w2=0 ablation)
  grpo.py              # Online GRPO comparison under the same reward
  eval_stageb.py       # Greedy Hit@1, win rate vs. pi_ref, and M=12 Gibbs category temperature fit
  cmp_sb.py            # Side-by-side Stage-B policy comparison table
scripts/               # Server launch scripts for 5-seed canonical tables & 188-cell sensitivity grids
results/               # Full-precision 5-seed summary JSON (agg_final.json) & camera-ready tables (RESULTS.md)
```

> **Working directory note:** Run scripts from the repository root (or set `PYTHONPATH=.`) so `stage_b/*.py` and aggregation scripts resolve `models.py`. Shell scripts in `scripts/` record the original server paths for full experimental transparency; adjust dataset/checkpoint paths to your local environment.

---

## Reproducing Stage A & Stage B Workflows

1. **Prepare tensor splits:** Format data into `meta.json`, `items.npz`, and `train/val/test.npz` following `build_dataset.py` (strict global cutoff `< 2026-02-01` train, `[2026-02-01, 2026-03-01)` validation, first order `>= 2026-03-01` test), or generate synthetic tensors with `make_synthetic_data.py`.
2. **Stage-A 5-seed main & ablation tables (Tables 1–2):** Run `train.py` across `--seed 0..4` (see `scripts/canon.sh`, `scripts/topup_baselines.sh`, `scripts/sens_driver.sh`, `scripts/ksweep.sh`, and `scripts/robust_driver.sh`), then aggregate with `agg_final.py`, `agg_robust.py`, and `agg_sens.py`.
3. **Stage-B mechanism & alignment workflow (Table 3):**
   ```bash
   PYTHONPATH=. python stage_b/freeze_stagea.py   # export frozen Stage-A targets
   PYTHONPATH=. python stage_b/sft.py             # LoRA SFT reference policy pi_ref
   PYTHONPATH=. python stage_b/build_prefs.py     # score K_y=4 candidates & build anchored DPO pairs
   PYTHONPATH=. python stage_b/dpo.py             # offline DPO (and w2=0 reward ablation)
   PYTHONPATH=. python stage_b/grpo.py            # online GRPO control
   PYTHONPATH=. python stage_b/eval_stageb.py     # evaluate Hit@1, win rate, T_pi, corr(T_pi, T_cat)
   ```
   For the 500-context LLM recommender comparison on `TeaBev` (§5.6, Table 4; Appendix B), `CMPAL-DPO` uses the same frozen-Stage-A + anchored-DPO pipeline on the shared 1,500 training / 300 validation / 500 disjoint test contexts and 18-SKU pre-cutoff popularity menu (`lr=1e-5`, effective batch `16`, seeds `{0,1,2}`), benchmarked against adapted `TALLRec`, `A-LLMRec`, and `CRAG` baselines on the identical Qwen2.5-1.5B-Instruct backbone.

---

## Citation

```bibtex
@inproceedings{wu2027cmpal,
  author    = {Wu, Juntao and Liu, Hefu and Zeng, Chengjie and Shi, Yifan},
  title     = {Recommendation as Temperature Matching: Thermodynamic Consumer--Policy Alignment for Conversational Ordering},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  address   = {San Jose, CA, USA},
  publisher = {ACM},
  doi       = {10.1145/3862868.3871121}
}
```

## License

Released under the MIT License (see `LICENSE`).
