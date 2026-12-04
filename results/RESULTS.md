# CMPAL — KDD '27 Camera-Ready Experimental Summary

All Stage-A numbers below are rounded directly from the full-precision 5-seed summaries in `results/agg_final.json` (mean ± sample std across seeds `{0,1,2,3,4}`; ranking metrics `× 100`, higher is better; full-catalog test `NLL` in nats, lower is better).

- **Datasets:** `FastFood` (seller `211302`, primary; 291 SKUs; 120K consumers; $p_{50}=5$; 12,253 test), `TeaBev` (seller `217930`; 170 SKUs; 200K consumers; $p_{50}=2$; 36,725 test), `Retail-L` (seller `50161`; 2,985 SKUs; $p_{50}=12$; 59,000 test).
- **Protocol:** Strict global temporal cutoff (`train < 2026-02-01`, `val ∈ [2026-02-01, 2026-03-01)`, `test >= 2026-03-01` first order), full-catalog softmax with tie-safe mid-ranks, shared training budget (`d=128`, dropout `0.2`, AdamW `lr=1e-3`, batch `2048`, ≤30 epochs, patience `4` on validation `NDCG@10`).

---

## 1. Stage-A Main Comparison (Paper Table 1)

| Model | FastFood R@10 | FastFood N@10 | FastFood MRR | FastFood NLL↓ | TeaBev R@10 | TeaBev N@10 | TeaBev MRR | TeaBev NLL↓ | Retail-L R@10 | Retail-L N@10 | Retail-L MRR | Retail-L NLL↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| POP | 54.57 | 37.09 | 33.64 | — | 70.43 | 48.35 | 42.90 | — | 58.38 | 40.00 | 34.76 | — |
| Repeat-Last | **63.45** | 40.16 | 34.40 | — | **73.90** | 49.52 | 43.13 | — | 73.96 | 55.81 | 50.19 | — |
| GRU4Rec | 60.26±0.18 | 39.44±0.19 | 34.61±0.22 | 3.828±0.023 | 72.29±0.27 | 49.49±0.25 | 43.22±0.26 | 3.715±0.047 | 74.68±0.16 | 55.82±0.15 | 50.31±0.17 | 2.916±0.000 |
| Caser | 60.63±0.44 | 40.43±0.13 | 35.76±0.13 | 3.807±0.016 | 72.67±0.32 | 49.82±0.23 | 43.51±0.21 | 3.912±0.065 | 74.47±0.21 | 55.71±0.10 | 50.22±0.06 | 3.118±0.017 |
| NARM | 59.98±0.66 | 39.62±0.26 | 34.92±0.19 | 3.788±0.002 | 72.07±0.41 | 49.39±0.12 | 43.17±0.08 | 3.687±0.115 | 74.98±0.11 | 55.99±0.05 | 50.41±0.03 | 2.919±0.015 |
| STAMP | 58.80±0.63 | 39.11±0.40 | 34.66±0.33 | 3.839±0.002 | 70.50±0.72 | 47.97±0.37 | 41.79±0.36 | 3.509±0.019 | 73.93±0.16 | 55.35±0.15 | 49.91±0.15 | 2.998±0.027 |
| SASRec | 59.28±0.44 | 39.65±0.26 | 35.22±0.22 | 3.925±0.019 | 72.24±0.21 | 49.17±0.21 | 42.80±0.23 | 4.100±0.017 | 74.69±0.09 | 55.78±0.04 | 50.24±0.05 | 2.916±0.001 |
| BERT4Rec | 60.75±0.81 | 39.92±0.26 | 35.04±0.19 | 3.824±0.033 | 72.26±0.63 | 49.49±0.30 | 43.23±0.20 | 4.018±0.175 | 74.79±0.12 | 55.94±0.12 | 50.43±0.12 | 2.941±0.004 |
| SR-GNN | 58.50±0.43 | 38.56±0.18 | 34.02±0.14 | 3.800±0.027 | 70.38±0.33 | 47.95±0.29 | 41.85±0.33 | 3.542±0.102 | 73.81±0.13 | 55.08±0.05 | 49.62±0.08 | 3.018±0.008 |
| Black-box SSM | 59.28±0.44 | 39.65±0.26 | 35.22±0.22 | 3.925±0.019 | 72.24±0.21 | 49.17±0.21 | 42.80±0.23 | 4.100±0.017 | 74.61±0.15 | 55.74±0.07 | 50.21±0.06 | 2.916±0.001 |
| **CMPAL** | 62.50±0.17 | **41.28±0.20** | **36.16±0.26** | **3.654±0.020** | 72.72±0.25 | **49.98±0.50** | **43.70±0.65** | **3.400±0.144** | **75.53±0.13** | **56.38±0.09** | **50.69±0.10** | **2.878±0.011** |
| *Lift vs. strongest baseline* | −1.50% | +2.10% | +1.12% | +3.52% | −1.60% | +0.31% | +0.44% | +3.10% | +0.74% | +0.70% | +0.51% | +1.31% |

---

## 2. Stage-A Component Ablations & Design Variants (Paper Table 2, 5 Seeds)

$\Delta\%$ denotes full-model lift over the variant (positive = component helps), with paired-$t$ $p$-values across matched seeds.

| Variant | FastFood N@10 ($\Delta\%$, $p$) | FastFood NLL ($\Delta\%$, $p$) | TeaBev N@10 ($\Delta\%$, $p$) | TeaBev NLL ($\Delta\%$, $p$) | Retail-L N@10 ($\Delta\%$, $p$) | Retail-L NLL ($\Delta\%$, $p$) |
|---|---:|---:|---:|---:|---:|---:|
| **Full model (`CMPAL_full`)** | 41.28±0.20 | 3.654±0.020 | 49.98±0.50 | 3.400±0.144 | 56.38±0.09 | 2.878±0.011 |
| `− temperature` (`CMPAL_notemp`) | 39.41 (+4.75%, .001) | 3.844 (+4.94%, <.001) | 49.70 (+0.55%, .195) | 3.796 (+10.4%, .009) | 55.93 (+0.80%, .001) | 2.876 (−0.06%, .734) |
| `− exploit channel` (`CMPAL_noexploit`) | 39.47 (+4.58%, <.001) | 3.858 (+5.27%, <.001) | 49.74 (+0.47%, .397) | 3.663 (+7.18%, .039) | 55.86 (+0.92%, .147) | 2.913 (+1.21%, .060) |
| `− per-axis T (global T)` (`CMPAL_globalT`) | 41.19 (+0.22%, .006) | 3.668 (+0.36%, .234) | 49.96 (+0.04%, .876) | 3.438 (+1.13%, .491) | 56.38 (−0.01%, .870) | 2.878 (+0.02%, .816) |
| `− GNN shrinkage` (`CMPAL_nognn`) | 41.08 (+0.49%, .187) | 3.713 (+1.57%, .010) | 49.90 (+0.15%, .766) | 3.725 (+8.73%, .011) | 56.39 (−0.03%, .555) | 2.887 (+0.31%, .014) |
| `− φ–T decoupling` (`CMPAL_nodecouple`) | 41.41 (−0.32%, .246) | 3.730 (+2.01%, .172) | 50.22 (−0.49%, .455) | 3.556 (+4.41%, .191) | 56.23 (+0.27%, .160) | 2.897 (+0.66%, .273) |
| `− variational weighting` (`CMPAL_novarw`) | 41.25 (+0.06%, .656) | 3.666 (+0.33%, .333) | 49.99 (−0.03%, .649) | 3.443 (+1.27%, .362) | 56.33 (+0.09%, .194) | 2.873 (−0.15%, .242) |
| `+ OU recursion (design)` (`CMPAL_addou`) | 41.25 (+0.07%, .268) | 3.657 (+0.07%, .090) | 50.00 (−0.04%, .802) | 3.423 (+0.68%, .180) | 56.34 (+0.07%, .104) | 2.875 (−0.11%, .344) |
| `GRU backbone (design)` (`CMPAL_gru`) | 41.24 (+0.10%, .872) | 3.638 (−0.45%, .347) | 49.83 (+0.28%, .655) | 3.659 (+7.09%, .036) | 56.42 (−0.08%, .371) | 2.849 (−1.01%, .006) |

---

## 3. Stage-B Conversational Policy Alignment on `TeaBev` (Qwen2.5-1.5B-Instruct)

### 3.1 Mechanism & Online/Offline Protocol (Paper Table 3; 300 Contexts, Stage-A Mean $T_{\mathrm{cat}} = 9.43$)

| Policy | Hit@1 (proportion) | Win rate vs. $\pi_{\mathrm{ref}}$ | $T_\pi$ (mean) | $\mathrm{corr}(T_\pi, T_{\mathrm{cat}})$ |
|---|---:|---:|---:|---:|
| SFT reference $\pi_{\mathrm{ref}}$ | 0.053 | — | 14.08 | 0.012 |
| **DPO (full reward)** | **0.247** | **0.70** | 10.51 | **0.107** |
| DPO ($w_2=0$, no `ExploreMatch`) | 0.210 | 0.70 | **10.31** | 0.045 |
| GRPO (online, full reward) | 0.250 | 0.69 | 12.53 | −0.145 |

### 3.2 Comparison with Adapted Modern LLM Recommenders (Paper Table 4; 500 Disjoint Test Contexts)

Shared setup: 1,500 pre-cutoff training contexts, 300 validation contexts, 500 held-out test contexts, 18-SKU pre-cutoff popularity candidate menu (79.0% ground-truth coverage; uncovered instances retained in denominator).

| Method | Core mechanism retained in adaptation | Runs | Hit@1 (%) |
|---|---|---|---:|
| CRAG | Collaborative retrieval + context reflection | 1 run | 15.00 |
| TALLRec | Recommendation instruction tuning + candidate scoring | 3 seeds | 24.40±1.60 |
| A-LLMRec | CF-to-text projection + conditioned recommendation | 3 seeds | 25.40±0.69 |
| **CMPAL-DPO** | Frozen Stage-A state + game-reward DPO | 3 seeds | **27.07±1.72** |
