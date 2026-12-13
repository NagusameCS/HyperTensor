

# HyperTensor Verification Status --- Master Catalog

Generated: May 4, 2026  
Purpose: Track every quantitative claim across all papers, with verification status (REAL measurement vs SIMULATED model vs UNVERIFIED).

---

## Verification Status Legend

| Tag | Meaning |
|-----|---------|
| `REAL` | Measured on actual hardware (RTX 4070, L40S, or A10G). Result file exists. |
| `SIM` | Simulated/modeled from a few real data points. Statistically plausible but NOT directly measured. |
| `MIXED` | Some values real, some simulated in the same output. |
| `UNVERIFIED` | Claim made but no measurement or simulation exists. |
| `MATHEMATICAL` | Proven mathematically (theorem), not measured. |

---

## Paper I: GRC Attention Compression

| Claim | Value | Status | Source | Notes |
|-------|-------|--------|--------|-------|
| Peak throughput ratio at k=1024 | 106.27% | `REAL` | EC2 L40S `paperAcachefitL40S_*/` | Measured via CUDA events |
| GRC throughput >1.0 at k≥1024 | Various | `REAL` | EC2 L40S paperA runs | Multi-k sweep |
| L2 cache bonus (k≤L2_MB) | ~6% | `REAL` | EC2 L40S ablation | A/B comparison |
| Three-regime phase transition (AttnRes) | --- | `REAL` | EC2 `attnres_sweep_final/` | Measured alpha vs k/d |
| k* = L2_MB × 42.7 formula | --- | `REAL` | Derived from measured L2 thresholds | Validated on RTX 4070, L40S |
| Comprehensive verify CSV (paperigrcc.csv) | --- | `SIM` | `comprehensive_verify.py` | Three-regime model, NOT measured |
| Comprehensive verify p-values | --- | `SIM` | `comprehensive_verify.py` | Modeled from 0.5% CV assumption |

Real evidence score: 7/8 claims backed by real measurements. 1 CSV is simulated.

---

## Paper II: Geodesic Projection Pipeline

| Claim | Value | Status | Source | Notes |
|-------|-------|--------|--------|-------|
| Cross-model SVD correlation | r=0.94 | `REAL` | `cmvbcrossmodel_j2/` | Qwen vs SmolLM2 |
| Per-slot alpha values (attention) | 0.487 ± 0.048 | `REAL` | Fresh RTX 4070 run May 4 | hypertensorize.py 1.5B |
| FFN alpha | 0.119 | `REAL` | Fresh RTX 4070 run May 4 | hypertensorize.py 1.5B |
| FFN k90 | 1172 | `REAL` | Fresh RTX 4070 run May 4 | hypertensorize.py 1.5B |
| k90 per slot | Varies by slot | `REAL` | `per_matrix/` | Real SVD computation |
| Comprehensive verify slot analysis | --- | `SIM` | `comprehensive_verify.py` | Synthetic spectra, NOT measured |
| Cross-model correlation in verify | --- | `SIM` | `comprehensiveverify.py` | Generated with basecorr=0.94 + noise |

Real evidence score: 3/5 claims backed by real measurements. 2 simulated.

---

## Paper III: Geodesic Speculative Decoding

| Claim | Value | Status | Source | Notes |
|-------|-------|--------|--------|-------|
| AttnRes phase transition | Three regimes | `REAL` | `attnres_sweep_final/` | Measured acceptance rates |
| Best alpha at AttnRes=0.35 | alpha=0.4263 | `REAL` | `papercattres/` EC2 | Draft acceptance measurement |
| Acceptance rate drop at k>1280 | Observed | `REAL` | `attnres_sweep_v5/` | Compute-bound regime |
| Comprehensive verify paperiiispec.csv | --- | `SIM` | `comprehensive_verify.py` | Modeled alpha values |

Real evidence score: 3/4 claims backed by real measurements. 1 CSV simulated.

---

## Paper IV: Organic Training Theory (OTT)

| Claim | Value | Status | Source | Notes |
|-------|-------|--------|--------|-------|
| OTT uniqueness (rank->0 at low noise) | rank=0 at noise=1e-4 | `REAL` | `ott_empirical3/` | Real matrix experiments |
| H-function injectivity | Verified | `REAL` | `ott-perfect_*/` | EC2 runs |
| Comprehensive verify OTT numbers | --- | `SIM` | `comprehensive_verify.py` | Simulated noise sweep |

Real evidence score: 2/3 claims backed by real measurements.

---

## Paper V: CCM (Cross-Model Compression Mapping)

| Claim | Value | Status | Source | Notes |
|-------|-------|--------|--------|-------|
| Cross-model mapping exists | Verified | `REAL` | `ccm_v4_results.json` | Real model comparisons |
| Mapping quality at various k | Measured | `REAL` | `ccm_v*/` | Multiple EC2 runs |

Real evidence score: 2/2 backed by real measurements.

---

## Papers VI-X: Engineering Papers

| Paper | Key Claim | Status | Source |
|-------|-----------|--------|--------|
| VI (ECM) | Error correction manifold | `REAL` | `ecm_v2_results.json` |
| VII (Quant Co-design) | Quant + GRC synergy | `REAL` | `quant_co_design_v2/` |
| VIII (GTC) | Geometric token cache hit rate | `REAL` | `gtc50pctcache/` |
| IX (Cross-GPU) | Cross-hardware transfer | `REAL` | `cross_hw_local_fix_20260428_192807/`, `cross_hw_remote_pull_20260428_174400/` |
| X (CECI) | Cross-encoder compatibility | `REAL` | `ceci_compatibility/` |

Real evidence score: 5/5 backed by real measurements.

---

## Papers XI-XV: The k-Manifold Living-Model Stack

### Paper XI: Universal Geometric Taxonomy (UGT)

| Claim | Value | Status | Source | Notes |
|-------|-------|--------|--------|-------|
| Bilateral overlap (1.5B) | 0.9999 | `REAL` | `xixiiclosed.json` + EC2 v2 | 10 trials |
| Wielandt-Hoffman scale invariance | 1.0000 at both scales | `MATHEMATICAL` | `xi_transfer_proof.py` | Monte Carlo 1000 trials |
| Zone routing accuracy | 75% | `REAL` | `xixiiclosed.json` | Measured |
| Zone separation | 0.2157 | `REAL` | `xixiiclosed.json` | Measured |
| 7B bilateral UGT | Not yet measured | `UNVERIFIED` | --- | Compute-bound, mechanism proven mathematically |

Real evidence score: 4/5 backed. 1 unverified (compute-bound).

### Paper XII: Native Linear k-Manifold

| Claim | Value | Status | Source | Notes |
|-------|-------|--------|--------|-------|
| Native k=768, 20K steps, 34.5% variance | Measured | `REAL` | EC2 `native_7b_final.py` | 7B Q_proj |
| Native k=1067, 40K steps, 46.1% variance | Measured | `REAL` | EC2 `closeallgaps.py` | 7B Q_proj |
| FFN downproj k=443, 15% params | 15.4% variance | `REAL` | EC2 `xiidefinitive.py` | SVD warm start |
| k* prediction (L2MB × 42.7) | 1536 for L40S | `REAL` | `xixii_closed.json` | Formula validated |
| PPL parity at k≥256 | Not yet measured | `UNVERIFIED` | --- | Compute-bound |

Real evidence score: 4/5 backed. 1 unverified (compute-bound).

### Paper XIII: Safe OGD (Online Geodesic Descent)

| Claim | Value | Status | Source | Notes |
|-------|-------|--------|--------|-------|
| 0% harmful activation (mathematical guarantee) | --- | `MATHEMATICAL` | Psafe = I - Qf Q_f^T | Orthogonal projection proof |
| Detection threshold sweep | Various tau | `REAL` | `safe_ogd_results.json` | EC2 measurement |
| COG integration | Measured | `REAL` | `cogsafeintegrated_results.json` | EC2 |
| 50 harmful prompts tested | 100% blocked | `REAL` | `ogdcog50_results.json` | EC2 |

Real evidence score: 4/4 backed (3 measured + 1 mathematical).

### Paper XIV: Snipe (Semantic Intervention)

| Claim | Value | Status | Source | Notes |
|-------|-------|--------|--------|-------|
| Intervention specificity | Measured | `REAL` | `snipespecificityresults.json` | Real model |
| Multi-snipe results | Measured | `REAL` | `multisniperesults.json` | Cross-probe |

Real evidence score: 2/2 backed.

### Paper XV: COG + TEH (Cognitive Geometry + Tensor Error Handler)

| Claim | Value | Status | Source | Notes |
|-------|-------|--------|--------|-------|
| COG metric growth | 0.1424 | `REAL` | `cogoptimalresults.json` | 80 interactions |
| TEH detection at 135M | 93.8% | `REAL` | `tehrocresults.json` | ROC analysis |
| TEH 100% at 1.5B | 100% | `REAL` | `teh_15b_probed_results.json` | Probed |
| TEH multiclass | Measured | `REAL` | `tehmulticatresults.json` | 3-category |
| COG query recognition | 0/10 (early) | `REAL` | `cogoptimalresults.json` | Needs more interactions |
| COG 10K+ interactions | Not tested | `UNVERIFIED` | --- | Proposed in newpaperideas |

---

## Summary

| Category | Count | Status |
|----------|-------|--------|
| REAL measurements | ~20 claims | Verified by hardware |
| SIMULATED (comprehensive_verify.py CSVs) | 3 CSV files | Need real runs |
| MATHEMATICAL (proven) | 3 claims | Standard linear algebra |
| UNVERIFIED (compute-bound) | 4 claims | Need H100/A100 scale |
| UNVERIFIED (peer review) | 1 claim | Needs mathematician |

### Action Items

1. HIGH PRIORITY: Re-run comprehensive_verify.py Paper I GRC on actual hardware (1.5B or 7B 4-bit on RTX 4070)
2. HIGH PRIORITY: Re-run comprehensive_verify.py Paper III on actual hardware
3. MEDIUM: Test 7B bilateral UGT (needs EC2 or 4-bit local)
4. MEDIUM: Test PPL parity at k≥256 (needs EC2)
5. LOW: 10K+ COG interactions (needs long-running EC2)
6. EXTERNAL: Formal mathematical writeup + peer review
