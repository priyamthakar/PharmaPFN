# Architecture and Synthetic Priors — FormulationPFN

The implementation lives in `src/formulation_pfn/model.py`, `bar_distribution.py`, and `priors.py`.

## Pre-Execution Protocol Amendments (v2, frozen prior to GPU run)

- Use the matched **4.11M** model for `generic`, `mixture_only`, `batch_only`, and `full`. `07_a100_pilot_and_budget.py` calibrates a shared optimizer-step count `S` while reserving evaluation time. The **13.01M** flagship (`L=12, d=256, H=8, d_ff=1024`) is secondary and depends on spare budget after evaluations.
- Match `N_src`, `K`, `M` source labs, query count, lab assignments, study metadata, active feature permutations, and missingness across all four arms. Freeze mixture weights at **28/22/22/28%** in family order below, missingness at **0–10%, 10–50%, 50–80%**, and source lab bands at **2–8, 9–32, 33–128**. The batch-shared context length `S ∈ {128, 192, 256, 320}` equals `N_src + K`.
- The head is `FullSupportBarDistribution` (`full_support_half_normal_v2`) with true half-normal tails and exact $O(J)$ CRPS.
- Primary evaluation uses study-stratified `max_source_rows=256`. A cap of 1,500 is an optional long-context sensitivity. Active learning holds out an immutable `floor(n/2)` test set and compares paired MAE-vs-`K` AUC. RQ5 audits raw formulation hashes against packed feature hashes and reports the secondary mAb unseen-antibody holdout.

## 1. Model

Each episode has `N_src + K` labeled context rows followed by unlabeled target queries. The active raw features are permuted and padded to `max_features` with NaNs. A target-study indicator and reproducibly permuted study code in `[0, 1]` are appended at native scale.

The feature encoder standardizes each raw column using observed, valid context rows and clips standardized values to `[-100, 100]`. Missing raw values are represented by a zero and a missingness flag. The fallback standard deviation is 1 for fewer than two observations or variance below `1e-12`. An entirely missing context column has mean zero. Study metadata bypasses standardization, including at `K=0`. The target encoder computes moments on observed, valid context labels, projects standardized labels with an observation flag, and uses a zero value and flag for each query.

Each pre-normalized block applies feature self-attention within rows, context-only row attention within features, and a GELU MLP. Row attention uses valid context keys and values for every row. A final layer norm and MLP on the query target token produce component logits. Query masks exclude padded query targets from loss and scores.

### Distribution head

Softmax gives component masses. The $J-2$ interior components are uniform over intervals between the inner borders. Border locations come from equally spaced probabilities of a normal with scale 1.5, truncated at the reference endpoints −6 and +6. The outer components extend unbounded away from their adjoining interior borders, with half-normal scale equal to the reference outer width divided by the standard normal 75th percentile. The head computes NLL from the continuous density, including targets beyond the reference endpoints, and supplies the CDF, quantiles, mean, variance, and standard deviation.

The exact CRPS uses $E|Z-y| - \tfrac12 E|Z-Z'|$. The within-component terms use analytic expectations. For ordered, disjoint components the cross-component expectation uses the difference in component means. Prefix sums of probability and probability-weighted means evaluate the cross terms in $O(J)$ time. Regressor scoring applies the fitted context target scale to CRPS and adds the log scale to NLL.

### Model configs

| Config | Layers | Width | Heads | MLP width | Parameters | Role |
|---|---:|---:|---:|---:|---:|---|
| `smoke.json` | 4 | 128 | 4 | 256 | 0.85M | Pipeline sanity check |
| `dev_4m.json` | 8 | 192 | 6 | 512 | 4.11M | Primary four-arm comparison |
| `full_14m_10h.json` | 12 | 256 | 8 | 1,024 | 13.01M | Optional full-prior flagship |

## 2. Paired synthetic episode generator

A base seed and episode index seed independent layout, mechanism, source/support/query, lab, missingness, study-code, and feature-permutation streams. Changing query count or seed preserves context arrays and context metadata. The reported `realized_missing_frac` summarizes both context and query rows.

The default online iterable shares context length within each batch. It uses a length of 128, 192, 256, or 320 with probabilities 25%, 25%, 30%, and 20%. Each episode samples `K ∈ {0, 1, 2, 3, 5, 10, 20}` and has `N_src = S - K` plus 64 queries in the primary config. It samples 6–32 active raw features. The source lab bands have weights 40%, 35%, and 25%, renormalized for feasible bands. Each source lab receives at least one row. The target lab is a distinct lab even at zero shot.

### Mechanism families

| Family | Mixture weight | Generated response |
|---|---:|---|
| Simplex nanoparticle | 28% | Dirichlet-like composition from normalized gamma draws, with process covariates and an episode-level response mode for size, encapsulation efficiency, or charge |
| mAb rheology | 22% | Log viscosity with a concentration-dependent crowding denominator and interaction terms that depend on simulated excipients and molecular covariates |
| Biphasic potency | 22% | A sum of apparent pKa and log N/P optima, a Hill response with high-dose roll-off, and lipid-composition terms |
| Generic SCM | 28% | A shared latent projection and nonlinear MLP with 2–3 layers and sampled activations |

The generic SCM supplies 100% of episodes when `use_mixture_physics=False`. Each task samples its mechanism once and shares its coefficients across source, support, and query rows.

### Lab shift and missingness

With batch shift enabled, the family receives per-lab covariate location and scale draws. The observed outcome uses an affine lab calibration of the source-standardized latent response plus measurement noise. Disabling batch shift sets covariate locations and calibration offsets to zero and scales to one. This keeps underlying coefficients and row innovations paired. A final normalization uses observed context outcomes only.

Every arm independently reproduces the same paired missingness layout. The generator chooses a regime uniformly, draws a rate within its range, and combines lab-wide feature dropout with cellwise dropout. The missingness audit measures rates on active raw features before width padding.
