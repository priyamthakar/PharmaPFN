# ARCHITECTURE AND PRIORS — ReleasePFN

## 1. Dual-Level Measurement Tokenization & Raw Query Invariance

Each row passed into `ReleasePFN` represents a single `(formulation, timepoint)` observation:

$$
x_{i} = \Big[\, \underbrace{f_1, \dots, f_{D_{\text{form}}}}_{\text{static formulation features}}, \quad \underbrace{\log(1 + t_i)}_{\text{single invariant time coordinate}}, \quad \underbrace{\mathbb{I}[\text{same formulation}], \; \mathbb{I}[\text{same group}], \; c_{\text{curve}}}_{\text{3 metadata columns (`n\_meta\_cols=3`)}} \,\Big]
$$

- **Why `t_norm` was dropped:** Any query-dependent normalization horizon (`t / max(t_query)`) would leak the future query grid into predictions and break query-set invariance. Using exclusively `log1p(time_days)` ensures every future query prediction is strictly independent of all other query timepoints (tested directly by permuting, isolating, and appending extreme future timepoints).
- **Context vs. Query Standardization (`NaNAwareFeatureEncoder`):** Mean and standard deviation of the static formulation features plus `log1p(time_days)` are computed **strictly across valid (`ctx_valid=True`) context rows**. The final `n_meta_cols = 3` structural flags (`same_formulation_flag`, `same_group_flag`, `curve_code`) bypass context z-scoring. Missing features (`NaN`) are masked with an explicit observation indicator `(value, is_missing)` and projected to `d_model`.
- **Target Conditioning (`TargetEncoder`):** Context rows receive context-standardized `y_ctx` alongside `is_observed`; query rows receive `0` with `is_observed = 0`.

---

## 2. Alternating-Attention Backbone & Block-Causal Masking

`ReleasePFNModel` stacks `num_layers` of `AlternatingAttentionBlock`:

1. **Between-Feature Attention:** Within each row `(B*R, C+1, D)`, formulation descriptors, `log1p(time_days)`, curve metadata, and target token interact freely.
2. **Split Block-Causal Between-Row Attention:** Keys and values are sliced strictly to valid context tokens (`hr_ctx = hr[:, :split_idx, :]` masked by `ctx_valid`). Query rows **never** attend to one another and never influence context representations. On fixed-shape inference paths (e.g., padded or chunked uniformly), mathematical independence holds across query sets; note that GPU kernel summation order can vary sub-ULP rounding across differing tensor batch/length shapes unless fixed-shape execution is used.

---

## 3. Immutable Episode Scaffold & 2×2 Matched Factorial Prior

Every synthetic episode `(base_seed, episode_idx)` constructs an **immutable `EpisodeScaffold`** from independent `hashlib.sha256`-keyed RNG substreams (`covariates`, `groups_and_curves`, `missingness`, `time_grids`, `k_early`, `generic_params`, `kinetics_params`, `shift_params`, `noise_innovations`). Kinetics and simulated group/assay-shift toggles are applied *after* scaffold generation so all four factorial arms share bitwise-identical covariates, missingness masks, curve-level packed context (`<= max_ctx_len - 5` source rows + 5 reserved target slots), sampling times, `k_early`, and `ctx_valid` masks, and shift-on/off pairs share identical unshifted latent trajectories:

| Arm | `enable_kinetics` | `enable_assay_shift` | Description |
|---|:---:|:---:|---|
| `generic` | `False` | `False` | 100% generic zero-anchored smooth monotone spline SCM; unit assay factors, homoscedastic noise |
| `kinetics_only` | `True` | `False` | Domain mechanistic mixture (Families 1–4); unit assay factors |
| `assay_shift_only` | `False` | `True` | 100% generic monotone spline SCM + simulated group/assay shift & recovery scaling |
| `full` | `True` | `True` | Domain mechanistic mixture + simulated group/assay shift (**primary flagship prior**) |

*(Because `DP_Group` represents drug–polymer chemistry rather than verified laboratory identity, Factor B is explicitly termed **simulated group/assay shift**.)*

### Four Zero-Origin Strictly Non-Decreasing Kinetic Families (`enable_kinetics=True`)

All latent release curves satisfy $F(0) = 0$ exactly and $0 \le F(t) \le 1$, driven by positive rates coupled to log-MW, LA/GA composition fraction $r/(1+r)$ (when $r > 0$; handling `0` explicitly), log-SA/V, and distinct initial D/M ratio vs. measured DLC:

1. **Family 1 (30%) — Biphasic Burst + Korsmeyer–Peppas Diffusion:**
   $$F(t) = b\big(1 - e^{-t/\tau_b}\big) + (1 - b)\big(1 - e^{-k_d t^n}\big), \qquad \tau_b \in [0.08, 0.5]\text{ d}, \; n \in [0.28, 0.89]$$
2. **Family 2 (30%) — Triphasic PLGA Autocatalytic Bulk Erosion:**
   Combines rapid surface burst, Fickian lag diffusion, and a **zero-anchored** autocatalytic logistic erosion term $\tilde{s}(t) = \frac{s(t) - s(0)}{1 - s(0)}$ where $s(t) = \sigma(\kappa (t - t_{\text{lag}}))$:
   $$F(t) = w_b(1 - e^{-t/\tau_b}) + w_d(1 - e^{-k_1 t^{0.5}}) + (1 - w_b - w_d)\,\tilde{s}(t)$$
3. **Family 3 (20%) — Zero-Origin Weibull Relaxation/Diffusion:**
   $$F(t) = 1 - \exp\!\big(-(t/\tau)^\beta\big), \qquad \beta \in [0.45, 2.2]$$
4. **Family 4 (20%, and 100% when `enable_kinetics=False`) — Zero-Anchored Monotone Spline SCM:**
   Monotonic piecewise-smooth spline over `log1p(t)` built from positive covariate-driven increments normalized to $[0, 1]$ at max grid horizon, guaranteeing $F(0) = 0$ and non-decreasing monotonicity.

### Separating Latent Release from Assay Recovery & Observation Noise

When `enable_assay_shift=True`, group-level shifts act only on positive rate/time scales ($\alpha_g = \exp(\eta_g)$), burst/parameter offsets (preserving $F(0)=0$), an assay recovery ceiling $F_{\max, g} \in [0.80, 1.07]$ (allowing realistic observed recoveries `> 1.0` matching Bannigan's `1.07` ceiling while keeping latent kinetics cleanly bounded in `[0, 1]`), and heteroscedastic measurement noise. When `enable_assay_shift=False`, $\alpha_g = 1$, $F_{\max} = 1.0$, and homoscedastic noise is added to the exact same unshifted latent trajectory.

---

## 4. Distributional Head, Whole-Curve PAVA & Conformal $f_2$ Bounds

- **Head (`FullSupportBarDistribution`, `full_support_half_normal_v2`):** Continuous piecewise-uniform interior density with half-normal tails supporting exact $O(J)$ CRPS, NLL, inverse-CDF quantiles `(q05, q50, q95)`, and MC sampling `sample()`.
- **Whole-Curve Monotonic Projection (`project_monotonic_release`):** Pool Adjacent Violators Algorithm (PAVA) applied post-hoc over the full predicted query grid. Reported explicitly alongside (never conflated with) the query-invariant raw predictor.
- **Regulatory-Style Similarity (`f2_all` vs. `f2_ema85`) & Group Conformal Bounds:** Primary `f2_all` scores all future points; `f2_ema85` implements strict `>` 85% truncation retaining the first crossing point and returning `NaN` when `< 3` points remain. Valid 90% trajectory-level lower bounds calibrate group-max nonconformity residuals across $m \ge 9$ disjoint calibration groups.
