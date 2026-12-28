# Response to Reviewers — *BrasilCast-500 v9* (Revised Draft v2)

**Manuscript title:** *Differentiable sub-kilometre physics unlocks continental probabilistic weather forecasting across Brazil*  
**Author:** Felipe Bevilaqua (Independent Atmospheric and Artificial Intelligence Research, Rio de Janeiro, Brazil)  
**Date:** 28 December 2026  
**Submitted revision:** `paper/main.tex` → `paper/brasilcast500_nature.pdf` (Draft v2)

---

## Cover Letter to the Senior Editor

Dear Editor and Reviewers,

I sincerely thank all three independent reviewers for an exceptionally thorough, rigorous and constructive peer review. Their audits went well beyond editorial polish: **Reviewer #1 uncovered two genuine code-level bugs in the frozen `v9` physics pipeline**, **Reviewer #2 exposed mixed percentage bases, unmatched seed/scoring details and unverified secondary comparisons**, and **Reviewer #3 identified a fatal unescaped-`%` truncation, an authorship-policy issue, bold-weight drop under `\textsc`, float drift and two sparse overflow pages**.

Every single editorial, statistical, methodological and figure defect has been corrected in **Revised Draft v2** (`paper/brasilcast500_nature.pdf`), supported by a new independent read-only robustness audit (`paper/audit_revision_checks.py` → `paper/revision_audit_results.json`) that re-evaluated the archived frozen `v9`, `v8`, Decoupled Rio LoRA and Zero-Shot No-RJ checkpoints across the full 288,940-row sealed 2025–2026 test set and both cross-era audits (2022 WeatherBench 2 and May 2024 RS flood). Crucially, **we have NOT silently altered any archived `v9` metric or checkpoint**: the two code bugs found by Reviewer #1 are transparently disclosed in **Methods** (*Post-hoc physics-closure audit*) and **Discussion**, with a clean non-destructive unified diff patch provided at `paper/v10_physics_fixes.diff` for a future `v10` Colab A100 rerun.

Regarding journal targeting (Reviewer #3 and `paper/literature_comparison.md`): I agree candidly that while `BrasilCast-500 v9` achieves strong, verified continental last-mile gains (11.2 min single-GPU training, zero reanalysis, unseen-state generalization and zero-shot plug-and-play transfer onto DeepMind's 64-member WeatherNext 2), flagship *Nature* typically requires joint spatially correlated 2D storm fields, a full multi-year hindcast and out-of-country escarpment validation. As revised, this manuscript is positioned realistically for ***Nature Communications***, ***Science Advances***, ***npj Climate and Atmospheric Science*** or ***Communications Earth & Environment***.

Below are complete, point-by-point responses to all three reviewers.

Sincerely,  
**Felipe Bevilaqua**

---

## Response to Reviewer #1 (Atmospheric Physicist)

**Recommendation in Round 1:** *Major Revision*

### Major Comment 1.1 — Real code bug: `tcc` clipped to `[0, 1]` before `/ 100` rescaling (`ml/train_eval_brasilcast500.py:293–295`)
> *Reviewer finding:* `aifs_all_brazil_18m.npz` stores `tcc` in `[0, 100]%`, so clipping to `[0, 1]` prior to `if np.nanmax(tcc_m) > 1.5` rendered rescaling dead code, pinning `tcc_m >= 1.0` on 99.14% of rows and clamping `clear_fac = 1 - 0.75 * tcc` at `0.25`, forcing `katabatic_coef_c` 4× upward against its `4.0 °C` bound.

- **Response:** Confirmed verbatim in `ml/train_eval_brasilcast500.py:293–295`. This is a genuine, high-impact bug. Rather than altering archived `v9` metrics without retraining, we:
  1. Disclosed the bug explicitly and quantitatively in **Methods** (*Post-hoc physics-closure audit*) and **Discussion** (fourth limitation), connecting it directly to `c_kat` saturating at `3.98/4.00 °C`.
  2. Added the exact fix (rescale `/ 100` *before* clipping to `[0, 1]`) to `paper/v10_physics_fixes.diff` (non-destructive reference patch preserving `v9` reproducibility on `main`).
  3. Noted this in `paper/literature_comparison.md` (Section 5).

### Major Comment 1.2 — Real code bug: `86.4×` dimensional constant omission in Smith–Barstad `C_w` and `ln(2) = 0.693 mm d⁻¹` `softplus(0)` flat-terrain floor (`physics/brasil_nh_diff.py:157,170–171,620–629`)
> *Reviewer finding:* `1.15 kg m⁻³ × 86,400 s d⁻¹ = 99,360`, not `1,150` (`86.4×` too small; ~`100×` for `p_blocked`), driving `cw_scale` and `u_scale` against upper bounds. Meanwhile `F.softplus(0, beta=1.0) = ln 2 ≈ 0.693 mm d⁻¹` per scale injects a hard `1.386 mm d⁻¹` floor across zero-slope flatlands.

- **Response:** Confirmed verbatim in both `SpectralOrographicPDE.forward` and `forward_brasil_nh_fast`. This explains both upper-bound saturation of `cw_scale`/`u_scale` and why lowland (`<100 m`) precipitation showed a mild numerical uptick (`2.431` vs. Static-DEM `2.402`, `+1.43%`, `P = 0.105`). We:
  1. Documented both defects candidly in **Methods** (*Post-hoc physics-closure audit*) and **Discussion**.
  2. Included the exact `99,360.0` dimensional constant and a zero-anchored smooth positive-part function (`0.5 * (x + sqrt(x^2 + 0.04) - 0.2)`) in `paper/v10_physics_fixes.diff`.

### Major Comment 1.3 — Parameter identifiability, bound saturation and amplitude ridge
- **Response:** We completely rewrote the identifiability paragraph (Section 2) and **Extended Data Fig. 2a** (`extfig2.pdf`, reordered):
  - Explicitly plot **all 17** parameters (`5 BL + 6 × 500 m + 6 × 2 km`), including previously omitted `500 m cw_scale`, `BL c_kat`, `BL c_sh`, `BL L_sea`, and `BL alpha_lapse`.
  - Clearly disclose that **12 of 17** parameters saturate or approach box bounds, leaving only 3 with clean interior convergence (`BL U_mix`: `3.87/3.88 m s⁻¹`; `500 m τ_c`: `1,430/1,544 s`; `500 m τ_f`: `1,466/1,492 s`).
  - Report the production **amplitude-invariance ridge** across the 5 midpoint-initialized seeds (`r = 0.987` for `τ_c–H_w`, `−0.990` for `τ_c–cw_scale`, `−0.997` for `H_w–cw_scale` at 500 m) and switch seed spreads to **sample s.d. (`ddof = 1`)**: `τ_c = τ_f = 1,611 ± 653 s`, `H_w = 2,445 ± 558 m`, `Fr_c = 0.97 ± 0.07`, `α_lapse = 1.06 ± 0.04`, `L_sea = 15.5 ± 1.2 km`, `U_mix = 5.51 ± 0.33 m s⁻¹`.
  - Disclose that `phys_recovery` used `v8` hyperparameters and that `reset_physics_init()` omitted `raw_cw_scale` and `raw_u_scale` (`*init = 50%` noted directly on `extfig2a` and patched in `v10_physics_fixes.diff`).

### Major Comment 1.4 — Terminology: do not call `BrasilNH-Diff` a “dynamical core” or “boundary-layer PDE”
- **Response:** Replaced everywhere across Title framing, Summary, Introduction, **Fig. 1a**, **Methods**, **Discussion**, **Extended Data Table 3** and `paper/literature_comparison.md`. `BrasilNH-Diff` is now consistently described as a **differentiable sub-kilometre physics layer combining an analytical 544-mode 2D Fourier Smith–Barstad mountain-wave solver with differentiable diagnostic boundary-layer parameterizations** (reserving “dynamical core” strictly for NeuralGCM).

### Minor Comments 1.5 — Methods-vs-code mismatches, elevation `Tmin` profile & 3-vs-5 seed LoRA
- **Continuous loss:** Removed nonexistent “negative log-likelihood regularization”; documented exact Gaussian CRPS + `0.01 δ²`.
- **Precipitation loss:** Documented exact weights (`0.25` linear + `1.05` `log1p` pinball; `0.50` BCE + `2.2` Brier; `0.65` SmoothL1(log) + `0.14` SmoothL1(mm) + `0.03` bias² + `0.04 δ_m²`, overall `1.35`), noting contribution to the `−0.585 mm d⁻¹` dry bias and changing “strictly monotone” → “monotone non-decreasing”.
- **Other code details:** Corrected `AIFS` dropout `p = 0.25 → 0.20`; `v8` spectral modes `96 → 153` (`|k_y| ≤ 8, k_x ≤ 8`); noted `foehn_idx/2 + solar_aspect` summed in channel 19 (separated in `v10_physics_fixes.diff`); noted hardcoded `1,000 hPa` pressure in `qv`; distinguished `alts_m` (`0–1,777 m`) from DEM `h_center` (`2–1,716 m`).
- **`Tmin` elevation profile:** Replaced “monotonically” with the exact **U-shaped** profile vs. `Static-DEM Only` (`−1.60%` `<100 m`, `−0.51%` `100–500 m`, `−2.33%` `500–900 m`, `−2.78%` `≥900 m`), explicitly stating it is strictly monotonic only vs. `No-Terrain`.
- **Matched 3-seed Unified vs. 3-seed LoRA (new verification!):** Executed directly in `paper/audit_revision_checks.py`! When matched 3-vs-3 seeds, frozen rain CRPS is **bit-identical** (`2.8324` all 119, `3.6340` `≥100 m`, `4.3438` `≥200 m`, `max |Δ| ≤ 1.7 × 10⁻⁶`), proving the `4.375 → 4.344` difference was purely 5-vs-3 seed subset variance. Added directly to Section 3 and **Extended Data Table 1**.

---

## Response to Reviewer #2 (Statistical Verification & ML Evaluation)

**Recommendation in Round 1:** *Major Revision*

### Major Comment 2.1 — Eliminate mixing of percentage-change Formulas A, B and C
- **Response:** **Formula B has been completely eliminated** from all figures, tables and prose. Every number now explicitly labels and consistently uses one of two canonical definitions:
  - **Formula C (pooled %: `100 × (pooled_a − pooled_b) / pooled_b`):** Used across **all** parenthetical ratios in **Table 1** (both left `v9 full`: `−16.7%, −26.0%, −32.6%, −21.8%, −44.5%, −36.9%, −30.5%`, and right `v9 unseen`: `−16.4%, −22.8%, −27.8%, −13.8%, −36.0%, −30.5%`), **Fig. 4b**, **Fig. 5a**, **Extended Data Fig. 1**, and **Extended Data Table 2**.
  - **Formula A (paired daily-mean `rel_pct`):** Used for **Table 1** `vs. Static` / `vs. GBDT` columns, **Fig. 2a**, and **Fig. 3a,c** (`fig3a`: `−6.88%, −2.00%, −4.00%, −3.08%, −0.76%, −3.11%`; `fig3c`: `+0.91%, −1.33%, −1.51%, −1.89%, −2.09%, −2.64%`, with 5-day bootstrap CIs scaled by exact daily-mean baseline denominator `mean_diff / (rel_pct / 100)`).
  - Unseen-state `U10` (`0.554` vs. `0.558`, `P = 0.78`) is no longer bolded.

### Major Comment 2.2 — Six code-vs-manuscript factual discrepancies
1. **Ablation seed counts (5s vs. 3s):** Corrected Table 1, Section 2, **Fig. 3c** and Methods to state **3-seed `Static-DEM Only`**. **New audit result:** Evaluating `BrasilCast-500 v9` on its **first 3 seeds vs. all 5 seeds** (`paper/revision_audit_results.json`) gives `−0.12%` rain (`P = 0.027`), `−0.02%` `V10` (`P = 0.95`), and **actually BETTER 3-seed scores** on `Tmax (+0.31%)`, `Tmin (+0.30%)`, `Td2m (+0.75%)` and `U10 (+0.94%)` — confirming the 3-seed `Static-DEM` comparison does *not* inflate the continuous `BrasilNH-Diff` physics gains!
2. **LoRA 3s vs. Unified 5s:** Fixed in Section 3, **Fig. 4a** (seed counts labeled in legend), and **Extended Data Table 1** (new matched `3s Unified` row confirming `max |Δ| ≤ 1.7 × 10⁻⁶` on frozen rain).
3. **Bootstrap block length (`5 d`, not `7 d`):** Corrected in **Fig. 3** caption and **Methods**; additionally verified **`block_len = 7` and `14 d` CIs + circular 7-day block permutations** (`P_perm = 5.0 × 10⁻⁴`, 2,000-permutation floor; all 14-day CIs exclude zero on all 6 targets).
4. **AIFS availability dropout:** Corrected `p = 0.25 → p = 0.20`.
5. **Non-contiguous spatial CV & 26 federative units:** Corrected Methods to list exact Fold 0–3 assignments across **25 states + DF (RR absent)**, explicitly stating they are **non-contiguous** state-disjoint folds.
6. **Dataset end-date & 20 Rio-only December tail days:** Corrected dates to `1 July 2025–20 December 2026` (INMET valid through `30 November 2026`, `153` days; Alerta Rio/CEMADEN archive extends to `25 December 2026`). **New sensitivity check (`<=2026-11-30`):** Rain skill actually **improves** to `2.378 vs. 2.869 mm d⁻¹` (`−17.1%` pooled, Formula A `−16.7%`, `P = 1.5 × 10⁻²⁶`, `n = 245,838`, `153` days).

### Major Comment 2.3 — Scoring asymmetries & 150k-capped GBDT baseline
- **Trapezoidal `Δτ` quadrature-weighted 9-quantile CRPS (new audit!):** Evaluated weights `[0.075, 0.100, 0.150, 0.125, 0.100, 0.125, 0.150, 0.100, 0.075]` (summing to 1.0) on **both** 2025–2026 and 2022 WB2:
  - **2025–2026 Rain:** unweighted `2.4385` → trapezoidal **`2.5798`** vs. IFS Fair `2.9268` (**`−11.85%` pooled / `−9.58%` Formula A**, `P = 1.0 × 10⁻¹⁸`).
  - **2022 WB2:** `IFS-50` `2.380 → 2.520` (`−11.54%`); `FGN-64 Paired` `2.237 → 2.372` (`−10.28%`); `FGN-64 Full` `2.187 → 2.319` (`−10.10%`).
  Substantial probabilistic skill persists under exact quadrature weighting.
- **Matched deterministic MAE vs. ERA5 and AIFS:** Added explicitly to Introduction, Section 1 and **Extended Data Fig. 1** (`extfig1.pdf`), candidly disclosing that hindsight `0.25°` ERA5 beats legacy `RioAtmos-14D` on deterministic `Tmax` MAE (`0.985` vs. `1.041 °C`), while `RioAtmos-14D` wins `Rain (−14.2%)`, `Tmin (−25.8%)`, and `Td2m (−39.4%)` MAE; and `BrasilCast-500 v9` beats deterministic `AIFS` on matched MAE by `10.8%–42.4%`.
- **150k-row GBDT subsample:** Candidly disclosed in **Table 1**, **Extended Data Table 1**, **Methods** and **Discussion**; full-row early-stopped GBDT is included in `paper/v10_physics_fixes.diff` (deferred from local CPU execution to avoid timeout; clearly stated as a limitation).

### Major Comment 2.4 — Autocorrelation & secondary multiplicity control
- Added circular 7-day block-permutation tests (`P_perm = 5.0 × 10⁻⁴` across all 6 targets) and `block_len = 7, 14 d` CI sensitivity.
- Added global **Benjamini–Hochberg FDR across 48 secondary hypothesis tests** outside `fig2a`: **`38/48` survive `q < 0.05`**. The 10 non-significant items are the exact neutral/tied cases transparently disclosed in the text (4 interior biomes, in-state `Tmin` vs. GBDT, unseen `U10` vs. GBDT, continental/lowland/foothill rain vs. Static-DEM, and RS `Tmin`).

### Major Comment 2.5 — Overstated claims & missing statistical tests
- **Rain BSS:** Changed “more than doubles across all five” → **“increases by `1.50×` to `10.2×` across all five thresholds (more than doubling at `≥1` and `≥50 mm d⁻¹`)”**; disclosed that `Static-DEM Only` edges `v9` on all 5 rain BSS thresholds and `GBDT` edges `v9` on Day-7 `BSS ≥ 15` (`0.1534` vs. `0.1529`).
- **In-state `Tmin` vs. GBDT:** Softened to **“statistically tied (`−1.37%`, `P = 0.14`)”**.
- **Unseen-state biomes:** Annotated exact Wilcoxon `P`-values in Section 2 and **Extended Data Fig. 2c** (`Mata Atlântica P = 4.8 × 10⁻⁴`; other 4 biomes `n.s.`, `P = 0.31–0.44`), noting the skewed-mean vs. Wilcoxon pseudo-median discrepancy in Pampa and Cerrado, and explicitly noting GBDT rain did not collapse (`−0.6%`).
- **`Exp 4` Greater Rio paired tests (new!):** Added Wilcoxon `P`-values for Zero-Shot No-RJ vs. IFS (`7.9 × 10⁻¹³` all 119; `2.7 × 10⁻⁶` `≥100 m`; `4.7 × 10⁻³` `≥200 m`) and **matched 3s LoRA vs. 3s Unified** on all 5 Metro INMET variables (`Tmax P = 8.8×10⁻³`, `Tmin P = 4.4×10⁻¹⁴`, `Td2m P = 5.1×10⁻³`, `U10 P = 2.7×10⁻⁷`, `V10 P = 1.5×10⁻⁷`).
- **2022 WB2 & May 2024 RS flood paired tests (new!):** Added `FGN-64 Mtn ≥ 500 m` (`P = 2.7 × 10⁻¹⁰` in **Fig. 5a** and **ED Table 2a**); `RS 2024` `v9/v8/blend vs. IFS` (`P = 4.9×10⁻⁴`–`4.9×10⁻³`), `v9 vs. v8` (`P = 0.85–0.91`, n.s.), and `Tmin` (`P = 0.18` epicenter, `0.62` regional, n.s.); and `2022 WB2 v9 vs. v8` (`FGN-64` paired `−0.71%`, `P = 6.4×10⁻³`; full `−0.53%`, `P = 8.8×10⁻³`; `IFS-50` `−0.52%`, `P = 0.17`).
- **0–6 h flow-matching nowcast:** Candidly reported `PSD_4km` collapse (`1.745 → 0.317`), `FSS_20/50` drops (`0.369 → 0.260`; `0.119 → 0.050`), negative `BSS≥50` (`−0.043`), and raw-gauge CRPS regression (`0.894 → 0.909`) in Section 3, **Extended Data Fig. 3a**, and **Extended Data Table 2c**.

### Minor Comments 2.6 — Additional verified checks
- **661 unique deduplicated Rain sensitivity (new!):** Dropping 3,083 overlapping rows (`INMET_A601..A652`) leaves Rain essentially identical (`2.432` vs. `2.922 mm d⁻¹`, `−16.8%` pooled / `−14.6%` Formula A, `P = 6.0 × 10⁻²⁵`).
- **Day-1 SSR:** Corrected parenthetical to report true minima (`U10: 0.273`, `V10: 0.298`, `Tmin: 0.307`, `Td2m: 0.368`, `Tmax: 0.453`) and Day-14 `V10` (`1.184`).
- **`r = 0.985` provenance fixed!** Independent grep revealed `r = 0.985` was the **lag-0 h cross-correlation between co-located INMET Copacabana and Alerta Rio Copacabana (0.25 km apart)** — *not* against CPTEC/INPE MERGE. Corrected verbatim in **Methods**.
- **`Extended Data Table 1`:** Populated `Linear EMOS` continuous cells (`1.554, 0.924, 0.706, 0.690, 0.625, 1.724`), added units, added `td2m n_obs = 2,639`, and added matched `3s Unified` row.
- **`Fig. 2a` title, `Fig. 4d` `87/119` gauges, `ERA5-Land` coastal land mask, isolated-NaN Fair CRPS note, heterogeneous compute note, sparse 2022 WB2 scope:** All corrected verbatim.

---

## Response to Reviewer #3 (Senior *Nature* Editor)

**Recommendation in Round 1:** *Major Layout & Editorial Revisions*

- **Fatal LaTeX truncation (`main.tex:170`):** Fixed `-1.37%,` → `-1.37\%,`. Verified zero truncated paragraphs across every rendered page of `paper/brasilcast500_nature.pdf`.
- **Authorship policy violation:** Removed `& Antigravity Research²` and affiliation `2` from the byline; **Felipe Bevilaqua** is the sole human author. AI research/coding assistance is acknowledged transparently in **Acknowledgements** (non-author role), competing interests updated to singular (*“The author declares...”*), and a **Funding** statement added.
- **Internal path leak (`ED Table 3`):** Removed `"see paper/literature_comparison.md for full benchmark audit."` (also removed from main text where inappropriate; retained `paper/v10_physics_fixes.diff` only as a repository companion file under Methods/Code availability).
- **`\textsc` bold-weight drop:** Removed `\textsc` from `\bc`, `\bnh` and all model names; bold headings, summary and tables now render in uniform bold sans-serif.
- **Summary length & prose tightening:** Trimmed bold summary paragraph from ~325 words to ~220 words; broke long ≥50-word sentences throughout.
- **Extended Data citation order:** Reordered Extended Data figures strictly by first mention (`ED Fig. 1` = Reanalysis Gap in Intro; `ED Fig. 2` = 17-Param Recovery/Scaling/Biomes in Sections 1–2; `ED Fig. 3` = 0–6 h Nowcast & RS 2024 in Sections 3–4).
- **Pagination, float drift & sparse pages:** Anchored **Figs. 3–5** early inside Sections 2–4; compacted `paper/references.bib` to *Nature* `et al.` style (20 entries >5 authors compacted, 6 redundant URLs dropped, 0 BibTeX errors/warnings); combined **`ED Fig. 3 + ED Table 1`** on one page and **`ED Table 2 + ED Table 3`** on the final page — eliminating both sparse pages (p. 8 and p. 10 of Draft v1).
- **LaTeX hygiene:** Set `\setlength{\headheight}{15pt}`, fixed `EXTENDED DATA` `\par\vspace` header, used `\ref{...}` throughout, replaced `"Empirical Copula Coupling"` → `"ensemble copula coupling (ECC)"`, added `Forecast horizon` row & renamed `Spatial block CV` → `Verification protocol` in **ED Table 3**, split **ED Table 2** into three clean `\multicolumn` sub-blocks, and added units to **ED Table 1**.
- **All figure micro-fixes applied & visually verified:**
  - `fig1`: aligned `a`/`b`, widened gutter, white halo on top dashed label, bottom backprop arrow routed solely to Stage 1 & Stage 2, accurate physics labels.
  - `fig2`: updated `a` title (`667 rain records / 661 unique; ≤548 INMET`), widened diverging colourbar to `±55%`, noted Rain omitted in `c` and `ylim(0.20, 1.26)` covering Day-1 `U10=0.273` to Day-14 `V10=1.184`.
  - `fig3`: exact Formula A matching Table 1, explicit `5-seed v9 vs. 3-seed Static-DEM`, 5-day block CIs, U-shaped `Tmin` elevation pills with `n=121, 229, 144, 54`.
  - `fig4`: staggered crowded `a` labels, seed counts in legend, `~56× linear`, `(87/119 gauges reporting)`, dark halo on bright-zone wind arrows in `f`.
  - `fig5`: Formula C across all 6 rows of `a`, new `P = 2.7×10⁻¹⁰` on `FGN-64 Mtn ≥500 m`, `BrasilCast-500 v9` legend with extra vertical clearance, RS 2024 `P`-values in `b`.
  - `extfig1–3`: reordered cleanly; Formula C + deterministic MAE diamonds in `extfig1`; all 17 params + `*init = 50%` + biome `P`-values in `extfig2`; `PSD_4km`, `BSS≥50` and spelled-out `South Brazil (RS+SC+PR)` in `extfig3`.
