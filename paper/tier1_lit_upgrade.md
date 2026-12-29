# Tier 1 Literature Upgrade Pack — BrasilCast-500 v9

**Target files:** Drop-in LaTeX replacement blocks for `paper/main.tex` synchronized with the expanded `paper/references.bib` (60 verified entries: 34 existing + 26 new Tier 1 references).
**Macros preserved:** `\bc`, `\bnh`, `\unit{}` (`\newcommand{\bc}{BrasilCast-500}`, `\newcommand{\bnh}{BrasilNH-Diff}`, `\newcommand{\unit}[1]{\,\mathrm{#1}}`).
**Verification status:** All 26 added entries verified against primary publisher pages (AMS Journals, Copernicus GMD/ESSD, Project Euclid, Springer, Annual Reviews, NeurIPS Proceedings, NCAR, ECMWF) and arXiv; see metadata notes at the end of this document.

> **Important note on repository integrity:** `paper/main.tex` was NOT modified. Every quantitative claim about \bc\ \texttt{v9} below matches the archived manuscript verbatim.

---

## 1. Introduction — Drop-in Replacement (`paper/main.tex` L120–L126)

Replaces the opening four paragraphs (unheaded *Nature* Introduction) to engage:
- Modern operational global NWP (including ECMWF IFS Cycle 48r1 `9 km` ENS) and AI weather models.
- The 2004–2026 ML ensemble post-processing arc (EMOS → QRF → boosting → DRN → BQN → CNN/U-Net → Transformer PoET → GNN → post-hoc AI UQ & BoM IMPROVER + AIFS) and EUPPBench.
- Kilometre-scale ML limited-area / stretched-grid models (Graph-EFM, stretched-grid Anemoi/MET Norway) and generative/empirical downscaling reviews (Harris, CorrDiff, StormCast, Rampal, Sun).
- Consolidated dynamical downscaling and Brazilian regional NWP (WRF v4, BRAMS 5.2, Eta, Eta South America downscaling, 3 km WRF extreme rainfall over Rio de Janeiro).
- Cleanly integrates two of the three previously uncited `.bib` keys: **`raissi2019pinns`** and **`rozante2010merge`**.

```latex
Over the past decade, global medium-range weather prediction has accelerated through ensemble numerical weather prediction (NWP)---culminating in operational 9$\unit{km}$ global ensembles such as ECMWF IFS Cycle~48r1\cite{bauer2015quiet,lang2023ifs48r1}---and data-driven foundation models including FourCastNet\cite{pathak2022fourcastnet}, SFNO\cite{bonev2023sfno}, Pangu-Weather\cite{bi2023pangu}, GraphCast\cite{lam2023graphcast}, AIFS\cite{lang2024aifs}, GenCast\cite{price2025gencast}, Aardvark\cite{allen2025aardvark}, Aurora\cite{bodnar2025aurora} and Functional Generative Networks (FGN; WeatherNext~2)\cite{alet2025fgn}. Hybrid global frameworks such as NeuralGCM\cite{kochkov2024neuralgcm,yuval2026neuralgcmprecip} couple spectral primitive-equation dynamical cores to learned column parameterizations. Trained mainly on 0.25$^\circ$ ($\sim$28$\unit{km}$) ERA5 reanalysis\cite{hersbach2020era5}, these models now rival or outperform operational ensembles on upper-air fields at dramatically lower inference cost.

Yet weather hazards driving flood fatalities, heatwaves, wind dispatch and crop losses unfold below 1$\unit{km}$\cite{prein2015convection,ravuri2021dgmr,zhang2023nowcastnet}. Along Brazil's Atlantic escarpment (Serra do Mar and Greater Rio de Janeiro), terrain climbs over 1,000$\unit{m}$ within 5$\unit{km}$ of the coast, triggering sharp orographic rainfall, sea breezes, Foehn warming, urban heat islands and katabatic drainage---where even operational 3$\unit{km}$ regional numerical simulations exhibit sharp sensitivity to initial conditions and convective parameterization\cite{silva2022wrfmacae}. Verified directly against physical sensors rather than gridded or merged satellite--gauge analyses\cite{rozante2010merge}, even finalized hindsight 0.25$^\circ$ ERA5 exhibits severe surface errors---a \emph{reanalysis resolution gap} (\textbf{Extended Data Fig.~\ref{edfig:era5}}). Against Greater Rio's 119 rain gauges (83.5 active gauges$\unit{d^{-1}}$) and six metropolitan INMET stations (5.3 stations$\unit{d^{-1}}$), earlier-generation zero-hindsight Day-1 500$\unit{m}$ models (RioPointOroNet and RioAtmos-14D) cut hindsight ERA5 pooled CRPS by 35.8\% for rain ($P = 1.0 \times 10^{-16}$), 24.1\% for $T_{\max}$, 48.2\% for $T_{\min}$, 55.9\% for $T_{\mathrm{d2m}}$ and 44.2\% for 10$\unit{m}$ vector wind RMSE. Because probabilistic CRPS rewards calibrated spread over deterministic fields, we also checked matched deterministic MAE: hindsight ERA5 slightly beats RioAtmos-14D on $T_{\max}$ MAE (0.985 versus 1.041$^\circ$C), while RioAtmos-14D still lowers MAE by 14.2\% for rain (3.576 versus 4.167$\unit{mm\,d^{-1}}$), 25.8\% for $T_{\min}$ (0.864 versus 1.164$^\circ$C) and 39.4\% for $T_{\mathrm{d2m}}$ (0.487 versus 0.803$^\circ$C).

Bridging the $\sim$56$\times$ linear scale gap from 0.25$^\circ$ to 500$\unit{m}$ continentally poses a sharp trade-off across three established paradigms. First, consolidated dynamical downscaling and regional NWP---exemplified by WRF\cite{skamarock2019wrf}, Brazil's tropical-tuned BRAMS~5.2\cite{freitas2017brams} and the step-mountain Eta model widely deployed across South America\cite{mesinger2012eta,chou2014eta}---explicitly resolve mesoscale circulations, yet running convection-permitting ensembles to 14-day horizons over 8.5 million$\unit{km^2}$ remains computationally prohibitive\cite{prein2015convection}. Second, statistical and machine-learning (ML) post-processing\cite{gneiting2014probabilistic,vannitsem2021postprocessing}---spanning ensemble model output statistics (EMOS)\cite{gneiting2005emos}, quantile regression forests\cite{taillardat2016qrf}, nonhomogeneous boosting\cite{messner2017boosting}, distributional regression networks (DRN)\cite{rasp2018drn}, Bernstein quantile networks\cite{bremnes2020bqn} and systematic benchmarks such as EUPPBench\cite{schulz2022mlpp,demaeyer2023euppbench}, recently extended to convolutional\cite{horat2024subseasonal}, hierarchical ensemble transformer (PoET)\cite{benbouallegue2024poet} and graph neural network (GNN) architectures\cite{feik2024gnnpp} as well as post-hoc calibration of AI weather models\cite{trotta2025improver,buelte2026uq}---is inexpensive, but remains largely black-box, relies heavily on gridded analyses or multi-year reforecasts, and lacks explicit flow--terrain physics to generalize reliably beyond seen stations. Third, emerging regional ML limited-area models and super-resolution downscalers\cite{rampal2024downscaling,sun2024downscaling}---including stretched-grid global GNNs\cite{nipen2024stretched}, hierarchical probabilistic graph forecasters (Graph-EFM)\cite{oskarsson2024graphefm} and generative GAN or diffusion downscalers such as Harris \emph{et al.}\cite{harris2022stochastic}, StormCast\cite{pathak2024stormcast} and CorrDiff\cite{mardani2025corrdiff}---produce realistic kilometre-scale textures, yet depend on multi-year regional NWP simulation archives, dense radar composites or thousands of accelerator-hours, and face open out-of-distribution generalization and calibration challenges\cite{rampal2024downscaling,sun2024downscaling}.

Here we introduce \bc\ (\textbf{Fig.~\ref{fig:arch}a}), a unified continental differentiable-physics post-processor trained strictly on physical surface stations with zero reanalysis inputs, zero multi-year reforecasts and zero kilometre-scale NWP archives. Distinct from both soft-penalty physics-informed neural networks (PINNs)\cite{raissi2019pinns} and full global dynamical cores such as NeuralGCM\cite{kochkov2024neuralgcm}, its embedded physics layer (\bnh) embeds an analytical 544-mode two-dimensional Fourier Smith--Barstad linear mountain-wave solver\cite{smith2004orographic,barstad2005evaluation} at nested 2$\unit{km}$ and 500$\unit{m}$ grids alongside differentiable diagnostic boundary-layer parameterizations inside a regime-conditioned FiLM residual network\cite{perez2018film} (\textbf{Methods}). \bc\ trains in 11.2$\unit{min}$ on one NVIDIA A100 GPU, queries arbitrary 500$\unit{m}$ coordinates in seconds on CPU, generalizes to unseen Brazilian states and adapts locally via decoupled low-rank adapters\cite{hu2022lora}.
```

---

## 2. Discussion — Drop-in Replacement (`paper/main.tex` L247–L251)

Explicitly positions \bc\ against:
- Global foundation models & generative downscalers (GenCast, NeuralGCM, Aurora, CorrDiff).
- Consolidated operational/regional NWP (ECMWF Cycle 48r1 `9 km` ENS, WRF, BRAMS, Eta).
- Modern ML ensemble post-processing & AI-model uncertainty quantification (DRN, BQN, PoET, GNNs, BoM IMPROVER + AIFS, Bülte *et al.* 2026) and stretched-grid/LAM ML models (Graph-EFM, Nipen *et al.* 2024).
- Spatial correlation reconstruction via Ensemble Copula Coupling (ECC; Schefzik *et al.* 2013) and the Schaake shuffle (Clark *et al.* 2004) in Limitation #2.

```latex
\section{Discussion}

These findings outline a lightweight, observation-supervised complement to three prevailing forecasting paradigms for sub-kilometre prediction across complex terrain (\textbf{Extended Data Table~\ref{edtab:lit}}). Rather than competing with global foundation models (GenCast\cite{price2025gencast}, NeuralGCM\cite{kochkov2024neuralgcm,yuval2026neuralgcmprecip}, Aurora\cite{bodnar2025aurora}), stretched-grid or hierarchical graph LAMs\cite{nipen2024stretched,oskarsson2024graphefm} or generative WRF emulators (CorrDiff\cite{mardani2025corrdiff}, StormCast\cite{pathak2024stormcast}) to integrate the atmosphere or synthesize radar-like fields, \bc\ operates as a model-agnostic physics-embedded last mile. Training requires 0.187 A100-hours---roughly four to five orders of magnitude fewer \emph{heterogeneous} accelerator-hours than GenCast ($\sim$3,840 TPUv5-h) or CorrDiff ($\sim$21,504 GPU-h), and a small fraction of the operational HPC budgets demanded by 9$\unit{km}$ global ensembles\cite{lang2023ifs48r1} or continental convection-permitting WRF, BRAMS and Eta runs\cite{skamarock2019wrf,freitas2017brams,mesinger2012eta,chou2014eta}---though task scopes differ substantially. Echoing operational evidence that statistical post-processing transfers cleanly onto AI weather models\cite{trotta2025improver,buelte2026uq}, \bc\ extends that plug-and-play paradigm from gridded/station bias correction\cite{rasp2018drn,bremnes2020bqn,horat2024subseasonal,benbouallegue2024poet,feik2024gnnpp} to zero-reanalysis sub-kilometre physical downscaling: it learns directly from sparse physical gauges, resists station-fingerprint memorization over unseen states (outperforming GBDT on 5/6 targets), and upgrades automatically alongside newer global drivers such as WeatherNext~2\cite{alet2025fgn}.

Five candid limitations frame future work. First, flatland-weighted INMET rain shows no aggregate \bnh\ gain over static terrain ($P = 0.23$); assimilating Brazil's $\sim$3,500--4,500 national CEMADEN gauges across Serra do Mar (SP/PR/SC), Mantiqueira and Serra Ga\'ucha will rigorously test continental orographic precipitation, ideally alongside regional 1--3$\unit{km}$ WRF benchmarks on documented Rio extremes\cite{silva2022wrfmacae}. Second, like classical univariate DRN, BQN and GBDT post-processors\cite{vannitsem2021postprocessing}, \bc\ outputs calibrated \emph{marginal} distributions per pixel rather than spatially correlated 2D storm trajectories needed for basin runoff and multi-farm wind ramps; restoring multivariate rank dependence via ensemble copula coupling (ECC)\cite{schefzik2013ecc} or the Schaake shuffle\cite{clark2004schaake}, adding a latent generative stage\cite{harris2022stochastic} and verifying 2D power spectra---complementing attention-based cross-station sharing such as GNN post-processors\cite{feik2024gnnpp}---remains essential. Third, our sealed test covers 173 mostly austral winter--spring days and 2022 audits sample 40--54 sparse weekly dates; full multi-year hindcasts (ideally benchmarked on open standards inspired by EUPPBench\cite{demaeyer2023euppbench}) and an out-of-country escarpment (Andes or Alps) are required to verify broad climatic transfer\cite{rampal2024downscaling,sun2024downscaling}. Fourth, our post-hoc peer-review code audit identified two genuine bugs in the frozen \texttt{v9} pipeline (\textbf{Methods}): a cloud-cover clip-before-scale bug in \texttt{train\_eval\_brasilcast500.py} and an 86.4$\times$ dimensional constant omission plus \texttt{softplus(0)} flat-terrain floor in \texttt{brasil\_nh\_diff.py}. Correcting these alongside matched 5-seed ablations, un-subsampled GBDT, head-to-head DRN/BQN/GNN baselines\cite{schulz2022mlpp,feik2024gnnpp} and separated Foehn/solar channels defines a clean \texttt{v10} retrain expected to sharpen physical identifiability and lowland rain. Fifth, restoring 0--6$\unit{h}$ flow-matching dispersion (SSR = 0.321, PSD$_{4\unit{km}}$ = 0.317) and resolving the non-significant May 2024 $T_{\min}$ drift will harden extreme-event robustness.
```

---

## 3. Methods — Targeted Drop-in Replacements

### 3a. Operational global drivers (`paper/main.tex` L262–L263)

Cites `lang2023ifs48r1` (Cycle 48r1 `9 km` ENS) and `freitas2017brams`/`skamarock2019wrf` contextual note for zero-NWP-archive design:

```latex
\subsection{Operational global drivers and causal splits}
Zero reanalysis inputs and zero regional NWP simulation archives (e.g.\ WRF\cite{skamarock2019wrf} or BRAMS\cite{freitas2017brams}) enter training or inference. For 2025--2026, causal 00 UTC operational forecasts at leads 1, 2, 3, 5, 7, 10 and 14 days were streamed from 51-member ECMWF IFS ENS (operational TCo1279 $\sim$9$\unit{km}$ native grid under Cycle~48r1\cite{lang2023ifs48r1}, accessed on the open 0.25$^\circ$ surface distribution) and ECMWF AIFS (0.25$^\circ$: surface plus $U_{100}, V_{100}, T_{925}, T_{850}, Z_{925}, Z_{850}, Z_{500}$, shortwave radiation $\mathrm{SW}$ and total cloud cover $\mathrm{TCC}$). Scaling from \texttt{v8} (10-day cadence, 56 dates, 172,871 rows) to \texttt{v9} (2-day cadence, 861,651 rows) preserved identical chronological splits separated by 14-day purge gaps (train $\le$17 April 2026, val 2 May--16 June 2026, sealed test $\ge$1 July 2026). The 2022 audit ingested sparse weekly 50-member IFS ENS and 64-member DeepMind WeatherNext~2 (FGN)\cite{alet2025fgn} from WeatherBench~2\cite{rasp2024weatherbench2} with \texttt{aifs\_av=0} (rain and wind only).
```

### 3b. Differentiable sub-kilometre physics layer (`paper/main.tex` L268)

Adds **`barstad2005evaluation`** directly beside `smith2004orographic` (and notes its role evaluating gauge-constrained cloud delay timescales $\tau_c,\tau_f$!) and contrasts with soft-penalty **`raissi2019pinns`**:

```latex
\emph{Analytical Fourier orographic solver (nested 2$\unit{km}$ and 500$\unit{m}$).} Rather than penalizing PDE residuals in the loss as in physics-informed neural networks\cite{raissi2019pinns}, \bnh\ executes a closed-form analytical spectral solver end-to-end inside the forward graph. Hann-tapered $32\times32$ terrain anomaly patches undergo 2D real FFT $\hat{h}(k_x,k_y)=\mathcal{F}_{2\mathrm{D}}[h]$ retaining all 544 non-redundant modes in \texttt{v9} (153 modes with $|k_y|\le 8, k_x\le 8$ in \texttt{v8}). With steering wind $\mathbf{U}=u_{\mathrm{scale}}(u_{100},v_{100})$, intrinsic frequency $\sigma=Uk_x+Vk_y$, Clausius--Clapeyron humidity $q_v$ (computed at a hardcoded 1,000$\unit{hPa}$ reference pressure), $\mathrm{RH}$, environmental lapse rate $\Gamma_{\mathrm{env}}=-(T_{850}-T_{925})/(Z_{850}-Z_{925})$ and moist Brunt--V\"ais\"al\"a frequency $N=[(g/T_{\mathrm{ref}})\max(6\times10^{-4},\Gamma_{\mathrm{d}}-\Gamma_{\mathrm{env}}-\gamma_m\mathrm{RH})]^{1/2}$, the linear Smith--Barstad transfer function\cite{smith2004orographic,barstad2005evaluation} is
```

### 3c. Baselines, scoring rules and statistical testing (`paper/main.tex` L282–L283)

Explicitly cites **`gneiting2014probabilistic`**, **`taillardat2016qrf`**, **`messner2017boosting`**, **`bremnes2020bqn`**, **`schulz2022mlpp`**, **`feik2024gnnpp`**, **`schefzik2013ecc`**, **`clark2004schaake`**, and **`wilks2016stippling`** (resolving the previously uncited `wilks2016stippling` entry directly next to `benjamini1995fdr`!):

```latex
\subsection{Baselines, scoring rules and statistical testing}
Baselines include linear Gaussian/quantile EMOS\cite{gneiting2005emos} and single-seed HistGradientBoosting (GBDT), which randomly subsampled training rows to 150,000 ($\sim$31\% of \texttt{v9} training data; fixed \texttt{max\_iter=120--160}, 3-feature validation spread model). More flexible statistical and neural post-processing alternatives---such as quantile regression forests\cite{taillardat2016qrf}, nonhomogeneous boosting\cite{messner2017boosting}, Bernstein quantile networks (BQN)\cite{bremnes2020bqn}, distributional regression networks (DRN)\cite{rasp2018drn,schulz2022mlpp} and graph neural network (GNN) post-processors\cite{feik2024gnnpp}---were not re-trained inside this frozen \texttt{v9} benchmark and are prioritized for \texttt{v10} comparison alongside spatial dependence restoration via ensemble copula coupling (ECC)\cite{schefzik2013ecc} or the Schaake shuffle\cite{clark2004schaake}. Probabilistic evaluation follows the calibration--sharpness framework of proper scoring rules\cite{gneiting2007scoring,gneiting2014probabilistic}. Multi-member ensembles use exact Fair CRPS\cite{ferro2014fair} (note isolated NaN members are row-mean imputed without decrementing $M$). Quantile rain forecasts use the unweighted 9-quantile pinball mean over $(0.05,0.10,0.25,0.40,0.50,0.60,0.75,0.90,0.95)$, cross-checked against trapezoidal $\Delta\tau$ quadrature weights $(0.075,0.100,0.150,0.125,0.100,0.125,0.150,0.100,0.075)$. Significance uses two-sided paired daily Wilcoxon signed-rank tests (173 rain / 153 continuous days; note autocorrelation sensitivity from overlapping target leads and $\sim$3--5$\unit{d}$ persistence) and 2,000-resample moving-block bootstrap 95\% CIs with 5-day blocks\cite{wilks2011statistical} (audited at 7/14$\unit{d}$ plus circular 7-day block permutations). Controlling field-level false positives under spatial and cross-lead multiplicity\cite{wilks2016stippling} uses Benjamini--Hochberg FDR\cite{benjamini1995fdr} on all 42 scorecard cells and separately across 48 secondary tests. Four-fold state-disjoint spatial CV\cite{roberts2017blockcv} assigns non-contiguous folds across 26 federative units: Fold~0 (AM, BA, GO, RJ, SC; 109 INMET + 119 Rio), Fold~1 (DF, MT, PA, PE, RS, SP; 227), Fold~2 (AC, CE, MG, MS, PR, RO, TO; 151) and Fold~3 (AL, AP, ES, MA, PB, PI, RN, SE; 61).
```

*(Note: For `rozante2010merge`, optionally also note in Methods Section "Observational networks" L260: `"Unlike gridded satellite--gauge merged products such as MERGE\cite{rozante2010merge}, every verification label originates strictly from uninterpolated point sensors."`)*

---

## 4. Updated Extended Data Table 3 — Drop-in Replacement (`paper/main.tex` L395–L419)

Expands Extended Data Table 3 (`\label{edtab:lit}`) from 4 landmark papers to **6 comparator paradigms**:
1. **GenCast** (`price2025gencast`)
2. **NeuralGCM** (`kochkov2024neuralgcm`, `yuval2026neuralgcmprecip`)
3. **Aurora** (`bodnar2025aurora`)
4. **CorrDiff** (`mardani2025corrdiff`)
5. **Modern ML Post-Processing** (DRN/BQN/PoET/GNN: `rasp2018drn`, `bremnes2020bqn`, `schulz2022mlpp`, `benbouallegue2024poet`, `feik2024gnnpp`)
6. **Consolidated Regional NWP** (WRF/BRAMS/Eta: `skamarock2019wrf`, `freitas2017brams`, `mesinger2012eta`, `chou2014eta`)
7. **\bc\ \texttt{v9}** (This work)

Column width sum check for A4 (`210 mm - 2 × 13.5 mm = 183 mm = 18.3 cm` text width):
`1.95 + 2.25 + 2.35 + 2.15 + 2.20 + 2.45 + 2.45 + 2.45`? Wait — 8 columns (Dimension + 7 models) with `tabcolsep=2.6pt` (`14 × 2.6pt = 36.4pt ≈ 1.28 cm`). Let's allocate `18.3 - 1.3 = 17.0 cm`:
`1.90 + 2.05 + 2.15 + 1.95 + 2.10 + 2.35 + 2.25 + 2.25 = 17.00 cm`! Clean fit with zero overfull `\hbox`.

```latex
\begin{table}[h!]
\centering
\caption{\textbf{Positioning of \bc\ \texttt{v9} against landmark AI weather models, modern ML post-processing and consolidated regional NWP.} All bibliographic metadata and DOIs verified against publisher records (December 2026). Accelerator-hours are heterogeneous across hardware classes and task scopes, and are not FLOP-normalized.}
\label{edtab:lit}
\sffamily\fontsize{5.6}{6.9}\selectfont
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.90cm} >{\raggedright\arraybackslash}p{2.05cm} >{\raggedright\arraybackslash}p{2.15cm} >{\raggedright\arraybackslash}p{1.95cm} >{\raggedright\arraybackslash}p{2.10cm} >{\raggedright\arraybackslash}p{2.35cm} >{\raggedright\arraybackslash}p{2.25cm} >{\raggedright\arraybackslash}p{2.25cm}@{}}
\toprule
\textbf{Dimension} & \textbf{GenCast}\newline (\emph{Nature} 2025)\cite{price2025gencast} & \textbf{NeuralGCM}\newline (\emph{Nature} 2024; \emph{Sci.\ Adv.} 2026)\cite{kochkov2024neuralgcm,yuval2026neuralgcmprecip} & \textbf{Aurora}\newline (\emph{Nature} 2025)\cite{bodnar2025aurora} & \textbf{CorrDiff}\newline (\emph{Commun.\ Earth Environ.} 2025)\cite{mardani2025corrdiff} & \textbf{ML Post-Proc.}\newline (DRN/BQN/PoET/\newline GNN)\cite{rasp2018drn,bremnes2020bqn,schulz2022mlpp,benbouallegue2024poet,feik2024gnnpp} & \textbf{Regional NWP}\newline (WRF/BRAMS/\newline Eta)\cite{skamarock2019wrf,freitas2017brams,mesinger2012eta,chou2014eta} & \textbf{\bc\ \texttt{v9}}\newline (This work) \\
\midrule
Resolution / domain & 0.25$^\circ$ ($\sim$28$\unit{km}$), global & 0.7$^\circ$--2.8$^\circ$ global (precip.\ 2.8$^\circ$) & 0.1$^\circ$--0.4$^\circ$, global & 25$\to$2$\unit{km}$, regional (Taiwan) & Station or native NWP grid (no 500$\unit{m}$ map) & 1--20$\unit{km}$, limited-area domains & 0.25$^\circ$$\to$\textbf{500$\unit{m}$}, continental Brazil \\
Forecast horizon & 15$\unit{d}$ (12$\unit{h}$ steps) & 15$\unit{d}$ (1--6$\unit{h}$ steps) & 10$\unit{d}$ (6$\unit{h}$ steps) & Instantaneous / diagnostic & Short--medium range (typ.\ 0.5--10$\unit{d}$) & Hours--5$\unit{d}$ (weather) or climate runs & \textbf{1--14$\unit{d}$ daily} (+0--6$\unit{h}$ Flow proto.) \\
Vertical / targets & 13 levels + 6 sfc ($>$80 vars) & 32 sigma levels, 3D primitive eqs. & Multi-level 3D, CAMS, waves & 4 high-res channels (incl.\ refl.) & Typically 1--2 surface vars per model & Full 3D column, microphysics, chem. & Surface only (rain, $T_{\max}, T_{\min}, T_{\mathrm{d2m}}, U_{10}, V_{10}$) \\
Physical layer & None (diffusion GNN) & Global spectral primitive eqs. & None (3D Swin Transformer) & None (U-Net + EDM diffusion) & None (MLP, Bernstein, Transformer or GNN) & Full non-hydrostatic / hydrostatic PDEs & \textbf{544-mode 2D FFT Smith--Barstad + BL physics} \\
Training truth & ERA5 (40$\unit{yr}$) & ERA5 (40$\unit{yr}$); IMERG V07 (2026) & $>$1$\unit{M\,h}$ ERA5/HRES/CAMS & 2$\unit{km}$ WRF archives (3$\unit{yr}$) & Multi-year station/reforecast or ERA5 & None (first-principles PDE solver) & \textbf{Real gauges ONLY} (661 unique, 18$\unit{mo}$) \\
Operational input & ERA5 analysis & ERA5 / SST forcing & HRES/ERA5/CAMS analysis & ERA5 (paired) / global NWP & NWP ENS / reforecasts (or AIWP\cite{trotta2025improver,buelte2026uq}) & Global NWP LBCs + data assimilation & \textbf{Zero-reanalysis 00 UTC IFS/AIFS} \\
Joint 2D/3D fields & \textbf{Yes} (sharp trajectories) & \textbf{Yes} (stochastic GRF) & Deterministic (MAE) & \textbf{Yes} (32-mem WRF emulator) & Marginal (needs ECC\cite{schefzik2013ecc}/Schaake\cite{clark2004schaake} or PoET) & \textbf{Yes} (3D dynamical consistency) & Marginal (joint 2D / ECC future work) \\
Surface calibration & SSR $\approx$ 1 (vs.\ ERA5) & SSR $\approx$ 1 (1.4$^\circ$ ENS) & Deterministic (no SSR) & Open calibration noted & Calibrated marginals (CRPS/pinball trained) & Often under-dispersive without post-proc. & \textbf{SSR 0.89--0.99} (daily); 0.32 (0--6$\unit{h}$ Flow) \\
Training compute$^\dagger$ & $\sim$3,840 TPUv5-h (5$\unit{d}\times$32) & $\sim$129k TPUv5-h (est.) & $\sim$13k A100-h (2.5$\unit{wk}\times$32) & 2k--21.5k GPU-h (orig.) & Minutes--hours (low; station-scale) & No training; high HPC cost per run & \textbf{0.187 A100-h} (11.2$\unit{min}$ last mile) \\
Plug-in cross-model & Standalone & Standalone & Standalone (rollout LoRA) & Coupled to WRF domain & Model-specific (retrain per NWP cycle) & Standalone LBC-forced LAM & \textbf{Yes} (zero-shot on 2022 FGN-64) \\
Verification protocol & Global grid vs.\ ERA5 & Global grid + 21-yr OOS & $>$13k ISD stations (global) & Holdout years vs.\ WRF & Temporal holdout / EUPPBench\cite{demaeyer2023euppbench} & Case studies / regional networks & \textbf{173 sealed days + 4-fold unseen-state CV} \\
\bottomrule
\end{tabular}
\par\vspace{2pt}\raggedright{\fontsize{5.6}{6.8}\selectfont $^\dagger$Approximate published accelerator-hours across distinct hardware classes and task scopes (global synoptic integration vs.\ regional WRF emulation vs.\ statistical post-processing vs.\ point/pixel physics last mile). Regional NWP requires no training but high per-forecast CPU/GPU HPC time for km-scale 14-day ensembles.}
\end{table}
```

---

## 5. Placement Guide for the 3 Previously Uncited `.bib` Entries

All three previously uncited entries in `paper/references.bib` are now cleanly cited in the drop-in text above — zero orphans remain once applied to `paper/main.tex`:

| Existing `.bib` Key | Exact Drop-in Location | Role in Argument |
|---|---|---|
| `rozante2010merge` | **Introduction** para. 2 (and optional reinforcement in **Methods** L260) | Contrasts uninterpolated physical station truth against gridded satellite–gauge merged products such as INPE's MERGE over South America. |
| `wilks2016stippling` | **Methods** *Baselines, scoring rules and statistical testing* (L283) | Motivates Benjamini–Hochberg FDR (`benjamini1995fdr`) field-significance control against overstated pointwise grid/lead testing. |
| `raissi2019pinns` | **Introduction** para. 4 (and **Methods** *Analytical Fourier orographic solver* L268) | Distinguishes \bnh's exact differentiable analytical spectral solver from soft PDE-residual loss penalties in PINNs. |

---

## 6. Metadata & Verification Notes

- **`buelte2026uq`** (`10.1175/AIES-D-24-0049.1`): Published by AMS in *Artificial Intelligence for the Earth Systems*, **Vol. 5, Issue 1 (print Jan 2026, online Feb 2026)** — earlier 2025 preprint/citations listed year `2025`. No `e`-article number was shown on the AMS article page snippet, so `pages` is intentionally omitted rather than guessed.
- **`trotta2025improver`** (`10.1175/AIES-D-25-0037.1`): Upgraded from `arXiv:2504.12672` (v2 Oct 2025) to the peer-reviewed AMS record (*Artificial Intelligence for the Earth Systems*, **Vol. 4, Issue 4, e250037, 2025**).
- **`rampal2024downscaling`** (`10.1175/AIES-D-23-0066.1`): Verified in *Artificial Intelligence for the Earth Systems* (**Vol. 3, Issue 2, e230066, 2024**), rather than *Environmental Data Science* (an earlier journal mentioned in draft notes).
- **`feik2024gnnpp`** (`10.48550/arXiv.2407.11050`) and **`nipen2024stretched`** (`10.48550/arXiv.2409.02891`): No peer-reviewed journal DOI was verified in publisher indices as of December 2026, so both are cited cleanly with verified `arXiv` preprint metadata matching the existing repository convention (`lang2024aifs`, `alet2025fgn`).
- **`oskarsson2024graphefm`**: Verified in *Advances in Neural Information Processing Systems* (**Vol. 37, pp. 41577–41648, 2024**) with official NeurIPS proceedings URL.
- **`lang2023ifs48r1`** (`10.21957/slk503fs2i`): Official ECMWF Newsletter No. 176 (pp. 21–28, Summer 2023) documenting the Cycle 48r1 `TCo1279` (`9 km`) ENS resolution upgrade.
- **`silva2022wrfmacae`** (`10.1007/s11069-021-04964-7`): Verified 3 km WRF extreme-precipitation forecast study over Macaé (Serra do Mar / Rio de Janeiro, Brazil), *Natural Hazards* 110(1), 695–718 (2022).
- **Author-list convention:** Every new entry with `> 5` authors uses `First Author and others` (matching existing *Nature* compacted `et al.` convention in `references.bib`); entries with `≤ 5` authors list every author explicitly.
- **Total count:** Added **26 verified entries** (14 modern ML post-processing + 5 km-scale ML LAMs/downscaling + 7 consolidated dynamical downscaling/Brazilian NWP/orographic physics), covering every requested reference and expanding `paper/references.bib` from **34** to **60 verified entries**.
