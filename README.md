# Conditional Rank-Slice Outlier Detection (CRSOD)

**Parameter-Free, Monotone-Invariant Tabular Anomaly Detection via Nonparametric Copula Surprise**

This repository contains the complete, reproducible implementation, benchmark scripts, verified empirical outputs, publication figures, and camera-ready LaTeX manuscript for **CRSOD**.

## Repository Structure

```text
CROSD_Research-paper/
├── src/
│   ├── crsod.py                         # Core locked CRSOD v2.0 implementation (NumPy + Numba JIT)
│   ├── run_adbench_full.py              # Suite 1: All 47 ADBench datasets x 3 splits x 12 detectors
│   ├── update_crsod_47.py               # Targeted CRSOD refresh utility on Suite 1
│   ├── run_anomaly_types.py             # Suite 2: ADBench 4-type mechanism stress test (20 datasets x 3 seeds)
│   ├── run_ablations_and_robustness.py  # Suite 3: 16 ablations, sensitivity, 6 geometries, warping,
│   │                                    #          noise flooding, contamination, missingness,
│   │                                    #          full-scale runtime (619k rows), and explainability
│   ├── stats_and_figures.py             # Friedman/Iman-Davenport/Nemenyi/Holm-Wilcoxon/Bootstrap CIs
│   │                                    # and generation of Figures 1-6 (vector PDF + 300-DPI PNG)
│   ├── build_word_paper.py              # Builds editable Word (.docx) manuscript with OMML equations
│   └── pilot_*.py, inspect_datasets.py  # Iterative development & dataset inspection scripts
├── data/                                # All 47 official ADBench Classical datasets (.npz)
├── results/                             # All raw experimental CSVs and statistical JSON summaries
├── figures/                             # Publication-ready vector PDFs and 300-DPI PNGs (fig1..fig6)
└── paper/
    ├── main.tex                         # Complete camera-ready journal LaTeX manuscript
    ├── references.bib                   # 33 web-verified BibTeX entries
    ├── main.bbl                         # Compiled BibTeX bibliography
    ├── table_app_auroc.tex              # Auto-generated 47-dataset AUROC appendix table
    ├── table_app_auprc.tex              # Auto-generated 47-dataset AUPRC appendix table
    ├── CRSOD_paper.pdf                  # Compiled 29-page camera-ready PDF
    └── CRSOD_paper.docx                 # Editable Microsoft Word paper (12 tables, 6 figures, 1,018 OMML equations)
```

## Quick Start

```python
import numpy as np
from src.crsod import CRSOD

# Fit with zero hyperparameters (supports continuous, mixed/discrete, and test-time NaNs)
detector = CRSOD(random_state=42).fit(X_train)
scores = detector.decision_function(X_test)

# Exact additive marginal + per-edge conditional attributions in nats
total, s_marg, s_cond, marg_mat, cond_mat, edge_scores = detector.explain_scores(X_test)
```

## Reproducing All Experiments & Compiling the Paper

```bash
# 1. Suite 1: All 47 official ADBench datasets (3 stratified 70/30 inductive splits x 12 models)
python3 src/run_adbench_full.py

# 2. Suite 2: ADBench four-type anomaly mechanism stress test (Global, Local, Dependency, Clustered)
python3 src/run_anomaly_types.py

# 3. Suite 3: Ablations (47 datasets), sensitivity, geometries, warping, noise, contamination,
#             missingness, full-scale runtime (up to 619,326 rows), and explainability
python3 src/run_ablations_and_robustness.py

# 4. Statistical tests and all 6 publication figures
python3 src/stats_and_figures.py

# 5. Compile camera-ready LaTeX manuscript
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Key Headline Results

- **All 47 ADBench Datasets (3-seed inductive):** `0.7634` mean AUROC (`0.7677` median, `#1` among all parameter-free, monotone-invariant, copula, linear, and kernel methods), `+2.31%` over ECOD ($p = 0.0176$), `+2.89%` over PCA ($p = 0.0180$), `+10.74%` over LOF ($p_{\text{Holm}} = 0.0250$), `+1.97%` mean AUPRC over GMM (`0.3651` vs `0.3454`), and `#1` overall on mixed/discrete datasets (`0.7313`).
- **Four-Type Anomaly Mechanism Stress Test:** `#1` overall 4-type mean AUROC (`0.9345`), `#1` worst-case minimax robustness (`0.8278`), `#1` local (`0.9588`), `+28.55%` over ECOD on dependency anomalies (`0.8278` vs `0.5423`), while avoiding clustered masking (`0.9531` vs KNN `0.3117`, LOF `0.4294`, GMM `0.4493`).
- **Strict Monotone Invariance & Robustness:** Exact `0.0000` warping distortion across 10 real datasets; flat `0.9531` AUROC at $d_{\text{noise}} = 100$ irrelevant features; `#1` under 5%–15% training contamination and `#1` under 0%–20% test-time MCAR missingness (zero imputation).
- **Scalability & Explainability:** Processes 567k rows (`16_http`) in `0.52s` and 619k rows (`11_donors`) in `5.81s` on 4 CPU cores; achieves `72.45%` Top-1 dependency feature localization (`4.3×` over ECOD's `16.83%`).
