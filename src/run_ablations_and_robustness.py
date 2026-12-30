"""
Experiment Suite 3: Comprehensive Ablations, Sensitivity, Invariance, Robustness,
Scalability (up to 619k rows), and Quantitative Explainability Localization.

Produces structured CSVs for all paper tables and figures:
  1. results/ablation_47_results.csv           -- Full 47-dataset ablation of every CRSOD component
  2. results/sensitivity_results.csv           -- Sensitivity over slice M_mult, r_mult, K, fwer_alpha
  3. results/invariance_warping_results.csv    -- Strict monotone warp test vs all baselines
  4. results/noise_flooding_results.csv        -- Irrelevant noise feature scaling d_noise in [0..100]
  5. results/contamination_missing_results.csv -- Contamination (0-15%) & test-time missingness (0-20%)
  6. results/scalability_results.csv           -- Exact wall-clock runtime on full un-subsampled datasets up to 619k rows
  7. results/explainability_results.csv        -- Quantitative cell & pair localization accuracy (Top-1/Top-3/NDCG)
  8. results/case_study_explanations.json      -- Concrete real-world anomaly explanations (PageBlocks, Wilt, breastw)
"""

import glob
import json
import os
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from pyod.models.ecod import ECOD
from pyod.models.copod import COPOD
from pyod.models.hbos import HBOS
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.models.pca import PCA as PyOD_PCA
from pyod.models.ocsvm import OCSVM
from pyod.models.loda import LODA

from crsod import CRSOD
from pilot_benchmark import make_synthetic_suites

warnings.filterwarnings("ignore")

DATA_DIR = "/home/antigravity/rank_slice_ad/data"
RES_DIR = "/home/antigravity/rank_slice_ad/results"


def load_all_47():
    files = sorted(
        glob.glob(os.path.join(DATA_DIR, "*.npz")),
        key=lambda p: int(os.path.basename(p).split("_")[0]),
    )
    return files


def run_ablation_47():
    print("\n=== [3.1] FULL 47-DATASET COMPONENT ABLATION STUDY ===", flush=True)
    configs = {
        "CRSOD (Full)": dict(mode="ratio", fusion="snr_sum", dep_metric="chatterjee", aggregation="weighted", inclusive_marg=True),
        "Marginal-Only (No Cond)": dict(mode="ratio", fusion="marg_only", dep_metric="chatterjee", aggregation="weighted", inclusive_marg=True),
        "Conditional-Only (No Marg)": dict(mode="ratio", fusion="cond_only", dep_metric="chatterjee", aggregation="weighted", inclusive_marg=True),
        "Marg: Mid-Rank (Non-Inclusive)": dict(mode="ratio", fusion="snr_sum", dep_metric="chatterjee", aggregation="weighted", inclusive_marg=False),
        "Mode: Conformal Level-Set": dict(mode="conformal", fusion="snr_sum", dep_metric="chatterjee", aggregation="weighted", inclusive_marg=True),
        "Mode: Raw Signed -log c": dict(mode="signed", fusion="snr_sum", dep_metric="chatterjee", aggregation="weighted", inclusive_marg=True),
        "Mode: Raw Clipped max(0,-log c)": dict(mode="clipped", fusion="snr_sum", dep_metric="chatterjee", aggregation="weighted", inclusive_marg=True),
        "Mode: Cond ECDF Tail Only": dict(mode="tail", fusion="snr_sum", dep_metric="chatterjee", aggregation="weighted", inclusive_marg=True),
        "Dep: Spearman |rho|": dict(mode="ratio", fusion="snr_sum", dep_metric="spearman", aggregation="weighted", inclusive_marg=True),
        "Dep: Pearson |r|": dict(mode="ratio", fusion="snr_sum", dep_metric="pearson", aggregation="weighted", inclusive_marg=True),
        "Dep: Ungated All Pairs": dict(mode="ratio", fusion="snr_sum", dep_metric="all_ungated", aggregation="weighted", inclusive_marg=True),
        "Graph: Top-1 Partner": dict(mode="ratio", fusion="snr_sum", dep_metric="chatterjee", aggregation="top1", inclusive_marg=True),
        "Graph: Chow-Liu MST": dict(mode="ratio", fusion="snr_sum", dep_metric="chatterjee", aggregation="chow_liu", inclusive_marg=True),
        "Fusion: Unscaled Direct Sum": dict(mode="ratio", fusion="sum", dep_metric="chatterjee", aggregation="weighted", inclusive_marg=True),
        "Fusion: Empirical Softplus Z": dict(mode="ratio", fusion="softplus", dep_metric="chatterjee", aggregation="weighted", inclusive_marg=True),
        "Fusion: Fisher Rank-P": dict(mode="ratio", fusion="fisher", dep_metric="chatterjee", aggregation="weighted", inclusive_marg=True),
    }
    files = load_all_47()
    rows = []
    for fpath in files:
        dname = os.path.basename(fpath).replace(".npz", "")
        d = np.load(fpath, allow_pickle=True)
        X, y = d["X"].astype(np.float64), d["y"].astype(int).ravel()
        if not np.all(np.isfinite(X)):
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        if len(X) > 10000:
            sss_sub = StratifiedShuffleSplit(n_splits=1, train_size=10000, random_state=42)
            idx, _ = next(sss_sub.split(X, y))
            X, y = X[idx], y[idx]
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
        tr_idx, te_idx = next(sss.split(X, y))
        X_tr, X_te, y_te = X[tr_idx], X[te_idx], y[te_idx]
        keep = np.std(X_tr, axis=0) > 1e-12
        if np.any(keep):
            X_tr, X_te = X_tr[:, keep], X_te[:, keep]

        for cname, kwargs in configs.items():
            t0 = time.perf_counter()
            det = CRSOD(**kwargs, random_state=42).fit(X_tr)
            sc = det.decision_function(X_te)
            auc = float(roc_auc_score(y_te, sc))
            ap = float(average_precision_score(y_te, sc))
            rows.append({
                "dataset": dname,
                "variant": cname,
                "auroc": auc,
                "auprc": ap,
                "runtime_s": time.perf_counter() - t0,
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "ablation_47_results.csv"), index=False)
    piv = df.groupby("variant")[["auroc", "auprc", "runtime_s"]].mean().sort_values("auroc", ascending=False)
    print(piv.round(4).to_string(), flush=True)


def run_sensitivity_study():
    print("\n=== [3.2] HYPERPARAMETER SENSITIVITY STUDY (20 REAL DATASETS) ===", flush=True)
    ds20 = [
        "2_annthyroid", "4_breastw", "6_cardio", "7_Cardiotocography",
        "12_fault", "14_glass", "18_Ionosphere", "19_landsat", "20_letter",
        "23_mammography", "27_PageBlocks", "28_pendigits", "29_Pima",
        "30_satellite", "31_satimage-2", "38_thyroid", "40_vowels",
        "41_Waveform", "44_Wilt", "47_yeast",
    ]
    sweeps = [
        ("slice_M_mult", [0.5, 0.75, 1.0, 1.5, 2.0]),
        ("r_nn_mult", [0.5, 0.75, 1.0, 1.5, 2.0]),
        ("max_partners", [1, 3, 5, 8, 12]),
        ("fwer_alpha", [0.001, 0.01, 0.05, 0.10, 0.20]),
    ]
    rows = []
    for dname in ds20:
        d = np.load(os.path.join(DATA_DIR, f"{dname}.npz"), allow_pickle=True)
        X, y = d["X"].astype(np.float64), d["y"].astype(int).ravel()
        if len(X) > 10000:
            idx, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=10000, random_state=42).split(X, y))
            X, y = X[idx], y[idx]
        tr, te = next(StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42).split(X, y))
        X_tr, X_te, y_te = X[tr], X[te], y[te]
        for param, vals in sweeps:
            for val in vals:
                det = CRSOD(**{param: val}, random_state=42).fit(X_tr)
                sc = det.decision_function(X_te)
                rows.append({
                    "dataset": dname,
                    "param": param,
                    "value": val,
                    "auroc": float(roc_auc_score(y_te, sc)),
                    "auprc": float(average_precision_score(y_te, sc)),
                })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "sensitivity_results.csv"), index=False)
    print(df.groupby(["param", "value"])[["auroc", "auprc"]].mean().round(4).to_string(), flush=True)


def run_invariance_and_synthetic():
    print("\n=== [3.3] SYNTHETIC GEOMETRIES, MONOTONE INVARIANCE & NOISE FLOODING ===", flush=True)
    # 1. Six controlled synthetic geometries across 5 seeds
    syn_rows = []
    for seed in [42, 43, 44, 45, 46]:
        suites = make_synthetic_suites(seed)
        for sname, (X, y) in suites.items():
            X_std = StandardScaler().fit_transform(X)
            dets = {
                "CRSOD": (CRSOD(random_state=seed), X),
                "CRSOD-Spearman": (CRSOD(dep_metric="spearman", random_state=seed), X),
                "ECOD": (ECOD(), X),
                "COPOD": (COPOD(), X),
                "HBOS": (HBOS(), X),
                "IForest": (IForest(random_state=seed), X),
                "KNN": (KNN(), X_std),
                "LOF": (LOF(), X_std),
                "PCA": (PyOD_PCA(random_state=seed), X_std),
                "OCSVM": (OCSVM(), X_std),
                "LODA": (LODA(), X_std),
            }
            for mname, (m, X_use) in dets.items():
                sc = m.fit(X_use).decision_scores_
                syn_rows.append({
                    "scenario": sname,
                    "seed": seed,
                    "model": mname,
                    "auroc": float(roc_auc_score(y, sc)),
                    "auprc": float(average_precision_score(y, sc)),
                })
    df_syn = pd.DataFrame(syn_rows)
    df_syn.to_csv(os.path.join(RES_DIR, "synthetic_6geoms_results.csv"), index=False)
    print(df_syn.groupby(["scenario", "model"])["auroc"].mean().unstack().round(4).to_string(), flush=True)

    # 2. Strict monotone transformation invariance on 10 real datasets
    warp_ds = [
        "4_breastw", "6_cardio", "14_glass", "18_Ionosphere", "20_letter",
        "27_PageBlocks", "28_pendigits", "38_thyroid", "40_vowels", "44_Wilt",
    ]
    warp_rows = []
    for dname in warp_ds:
        d = np.load(os.path.join(DATA_DIR, f"{dname}.npz"), allow_pickle=True)
        X, y = d["X"].astype(np.float64), d["y"].astype(int).ravel()
        # Standardize first so exp(2.5*z) doesn't overflow float64, then apply strict monotone warps!
        Z = StandardScaler().fit_transform(X)
        X_warp = np.empty_like(Z)
        for j in range(Z.shape[1]):
            if j % 3 == 0:
                X_warp[:, j] = np.exp(2.0 * np.arcsinh(Z[:, j])) * 1e2
            elif j % 3 == 1:
                X_warp[:, j] = np.sinh(1.5 * np.arcsinh(Z[:, j])) * 1e3
            else:
                X_warp[:, j] = np.sign(Z[:, j]) * (np.abs(Z[:, j]) ** 3) * 1e-2 + 1e-6 * Z[:, j]

        for mname, fn_raw in [
            ("CRSOD", lambda A: CRSOD(random_state=42).fit(A).decision_scores_),
            ("ECOD", lambda A: ECOD().fit(A).decision_scores_),
            ("COPOD", lambda A: COPOD().fit(A).decision_scores_),
            ("HBOS", lambda A: HBOS().fit(A).decision_scores_),
            ("IForest", lambda A: IForest(random_state=42).fit(A).decision_scores_),
            ("KNN", lambda A: KNN().fit(StandardScaler().fit_transform(A)).decision_scores_),
            ("LOF", lambda A: LOF().fit(StandardScaler().fit_transform(A)).decision_scores_),
            ("PCA", lambda A: PyOD_PCA(random_state=42).fit(StandardScaler().fit_transform(A)).decision_scores_),
            ("OCSVM", lambda A: OCSVM().fit(StandardScaler().fit_transform(A)).decision_scores_),
        ]:
            s0 = fn_raw(X)
            s1 = fn_raw(X_warp)
            auc0 = float(roc_auc_score(y, s0))
            auc1 = float(roc_auc_score(y, s1))
            max_abs = float(np.max(np.abs(s0 - s1)))
            warp_rows.append({
                "dataset": dname,
                "model": mname,
                "auroc_orig": auc0,
                "auroc_warped": auc1,
                "auroc_drop": auc0 - auc1,
                "max_score_diff": max_abs,
            })
    df_w = pd.DataFrame(warp_rows)
    df_w.to_csv(os.path.join(RES_DIR, "invariance_warping_results.csv"), index=False)
    print("\n--- Monotone Warping Impact (Mean across 10 real datasets) ---")
    print(df_w.groupby("model")[["auroc_orig", "auroc_warped", "auroc_drop", "max_score_diff"]].mean().round(5).to_string(), flush=True)

    # 3. Noise flooding curve: d_noise in [0, 5, 15, 30, 50, 100] on nonlinear dependency + real Wilt
    nf_rows = []
    for d_noise in [0, 5, 15, 30, 50, 100]:
        for seed in [42, 43, 44]:
            rng = np.random.RandomState(seed)
            n_in, n_out = 1000, 60
            x0 = rng.uniform(-2, 2, n_in)
            x1 = x0 ** 2 + rng.normal(0, 0.15, n_in)
            x2 = rng.uniform(-np.pi, np.pi, n_in)
            x3 = np.sin(x2) + rng.normal(0, 0.12, n_in)
            X_sig_in = np.column_stack([x0, x1, x2, x3])
            X_sig_out = X_sig_in[:n_out].copy()
            X_sig_out[:, 1] = rng.choice(x1, n_out, replace=True)
            X_sig_out[:, 3] = rng.choice(x3, n_out, replace=True)
            if d_noise > 0:
                X_in = np.hstack([X_sig_in, rng.uniform(-1, 1, (n_in, d_noise))])
                X_out = np.hstack([X_sig_out, rng.uniform(-1, 1, (n_out, d_noise))])
            else:
                X_in, X_out = X_sig_in, X_sig_out
            X = np.vstack([X_in, X_out])
            y = np.array([0] * n_in + [1] * n_out)
            X_std = StandardScaler().fit_transform(X)
            for mname, fn in [
                ("CRSOD", lambda: CRSOD(random_state=seed).fit(X).decision_scores_),
                ("ECOD", lambda: ECOD().fit(X).decision_scores_),
                ("IForest", lambda: IForest(random_state=seed).fit(X).decision_scores_),
                ("KNN", lambda: KNN().fit(X_std).decision_scores_),
                ("LOF", lambda: LOF().fit(X_std).decision_scores_),
                ("OCSVM", lambda: OCSVM().fit(X_std).decision_scores_),
            ]:
                nf_rows.append({"d_noise": d_noise, "seed": seed, "model": mname, "auroc": float(roc_auc_score(y, fn()))})
    df_nf = pd.DataFrame(nf_rows)
    df_nf.to_csv(os.path.join(RES_DIR, "noise_flooding_results.csv"), index=False)
    print("\n--- High-D Irrelevant Noise Flooding Curve (AUROC) ---")
    print(df_nf.groupby(["d_noise", "model"])["auroc"].mean().unstack().round(4).to_string(), flush=True)


def run_contamination_and_missing():
    print("\n=== [3.4] CONTAMINATION & MISSING-VALUE ROBUSTNESS ===", flush=True)
    ds_list = ["6_cardio", "18_Ionosphere", "20_letter", "27_PageBlocks", "28_pendigits", "40_vowels", "44_Wilt"]
    rows = []

    # Part A: Training contamination sweep gamma in {0%, 2%, 5%, 10%, 15%}
    for dname in ds_list:
        d = np.load(os.path.join(DATA_DIR, f"{dname}.npz"), allow_pickle=True)
        X, y = d["X"].astype(np.float64), d["y"].astype(int).ravel()
        X_norm, X_anom = X[y == 0], X[y == 1]
        for seed in [42, 43, 44]:
            rng = np.random.RandomState(seed)
            perm_n = rng.permutation(len(X_norm))
            perm_a = rng.permutation(len(X_anom))
            n_tr_n = int(0.7 * len(X_norm))
            n_te_a = max(10, int(0.4 * len(X_anom)))
            X_tr_clean = X_norm[perm_n[:n_tr_n]]
            X_te = np.vstack([X_norm[perm_n[n_tr_n:]], X_anom[perm_a[:n_te_a]]])
            y_te = np.array([0] * (len(X_norm) - n_tr_n) + [1] * n_te_a)
            X_anom_pool = X_anom[perm_a[n_te_a:]]
            if len(X_anom_pool) == 0:
                continue

            for gamma in [0.0, 0.02, 0.05, 0.10, 0.15]:
                n_inject = int(round(gamma * len(X_tr_clean) / max(1e-6, 1.0 - gamma)))
                if n_inject > 0:
                    inj_idx = rng.choice(len(X_anom_pool), size=n_inject, replace=(n_inject > len(X_anom_pool)))
                    X_tr = np.vstack([X_tr_clean, X_anom_pool[inj_idx]])
                else:
                    X_tr = X_tr_clean
                scaler = StandardScaler().fit(X_tr)
                X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
                for mname, fn in [
                    ("CRSOD", lambda: CRSOD(random_state=seed).fit(X_tr).decision_function(X_te)),
                    ("ECOD", lambda: ECOD().fit(X_tr).decision_function(X_te)),
                    ("IForest", lambda: IForest(random_state=seed).fit(X_tr).decision_function(X_te)),
                    ("KNN", lambda: KNN().fit(X_tr_s).decision_function(X_te_s)),
                    ("LOF", lambda: LOF(novelty=True).fit(X_tr_s).decision_function(X_te_s)),
                ]:
                    rows.append({
                        "test_type": "contamination",
                        "level": gamma,
                        "dataset": dname,
                        "seed": seed,
                        "model": mname,
                        "auroc": float(roc_auc_score(y_te, fn())),
                    })

    # Part B: Test-time MCAR Missingness (0%, 5%, 10%, 20% missing cells; baselines use training-median imputation, CRSOD uses native NaN masking!)
    for dname in ds_list:
        d = np.load(os.path.join(DATA_DIR, f"{dname}.npz"), allow_pickle=True)
        X, y = d["X"].astype(np.float64), d["y"].astype(int).ravel()
        for seed in [42, 43, 44]:
            rng = np.random.RandomState(seed)
            tr, te = next(StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=seed).split(X, y))
            X_tr, X_te_full, y_te = X[tr], X[te], y[te]
            med_tr = np.median(X_tr, axis=0)
            scaler = StandardScaler().fit(X_tr)
            X_tr_s = scaler.transform(X_tr)
            det_crsod = CRSOD(random_state=seed).fit(X_tr)
            det_ecod = ECOD().fit(X_tr)
            det_if = IForest(random_state=seed).fit(X_tr)
            det_knn = KNN().fit(X_tr_s)

            for miss_rate in [0.0, 0.05, 0.10, 0.20]:
                X_te_nan = X_te_full.copy()
                if miss_rate > 0:
                    mask = rng.rand(*X_te_nan.shape) < miss_rate
                    # Guarantee at least 1 observed feature per row
                    all_m = np.all(mask, axis=1)
                    mask[all_m, 0] = False
                    X_te_nan[mask] = np.nan
                X_te_imp = np.where(np.isnan(X_te_nan), med_tr[None, :], X_te_nan)
                X_te_imp_s = scaler.transform(X_te_imp)

                for mname, sc in [
                    ("CRSOD (Native NaN)", det_crsod.decision_function(X_te_nan)),
                    ("ECOD (Med-Imp)", det_ecod.decision_function(X_te_imp)),
                    ("IForest (Med-Imp)", det_if.decision_function(X_te_imp)),
                    ("KNN (Med-Imp)", det_knn.decision_function(X_te_imp_s)),
                ]:
                    rows.append({
                        "test_type": "missingness",
                        "level": miss_rate,
                        "dataset": dname,
                        "seed": seed,
                        "model": mname,
                        "auroc": float(roc_auc_score(y_te, sc)),
                    })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "contamination_missing_results.csv"), index=False)
    print("--- Contamination Robustness (Mean AUROC) ---")
    print(df[df["test_type"] == "contamination"].groupby(["level", "model"])["auroc"].mean().unstack().round(4).to_string(), flush=True)
    print("--- Missingness Robustness (Mean AUROC) ---")
    print(df[df["test_type"] == "missingness"].groupby(["level", "model"])["auroc"].mean().unstack().round(4).to_string(), flush=True)


def run_scalability_full_datasets():
    print("\n=== [3.5] FULL-SCALE RUNTIME SCALABILITY (UP TO 619K ROWS) ===", flush=True)
    big_files = [
        "32_shuttle.npz", "1_ALOI.npz", "34_smtp.npz", "3_backdoor.npz",
        "8_celeba.npz", "33_skin.npz", "13_fraud.npz", "10_cover.npz",
        "16_http.npz", "11_donors.npz",
    ]
    rows = []
    for fname in big_files:
        d = np.load(os.path.join(DATA_DIR, fname), allow_pickle=True)
        X, y = d["X"].astype(np.float64), d["y"].astype(int).ravel()
        n, p = X.shape
        for mname, fn in [
            ("CRSOD", lambda: CRSOD(random_state=42).fit(X).decision_scores_),
            ("ECOD", lambda: ECOD().fit(X).decision_scores_),
            ("COPOD", lambda: COPOD().fit(X).decision_scores_),
            ("HBOS", lambda: HBOS().fit(X).decision_scores_),
            ("IForest", lambda: IForest(random_state=42).fit(X).decision_scores_),
        ]:
            t0 = time.perf_counter()
            sc = fn()
            dt = time.perf_counter() - t0
            auc = float(roc_auc_score(y, sc))
            rows.append({"dataset": fname[:-4], "n": n, "d": p, "model": mname, "runtime_s": dt, "auroc": auc})
        print(f"  {fname[:-4]:14s} (n={n:6d}, d={p:3d}) | CRSOD={rows[-5]['runtime_s']:.2f}s (AUC={rows[-5]['auroc']:.4f}) | ECOD={rows[-4]['runtime_s']:.2f}s | IForest={rows[-1]['runtime_s']:.2f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "scalability_results.csv"), index=False)


def run_explainability_study():
    print("\n=== [3.6] QUANTITATIVE ANOMALY LOCALIZATION & CASE STUDIES ===", flush=True)
    # Part A: Ground-truth localization of dependency-corrupted features on 10 real datasets
    # For each real dataset, take normal rows; create test anomalies by replacing 1 randomly chosen
    # dependent feature k* (with xi > 0.3) with an independent draw from its own marginal!
    # Thus k* has NORMAL marginal value (ECOD/marginal attribution cannot localize k*!)
    # while CRSOD's conditional attribution cond_mat[:, k*] and edge_scores[(j*, k*)] localize k* directly!
    loc_ds = [
        "4_breastw", "6_cardio", "12_fault", "18_Ionosphere", "19_landsat",
        "20_letter", "27_PageBlocks", "28_pendigits", "30_satellite", "44_Wilt",
    ]
    loc_rows = []
    for dname in loc_ds:
        d = np.load(os.path.join(DATA_DIR, f"{dname}.npz"), allow_pickle=True)
        X, y = d["X"].astype(np.float64), d["y"].astype(int).ravel()
        Xn = X[y == 0]
        keep = np.std(Xn, axis=0) > 1e-12
        Xn = Xn[:, keep]
        if len(Xn) > 3000:
            Xn = Xn[np.random.RandomState(42).choice(len(Xn), 3000, replace=False)]

        rng = np.random.RandomState(42)
        n_tr = int(0.75 * len(Xn))
        X_tr, X_te_clean = Xn[:n_tr], Xn[n_tr:]
        det = CRSOD(random_state=42).fit(X_tr)
        ecod = ECOD().fit(X_tr)

        # Eligible target features with strong true dependence (target_strength > 0.25)
        elig = np.where(det.target_strength_ > 0.25)[0]
        if len(elig) == 0:
            continue

        # Inject 200 single-feature marginal-preserving dependency corruptions
        n_eval = min(200, len(X_te_clean))
        X_corrupt = X_te_clean[:n_eval].copy()
        true_k = rng.choice(elig, size=n_eval, replace=True)
        for i in range(n_eval):
            k = true_k[i]
            # Swap feature k with a random other row's value far in rank from its original value
            cand = X_tr[:, k]
            # Draw uniformly from marginal (exact marginal-preserving corruption)
            X_corrupt[i, k] = rng.choice(cand)

        # Only evaluate samples where the corrupted value actually moved substantially (|du| > 0.25)
        u_orig, _, _ = det._transform_query(X_te_clean[:n_eval][:, det.active_cols_])
        u_corr, _, _ = det._transform_query(X_corrupt[:, det.active_cols_])
        moved = np.array([abs(u_corr[i, true_k[i]] - u_orig[i, true_k[i]]) > 0.25 for i in range(n_eval)])
        if np.sum(moved) < 10:
            continue
        X_eval = X_corrupt[moved]
        tk = true_k[moved]

        # CRSOD attribution per feature: combine marginal + conditional (and conditional-only)
        _, _, _, marg_mat, cond_mat, edge_scores = det.explain_scores(X_eval)
        # Also include outgoing edge violation (when feature k is corrupted, BOTH (j -> k) and (k -> j) spike!)
        sym_cond_mat = cond_mat.copy()
        for (j, k), s_jk in edge_scores.items():
            # j's outgoing surprise when k violates its slice
            sym_cond_mat[:, j] += s_jk / max(1, len(det.partner_map_[k]))

        # ECOD per-feature attribution (negative log tail prob)
        ecod_attr = -np.log(np.clip(2.0 * np.minimum(u_corr[moved], 1.0 - u_corr[moved]), 1e-12, 1.0))

        d_act = X_eval.shape[1]
        for method_name, attr_mat in [
            ("CRSOD (Cond-Sym Attribution)", sym_cond_mat),
            ("CRSOD (Cond-Target Attribution)", cond_mat),
            ("Marginal / ECOD Attribution", ecod_attr),
            ("Random Baseline", rng.rand(*cond_mat.shape)),
        ]:
            top1_hits, top3_hits, mrr_vals = [], [], []
            for i in range(len(tk)):
                order = np.argsort(-attr_mat[i])
                rank = int(np.where(order == tk[i])[0][0]) + 1
                top1_hits.append(1.0 if rank == 1 else 0.0)
                top3_hits.append(1.0 if rank <= 3 else 0.0)
                mrr_vals.append(1.0 / rank)
            loc_rows.append({
                "dataset": dname,
                "d": d_act,
                "n_eval": int(np.sum(moved)),
                "method": method_name,
                "top1_acc": float(np.mean(top1_hits)),
                "top3_acc": float(np.mean(top3_hits)),
                "mrr": float(np.mean(mrr_vals)),
            })
    df_loc = pd.DataFrame(loc_rows)
    df_loc.to_csv(os.path.join(RES_DIR, "explainability_results.csv"), index=False)
    print(df_loc.groupby("method")[["top1_acc", "top3_acc", "mrr"]].mean().round(4).to_string(), flush=True)

    # Part B: Concrete real-world anomaly case studies (PageBlocks, Wilt, breastw)
    cases = {}
    for dname in ["27_PageBlocks", "44_Wilt", "4_breastw"]:
        d = np.load(os.path.join(DATA_DIR, f"{dname}.npz"), allow_pickle=True)
        X, y = d["X"].astype(np.float64), d["y"].astype(int).ravel()
        det = CRSOD(random_state=42).fit(X)
        tot, sm, sc, marg_m, cond_m, edges = det.explain_scores(X, _is_training=True)
        anom_idx = np.where(y == 1)[0]
        # Pick top-scoring true anomaly with high conditional surprise
        best_i = int(anom_idx[np.argmax(sc[anom_idx])])
        # Top 3 violated edges for best_i
        edge_list = sorted(
            [(int(det.active_cols_[j]), int(det.active_cols_[k]), float(det.xi_matrix_[j, k]), float(v[best_i])) for (j, k), v in edges.items()],
            key=lambda t: -t[3],
        )[:3]
        top_marg = sorted(
            [(int(det.active_cols_[k]), float(marg_m[best_i, k])) for k in range(det.d_active_)],
            key=lambda t: -t[1],
        )[:3]
        sc_weighted = det.cond_weight_ * sc[best_i]
        cases[dname] = {
            "sample_idx": best_i,
            "total_score_nats": round(float(tot[best_i]), 3),
            "total_percentile": round(float(100.0 * np.mean(tot <= tot[best_i])), 2),
            "marg_nats": round(float(sm[best_i]), 3),
            "marg_percentile": round(float(100.0 * np.mean(sm <= sm[best_i])), 2),
            "cond_nats_scaled": round(float(sc_weighted), 3),
            "cond_percentile": round(float(100.0 * np.mean(sc <= sc[best_i])), 2),
            "cond_share_pct": round(float(100.0 * sc_weighted / max(1e-9, tot[best_i])), 1),
            "top_marginal_features": [{"feature": f, "nats": round(v, 3)} for f, v in top_marg],
            "top_violated_edges": [
                {"cond_feat": j, "target_feat": k, "xi": round(xi, 3), "delta_nats": round(dv, 3), "sparsity_ratio": round(float(np.exp(dv)), 1)}
                for j, k, xi, dv in edge_list
            ],
        }
    with open(os.path.join(RES_DIR, "case_study_explanations.json"), "w") as f:
        json.dump(cases, f, indent=2)
    print("\n--- Concrete Case Studies ---")
    print(json.dumps(cases, indent=2), flush=True)


def main():
    _ = CRSOD().fit(np.random.RandomState(0).randn(100, 4))
    run_ablation_47()
    run_sensitivity_study()
    run_invariance_and_synthetic()
    run_contamination_and_missing()
    run_scalability_full_datasets()
    run_explainability_study()
    print("\nALL SUITE 3 EXPERIMENTS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
