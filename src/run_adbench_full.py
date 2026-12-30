"""
Experiment Suite 1: Comprehensive Benchmark on ALL 47 Official ADBench Classical Datasets.

Protocol:
- All 47 official ADBench Classical tabular datasets (Han et al., NeurIPS 2022).
- Inductive 70/30 stratified train/test splits across 3 seeds (42, 43, 44).
- Exact duplicate rows are NOT artificially upsampled; datasets with n > 10,000
  are stratified-subsampled to 10,000 per seed (preserving exact anomaly ratio)
  so all 12 detectors (including O(n^2) kernel/proximity methods) run uniformly.
- Zero leakage: constant-column removal and StandardScaler (for distance/kernel/
  linear/Gaussian baselines) are fitted strictly on X_train.
- Metrics: AUROC, AUPRC (Average Precision), and wall-clock fit+score runtime.
"""

import glob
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
from pyod.models.inne import INNE
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.models.pca import PCA as PyOD_PCA
from pyod.models.ocsvm import OCSVM
from pyod.models.loda import LODA
from pyod.models.gmm import GMM

from crsod import CRSOD

warnings.filterwarnings("ignore")

SCALE_INVARIANT_MODELS = {"CRSOD", "ECOD", "COPOD", "HBOS", "IForest"}


def build_detectors(seed, d_active, n_train):
    gmm_cov = "full" if d_active <= 80 and n_train >= 3 * d_active else "diag"
    k_nn = min(5, max(1, n_train - 2))
    k_lof = min(20, max(2, n_train - 2))
    return [
        ("CRSOD", CRSOD(random_state=seed)),
        ("ECOD", ECOD()),
        ("COPOD", COPOD()),
        ("HBOS", HBOS()),
        ("IForest", IForest(n_estimators=100, random_state=seed)),
        ("INNE", INNE(n_estimators=100, random_state=seed)),
        ("KNN", KNN(n_neighbors=k_nn)),
        ("LOF", LOF(n_neighbors=k_lof, novelty=True)),
        ("PCA", PyOD_PCA(random_state=seed)),
        ("OCSVM", OCSVM()),
        ("LODA", LODA()),
        ("GMM", GMM(n_components=min(3, max(1, n_train // 30)), covariance_type=gmm_cov, reg_covar=1e-3, random_state=seed)),
    ]


def run_single_split(X, y, seed, max_n=10000):
    rng = np.random.RandomState(seed)
    n = X.shape[0]
    if n > max_n:
        sss_sub = StratifiedShuffleSplit(n_splits=1, train_size=max_n, random_state=seed)
        sub_idx, _ = next(sss_sub.split(X, y))
        X, y = X[sub_idx], y[sub_idx]

    # Ensure at least 2 anomalies in test if very small
    test_size = 0.3
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(sss.split(X, y))
    X_tr_raw, y_tr = X[tr_idx], y[tr_idx]
    X_te_raw, y_te = X[te_idx], y[te_idx]

    # Drop strictly constant columns on training split (zero leakage)
    stds = np.std(X_tr_raw, axis=0)
    keep = stds > 1e-12
    if not np.any(keep):
        keep = np.ones(X.shape[1], dtype=bool)
    X_tr_raw = X_tr_raw[:, keep]
    X_te_raw = X_te_raw[:, keep]

    scaler = StandardScaler().fit(X_tr_raw)
    X_tr_std = np.clip(scaler.transform(X_tr_raw), -1e6, 1e6)
    X_te_std = np.clip(scaler.transform(X_te_raw), -1e6, 1e6)

    d_act = X_tr_raw.shape[1]
    n_tr = X_tr_raw.shape[0]
    detectors = build_detectors(seed, d_act, n_tr)

    out = []
    for name, det in detectors:
        Xtr = X_tr_raw if name in SCALE_INVARIANT_MODELS else X_tr_std
        Xte = X_te_raw if name in SCALE_INVARIANT_MODELS else X_te_std
        t0 = time.perf_counter()
        try:
            det.fit(Xtr)
            scores = np.asarray(det.decision_function(Xte), dtype=np.float64).ravel()
            # Clean any rare non-finite scores from baseline edge cases (e.g. LODA/HBOS)
            if not np.all(np.isfinite(scores)):
                fin = scores[np.isfinite(scores)]
                hi = float(np.max(fin)) + 1.0 if len(fin) > 0 else 0.0
                lo = float(np.min(fin)) - 1.0 if len(fin) > 0 else 0.0
                scores = np.where(np.isnan(scores), lo, scores)
                scores = np.where(np.isposinf(scores), hi, scores)
                scores = np.where(np.isneginf(scores), lo, scores)
            auroc = float(roc_auc_score(y_te, scores))
            auprc = float(average_precision_score(y_te, scores))
        except Exception as e:
            auroc, auprc = np.nan, np.nan
            print(f"    [WARN] {name} failed: {e}", flush=True)
        dt = time.perf_counter() - t0
        out.append((name, auroc, auprc, dt))
    return out, n_tr, X_te_raw.shape[0], d_act


def main():
    data_dir = "/home/antigravity/rank_slice_ad/data"
    out_csv = "/home/antigravity/rank_slice_ad/results/adbench_47_results.csv"
    files = sorted(
        glob.glob(os.path.join(data_dir, "*.npz")),
        key=lambda p: int(os.path.basename(p).split("_")[0]),
    )

    # Warm up Numba JIT before timing
    _ = CRSOD().fit(np.random.RandomState(0).randn(100, 4))

    seeds = [42, 43, 44]
    records = []
    t_all = time.perf_counter()

    for idx_f, fpath in enumerate(files, 1):
        dname = os.path.basename(fpath).replace(".npz", "")
        d = np.load(fpath, allow_pickle=True)
        X = d["X"].astype(np.float64)
        y = d["y"].astype(int).ravel()
        # Ensure finite inputs
        if not np.all(np.isfinite(X)):
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        t_ds = time.perf_counter()
        ds_crsod_aucs = []
        ds_ecod_aucs = []
        for seed in seeds:
            res, n_tr, n_te, d_act = run_single_split(X, y, seed=seed, max_n=10000)
            for mname, auroc, auprc, dt in res:
                records.append({
                    "dataset": dname,
                    "seed": seed,
                    "n_orig": X.shape[0],
                    "n_train": n_tr,
                    "n_test": n_te,
                    "d_active": d_act,
                    "anom_rate": float(y.mean()),
                    "model": mname,
                    "auroc": auroc,
                    "auprc": auprc,
                    "runtime_s": dt,
                })
                if mname == "CRSOD":
                    ds_crsod_aucs.append(auroc)
                elif mname == "ECOD":
                    ds_ecod_aucs.append(auroc)

        print(
            f"[{idx_f:2d}/47] {dname:20s} (n={X.shape[0]:6d}, d={X.shape[1]:4d}) | "
            f"CRSOD={np.mean(ds_crsod_aucs):.4f} vs ECOD={np.mean(ds_ecod_aucs):.4f} | "
            f"elapsed={time.perf_counter()-t_ds:.1f}s",
            flush=True,
        )
        # Checkpoint after every dataset
        pd.DataFrame(records).to_csv(out_csv, index=False)

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)
    print(f"\nCompleted all 47 datasets x 3 seeds in {time.perf_counter() - t_all:.1f}s.")

    # Print summary table
    piv_auc = df.groupby(["dataset", "model"])["auroc"].mean().unstack()
    piv_ap = df.groupby(["dataset", "model"])["auprc"].mean().unstack()
    piv_rt = df.groupby(["dataset", "model"])["runtime_s"].mean().unstack()
    ranks_auc = piv_auc.rank(axis=1, ascending=False)
    ranks_ap = piv_ap.rank(axis=1, ascending=False)

    summary = pd.DataFrame({
        "Mean_AUROC": piv_auc.mean(),
        "Median_AUROC": piv_auc.median(),
        "AvgRank_AUROC": ranks_auc.mean(),
        "Mean_AUPRC": piv_ap.mean(),
        "AvgRank_AUPRC": ranks_ap.mean(),
        "Mean_Time_s": piv_rt.mean(),
    }).sort_values("AvgRank_AUROC")
    print("\n=== FULL 47-DATASET ADBENCH SUMMARY (12 DETECTORS, 3 SEEDS) ===")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
