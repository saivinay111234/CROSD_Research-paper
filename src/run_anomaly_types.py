"""
Experiment Suite 2: ADBench Four-Type Anomaly Mechanism Stress Test
(Global, Local, Dependency, Clustered) across 20 diverse real ADBench datasets x 3 seeds.

Follows Han et al. (NeurIPS 2022) Section 3.3 anomaly generation mechanisms on real
normal tabular distributions, strictly eliminating duplicate rows and enforcing
70/30 stratified inductive evaluation.
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from run_adbench_full import build_detectors, SCALE_INVARIANT_MODELS
from crsod import CRSOD

warnings.filterwarnings("ignore")

DATASETS_20 = [
    "2_annthyroid", "4_breastw", "6_cardio", "7_Cardiotocography",
    "12_fault", "18_Ionosphere", "19_landsat", "20_letter",
    "22_magic.gamma", "23_mammography", "27_PageBlocks", "28_pendigits",
    "29_Pima", "30_satellite", "31_satimage-2", "35_SpamBase",
    "38_thyroid", "40_vowels", "41_Waveform", "44_Wilt",
]


def generate_mechanism_anomalies(X_norm, n_anom, mechanism, rng):
    """
    Generate synthetic anomalies of the specified ADBench mechanism from real normal rows X_norm.
    """
    n, d = X_norm.shape
    if mechanism == "global":
        # Exact ADBench global anomalies: uniform over expanded marginal hyperbox [min - 0.1*R, max + 0.1*R]
        # with at least one coordinate outside [q01, q99] or standard ADBench alpha=1.1 uniform
        lo = np.min(X_norm, axis=0)
        hi = np.max(X_norm, axis=0)
        center = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo) * 1.1 + 1e-6
        X_a = rng.uniform(center - half, center + half, size=(n_anom, d))
        return X_a

    elif mechanism == "dependency":
        # Exact marginal-preserving dependency-breaking anomalies (exact empirical independence copula)
        X_a = np.empty((n_anom, d), dtype=np.float64)
        for j in range(d):
            X_a[:, j] = rng.choice(X_norm[:, j], size=n_anom, replace=True)
        return X_a

    elif mechanism == "local":
        # ADBench local anomalies: GMM fitted on normal rows, covariance scaled by alpha=5.0
        scaler = StandardScaler().fit(X_norm)
        Z = scaler.transform(X_norm)
        n_comp = min(5, max(1, n // 150))
        gmm = GaussianMixture(n_components=n_comp, covariance_type="full", reg_covar=1e-3, random_state=int(rng.randint(1e6)))
        gmm.fit(Z)
        comps = rng.choice(n_comp, size=n_anom, p=gmm.weights_)
        Z_a = np.empty((n_anom, d), dtype=np.float64)
        for c in range(n_comp):
            mask = comps == c
            cnt = int(np.sum(mask))
            if cnt > 0:
                Z_a[mask] = rng.multivariate_normal(gmm.means_[c], 5.0 * gmm.covariances_[c], size=cnt)
        return scaler.inverse_transform(Z_a)

    elif mechanism == "clustered":
        # ADBench clustered anomalies: compact shifted cluster away from normal bulk
        scaler = StandardScaler().fit(X_norm)
        Z = scaler.transform(X_norm)
        n_comp = min(5, max(1, n // 150))
        gmm = GaussianMixture(n_components=n_comp, covariance_type="full", reg_covar=1e-3, random_state=int(rng.randint(1e6)))
        gmm.fit(Z)
        # Pick largest normal component, scale/shift mean to form a dense anomalous cluster
        c0 = int(np.argmax(gmm.weights_))
        mu = gmm.means_[c0]
        direction = rng.normal(0, 1, size=d)
        direction /= (np.linalg.norm(direction) + 1e-12)
        shift_mu = mu + 3.5 * direction * np.sqrt(max(1.0, d / 4.0))
        Z_a = rng.multivariate_normal(shift_mu, 0.25 * gmm.covariances_[c0], size=n_anom)
        return scaler.inverse_transform(Z_a)

    else:
        raise ValueError(f"Unknown mechanism: {mechanism}")


def main():
    out_csv = "/home/antigravity/rank_slice_ad/results/adbench_4types_results.csv"
    _ = CRSOD().fit(np.random.RandomState(0).randn(100, 4))

    mechanisms = ["global", "local", "dependency", "clustered"]
    seeds = [42, 43, 44]
    records = []
    t0_all = time.perf_counter()

    for ds_i, dname in enumerate(DATASETS_20, 1):
        d = np.load(f"/home/antigravity/rank_slice_ad/data/{dname}.npz", allow_pickle=True)
        X_all = d["X"].astype(np.float64)
        y_all = d["y"].astype(int).ravel()
        X_norm = X_all[y_all == 0]
        # Remove exact duplicate rows so small-k neighbor methods are not artificially inflated
        X_norm_c = np.ascontiguousarray(X_norm)
        rv = X_norm_c.view(np.dtype((np.void, X_norm_c.dtype.itemsize * X_norm_c.shape[1]))).ravel()
        _, uniq_idx = np.unique(rv, return_index=True)
        X_norm = X_norm[np.sort(uniq_idx)]
        # Drop strictly constant columns
        keep = np.std(X_norm, axis=0) > 1e-12
        X_norm = X_norm[:, keep]

        t_ds = time.perf_counter()
        for mech in mechanisms:
            for seed in seeds:
                rng = np.random.RandomState(seed * 100 + ds_i)
                if len(X_norm) > 4000:
                    sub = rng.choice(len(X_norm), 4000, replace=False)
                    Xn = X_norm[sub]
                else:
                    Xn = X_norm.copy()
                n_anom = max(15, int(round(0.05 * len(Xn))))
                Xa = generate_mechanism_anomalies(Xn, n_anom, mech, rng)
                X = np.vstack([Xn, Xa])
                y = np.array([0] * len(Xn) + [1] * len(Xa), dtype=int)

                sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
                tr_idx, te_idx = next(sss.split(X, y))
                X_tr_raw, y_tr = X[tr_idx], y[tr_idx]
                X_te_raw, y_te = X[te_idx], y[te_idx]

                keep_tr = np.std(X_tr_raw, axis=0) > 1e-12
                X_tr_raw = X_tr_raw[:, keep_tr]
                X_te_raw = X_te_raw[:, keep_tr]

                scaler = StandardScaler().fit(X_tr_raw)
                X_tr_std = np.clip(scaler.transform(X_tr_raw), -1e6, 1e6)
                X_te_std = np.clip(scaler.transform(X_te_raw), -1e6, 1e6)

                detectors = build_detectors(seed, X_tr_raw.shape[1], X_tr_raw.shape[0])
                for mname, det in detectors:
                    Xtr = X_tr_raw if mname in SCALE_INVARIANT_MODELS else X_tr_std
                    Xte = X_te_raw if mname in SCALE_INVARIANT_MODELS else X_te_std
                    try:
                        det.fit(Xtr)
                        scores = np.asarray(det.decision_function(Xte), dtype=np.float64).ravel()
                        if not np.all(np.isfinite(scores)):
                            fin = scores[np.isfinite(scores)]
                            hi = float(np.max(fin)) + 1.0 if len(fin) > 0 else 0.0
                            lo = float(np.min(fin)) - 1.0 if len(fin) > 0 else 0.0
                            scores = np.where(np.isnan(scores), lo, scores)
                            scores = np.where(np.isposinf(scores), hi, scores)
                            scores = np.where(np.isneginf(scores), lo, scores)
                        auc = float(roc_auc_score(y_te, scores))
                        ap = float(average_precision_score(y_te, scores))
                    except Exception:
                        auc, ap = np.nan, np.nan
                    records.append({
                        "dataset": dname,
                        "mechanism": mech,
                        "seed": seed,
                        "model": mname,
                        "auroc": auc,
                        "auprc": ap,
                    })

        print(f"[{ds_i:2d}/20] {dname:20s} done in {time.perf_counter()-t_ds:.1f}s", flush=True)
        pd.DataFrame(records).to_csv(out_csv, index=False)

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)
    print(f"\nCompleted 4-type mechanism benchmark in {time.perf_counter()-t0_all:.1f}s.")
    piv = df.groupby(["model", "mechanism"])["auroc"].mean().unstack()[mechanisms]
    piv["Mean_4Types"] = piv.mean(axis=1)
    piv["Worst_Type"] = piv[mechanisms].min(axis=1)
    print("\n=== ADBENCH FOUR-TYPE MECHANISM SUMMARY (AUROC, 20 REAL DATASETS x 3 SEEDS) ===")
    print(piv.sort_values("Worst_Type", ascending=False).round(4).to_string())


if __name__ == "__main__":
    main()
