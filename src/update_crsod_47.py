"""Update CRSOD rows in results/adbench_47_results.csv using final locked CRSOD v2.0."""
import glob
import os
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit
from crsod import CRSOD

warnings.filterwarnings("ignore")


def main():
    rng = np.random.RandomState(42)
    X_test = rng.randn(400, 6)
    X_warp = np.column_stack([
        np.exp(0.7 * X_test[:, 0]),
        np.sinh(X_test[:, 1]) * 1e4,
        X_test[:, 2] ** 3,
        np.arctan(X_test[:, 3]) - 500.0,
        np.exp(X_test[:, 4]) + 2.0 * X_test[:, 4],
        10.0 * X_test[:, 5] + 1234.5,
    ])
    s0 = CRSOD(random_state=42).fit(X_test).decision_scores_
    s1 = CRSOD(random_state=42).fit(X_warp).decision_scores_
    diff = float(np.max(np.abs(s0 - s1)))
    print(f"Exact Strict Monotone Invariance Check: max |CRSOD(X) - CRSOD(phi(X))| = {diff:.3e}", flush=True)
    assert diff < 1e-12, "Invariance check failed!"

    csv_path = "/home/antigravity/rank_slice_ad/results/adbench_47_results.csv"
    df_old = pd.read_csv(csv_path)
    df_base = df_old[df_old["model"] != "CRSOD"].copy()

    files = sorted(
        glob.glob("/home/antigravity/rank_slice_ad/data/*.npz"),
        key=lambda p: int(os.path.basename(p).split("_")[0]),
    )
    # Warmup JIT
    _ = CRSOD().fit(np.random.RandomState(0).randn(100, 4))

    new_rows = []
    t0_all = time.perf_counter()
    for fpath in files:
        dname = os.path.basename(fpath).replace(".npz", "")
        d = np.load(fpath, allow_pickle=True)
        X_orig, y_orig = d["X"].astype(np.float64), d["y"].astype(int).ravel()
        if not np.all(np.isfinite(X_orig)):
            X_orig = np.nan_to_num(X_orig, nan=0.0, posinf=0.0, neginf=0.0)
        for seed in [42, 43, 44]:
            X, y = X_orig, y_orig
            if len(X) > 10000:
                sss_sub = StratifiedShuffleSplit(n_splits=1, train_size=10000, random_state=seed)
                sub_idx, _ = next(sss_sub.split(X, y))
                X, y = X[sub_idx], y[sub_idx]
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
            tr_idx, te_idx = next(sss.split(X, y))
            X_tr, X_te, y_te = X[tr_idx], X[te_idx], y[te_idx]
            keep = np.std(X_tr, axis=0) > 1e-12
            if np.any(keep):
                X_tr, X_te = X_tr[:, keep], X_te[:, keep]

            t0 = time.perf_counter()
            det = CRSOD(random_state=seed).fit(X_tr)
            scores = det.decision_function(X_te)
            dt = time.perf_counter() - t0
            assert np.all(np.isfinite(scores)), f"Non-finite CRSOD scores on {dname}"
            new_rows.append({
                "dataset": dname,
                "seed": seed,
                "n_orig": X_orig.shape[0],
                "n_train": X_tr.shape[0],
                "n_test": X_te.shape[0],
                "d_active": X_tr.shape[1],
                "anom_rate": float(y_orig.mean()),
                "model": "CRSOD",
                "auroc": float(roc_auc_score(y_te, scores)),
                "auprc": float(average_precision_score(y_te, scores)),
                "runtime_s": dt,
            })

    df_final = pd.concat([df_base, pd.DataFrame(new_rows)], ignore_index=True)
    df_final.to_csv(csv_path, index=False)
    print(f"\nUpdated CRSOD v2.0 across all 47 datasets x 3 seeds in {time.perf_counter()-t0_all:.1f}s!", flush=True)

    piv_auc = df_final.groupby(["dataset", "model"])["auroc"].mean().unstack()
    piv_ap = df_final.groupby(["dataset", "model"])["auprc"].mean().unstack()
    piv_rt = df_final.groupby(["dataset", "model"])["runtime_s"].mean().unstack()
    summary = pd.DataFrame({
        "Mean_AUROC": piv_auc.mean(),
        "Median_AUROC": piv_auc.median(),
        "AvgRank_AUROC": piv_auc.rank(axis=1, ascending=False).mean(),
        "Mean_AUPRC": piv_ap.mean(),
        "AvgRank_AUPRC": piv_ap.rank(axis=1, ascending=False).mean(),
        "Mean_Time_s": piv_rt.mean(),
    }).sort_values("AvgRank_AUROC")
    print("\n=== LOCKED FINAL 47-DATASET ADBENCH SUMMARY (12 DETECTORS, 3 SEEDS) ===")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
