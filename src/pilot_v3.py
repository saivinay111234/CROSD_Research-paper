"""
Iteration 3: Test zero-MAD-safe robust standardization and excess-positive fusion
across:
  - 6 synthetic geometry stress tests
  - 15 pilot continuous/mixed real ADBench datasets
  - 3 discrete/binary ADBench datasets (8_celeba, 15_Hepatitis, 21_Lymphography)
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from pyod.models.ecod import ECOD
from pyod.models.copod import COPOD
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.lof import LOF

from crsod import CRSOD, _right_tail_neglogp
from pilot_benchmark import make_synthetic_suites

warnings.filterwarnings("ignore")


def robust_scale_safe(arr):
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    q90 = float(np.quantile(arr, 0.90))
    q75 = float(np.quantile(arr, 0.75))
    q25 = float(np.quantile(arr, 0.25))
    iqr_s = (q75 - q25) / 1.349
    upper_s = (q90 - med) / 1.2816
    scale = max(mad, iqr_s, upper_s)
    if scale < 1e-9:
        sd = float(np.std(arr))
        scale = sd if sd > 1e-9 else 1.0
    return med, scale


def eval_fusions_on_dataset(X, y):
    # Fit CRSOD once to extract raw s_marg, s_cond, and xi-scaled s_cond
    det = CRSOD(mode="ratio", fusion="sum", aggregation="weighted").fit(X)
    s_marg, s_cond, marg_mat, cond_mat, edge_scores = det._compute_components(X, _is_training=True)
    # Xi-scaled conditional sum: each target feature k weighted by its max partner xi_k
    s_cond_xi = np.sum(cond_mat * det.target_strength_[None, :], axis=1)

    # Also test signed ratio for comparison
    med_m, sc_m = robust_scale_safe(s_marg)
    med_c, sc_c = robust_scale_safe(s_cond)
    med_cx, sc_cx = robust_scale_safe(s_cond_xi)

    zm = (s_marg - med_m) / sc_m
    zc = (s_cond - med_c) / sc_c if det.has_cond_ else np.zeros_like(zm)
    zcx = (s_cond_xi - med_cx) / sc_cx if det.has_cond_ else np.zeros_like(zm)

    zmp = np.maximum(0.0, zm)
    zcp = np.maximum(0.0, zc)
    zcxp = np.maximum(0.0, zcx)

    # Softplus / smooth excess: log(1 + exp(z)) preserves ordering even below median while suppressing deep negative cancellation!
    sp_m = np.logaddexp(0.0, zm)
    sp_c = np.logaddexp(0.0, zc) if det.has_cond_ else np.zeros_like(zm)
    sp_cx = np.logaddexp(0.0, zcx) if det.has_cond_ else np.zeros_like(zm)

    # Fisher exact p-value
    nm = _right_tail_neglogp(np.sort(s_marg), s_marg)
    nc = _right_tail_neglogp(np.sort(s_cond), s_cond) if det.has_cond_ else np.zeros_like(nm)
    ncx = _right_tail_neglogp(np.sort(s_cond_xi), s_cond_xi) if det.has_cond_ else np.zeros_like(nm)

    # Baselines
    X_std = StandardScaler().fit_transform(X)
    scores_dict = {
        "ECOD": ECOD().fit(X).decision_scores_,
        "IForest": IForest(random_state=42).fit(X).decision_scores_,
        "KNN": KNN().fit(X_std).decision_scores_,
        "Z_sum": zm + zc,
        "Z_pos": zmp + zcp,
        "Z_softplus": sp_m + sp_c,
        "Z_sp_xi": sp_m + sp_cx,
        "Z_l2pos": np.sqrt(zmp ** 2 + zcp ** 2),
        "Z_max": np.maximum(zm, zc),
        "Fisher": nm + nc,
        "Fisher_xi": nm + ncx,
    }
    return {k: round(roc_auc_score(y, v), 4) for k, v in scores_dict.items()}


def main():
    _ = CRSOD().fit(np.random.RandomState(0).randn(100, 4))

    print("=== ITERATION 3: SYNTHETIC STRESS TESTS ===")
    suites = make_synthetic_suites(42)
    srows = []
    for sname, (X, y) in suites.items():
        r = {"Scenario": sname}
        r.update(eval_fusions_on_dataset(X, y))
        srows.append(r)
    df_s = pd.DataFrame(srows)
    print(df_s.to_string(index=False))
    print("\n--- Synthetic Mean AUROC ---")
    for k, v in df_s.drop(columns=["Scenario"]).mean().sort_values(ascending=False).items():
        print(f"  {k:12s}: {v:.4f}")

    print("\n=== ITERATION 3: 15 PILOT + 3 DISCRETE/BINARY REAL DATASETS ===")
    files = [
        "2_annthyroid.npz", "4_breastw.npz", "6_cardio.npz", "7_Cardiotocography.npz",
        "12_fault.npz", "14_glass.npz", "18_Ionosphere.npz", "20_letter.npz",
        "23_mammography.npz", "27_PageBlocks.npz", "28_pendigits.npz",
        "30_satellite.npz", "38_thyroid.npz", "40_vowels.npz", "44_Wilt.npz",
        "8_celeba.npz", "15_Hepatitis.npz", "21_Lymphography.npz",
    ]
    rrows = []
    for fname in files:
        d = np.load(f"/home/antigravity/rank_slice_ad/data/{fname}", allow_pickle=True)
        X, y = d["X"].astype(np.float64), d["y"].astype(int).ravel()
        if len(X) > 6000:
            idx = np.random.RandomState(42).choice(len(X), 6000, replace=False)
            X, y = X[idx], y[idx]
        r = {"Dataset": fname.replace(".npz", "")}
        r.update(eval_fusions_on_dataset(X, y))
        rrows.append(r)
    df_r = pd.DataFrame(rrows)
    print(df_r.to_string(index=False))
    print("\n--- 18-Dataset Mean AUROC (15 Pilot + 3 Discrete) ---")
    for k, v in df_r.drop(columns=["Dataset"]).mean().sort_values(ascending=False).items():
        print(f"  {k:12s}: {v:.4f}")


if __name__ == "__main__":
    main()
