"""
Iteration 2 Pilot: Test Local Slice Typicality Ratio & Fisher Rank-P-Value Fusion
on 6 synthetic geometry stress tests + 15 real ADBench datasets.
"""
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from pyod.models.ecod import ECOD
from pyod.models.copod import COPOD
from pyod.models.hbos import HBOS
from pyod.models.iforest import IForest
from pyod.models.lof import LOF
from pyod.models.knn import KNN
from pyod.models.pca import PCA as PyOD_PCA

from crsod import CRSOD
from pilot_benchmark import make_synthetic_suites

warnings.filterwarnings("ignore")


def get_models():
    return {
        "ECOD": lambda X: ECOD().fit(X).decision_scores_,
        "COPOD": lambda X: COPOD().fit(X).decision_scores_,
        "IForest": lambda X: IForest(random_state=42).fit(X).decision_scores_,
        "KNN": lambda X: KNN().fit(X).decision_scores_,
        "LOF": lambda X: LOF().fit(X).decision_scores_,
        "R_sum": lambda X: CRSOD(mode="ratio", fusion="sum", aggregation="weighted").fit(X).decision_scores_,
        "R_fisher": lambda X: CRSOD(mode="ratio", fusion="fisher", aggregation="weighted").fit(X).decision_scores_,
        "R_fishW": lambda X: CRSOD(mode="ratio", fusion="fisher_w", aggregation="weighted").fit(X).decision_scores_,
        "R_maxp": lambda X: CRSOD(mode="ratio", fusion="max_p", aggregation="weighted").fit(X).decision_scores_,
        "R_zscore": lambda X: CRSOD(mode="ratio", fusion="zscore", aggregation="weighted").fit(X).decision_scores_,
        "RS_fisher": lambda X: CRSOD(mode="ratio_signed", fusion="fisher", aggregation="weighted").fit(X).decision_scores_,
        "R_mPart_f": lambda X: CRSOD(mode="ratio", fusion="fisher", aggregation="max_partner").fit(X).decision_scores_,
        "R_mPart_s": lambda X: CRSOD(mode="ratio", fusion="sum", aggregation="max_partner").fit(X).decision_scores_,
    }


def eval_models(X, y, models):
    X_std = StandardScaler().fit_transform(X)
    row = {}
    for name, fn in models.items():
        X_use = X if name.startswith("R") or name in ("ECOD", "COPOD", "IForest") else X_std
        scores = fn(X_use)
        row[name] = round(roc_auc_score(y, scores), 4)
    return row


def main():
    models = get_models()
    _ = CRSOD().fit(np.random.RandomState(0).randn(100, 4))

    print("=== ITERATION 2: SYNTHETIC GEOMETRY STRESS TESTS (AUROC) ===")
    suites = make_synthetic_suites(42)
    syn_rows = []
    for sname, (X, y) in suites.items():
        row = {"Scenario": sname}
        row.update(eval_models(X, y, models))
        syn_rows.append(row)
    df_syn = pd.DataFrame(syn_rows)
    print(df_syn.to_string(index=False))
    print("\n--- Synthetic Mean AUROC ---")
    for k, v in df_syn.drop(columns=["Scenario"]).mean().sort_values(ascending=False).items():
        print(f"  {k:12s}: {v:.4f}")

    # Monotone invariance check on new default
    X_s1, _ = suites["S1_LinearDep"]
    X_s4, _ = suites["S4_WarpedHeavyTail"]
    s1 = CRSOD(mode="ratio", fusion="fisher").fit(X_s1).decision_scores_
    s4 = CRSOD(mode="ratio", fusion="fisher").fit(X_s4).decision_scores_
    print(f"\n[Invariance Check] max |CRSOD_v2(X) - CRSOD_v2(phi(X))| = {np.max(np.abs(s1 - s4)):.3e}")

    print("\n=== ITERATION 2: 15-DATASET REAL ADBENCH PILOT (AUROC) ===")
    pilot_files = [
        "2_annthyroid.npz", "4_breastw.npz", "6_cardio.npz", "7_Cardiotocography.npz",
        "12_fault.npz", "14_glass.npz", "18_Ionosphere.npz", "20_letter.npz",
        "23_mammography.npz", "27_PageBlocks.npz", "28_pendigits.npz",
        "30_satellite.npz", "38_thyroid.npz", "40_vowels.npz", "44_Wilt.npz",
    ]
    real_rows = []
    for fname in pilot_files:
        d = np.load(f"/home/antigravity/rank_slice_ad/data/{fname}", allow_pickle=True)
        X, y = d["X"].astype(np.float64), d["y"].astype(int).ravel()
        if len(X) > 6000:
            idx = np.random.RandomState(42).choice(len(X), 6000, replace=False)
            X, y = X[idx], y[idx]
        row = {"Dataset": fname.replace(".npz", "")}
        row.update(eval_models(X, y, models))
        real_rows.append(row)
    df_real = pd.DataFrame(real_rows)
    print(df_real.to_string(index=False))
    print("\n--- Real 15-Dataset Mean AUROC ---")
    for k, v in df_real.drop(columns=["Dataset"]).mean().sort_values(ascending=False).items():
        print(f"  {k:12s}: {v:.4f}")


if __name__ == "__main__":
    main()
