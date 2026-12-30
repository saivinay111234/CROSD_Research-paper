"""
Pilot benchmark:
1. Six controlled synthetic anomaly geometries (including invariance & noise-flooding).
2. 15 diverse real-world ADBench datasets comparing CRSOD design variants vs canonical baselines.
"""
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from pyod.models.ecod import ECOD
from pyod.models.copod import COPOD
from pyod.models.hbos import HBOS
from pyod.models.iforest import IForest
from pyod.models.lof import LOF
from pyod.models.knn import KNN
from pyod.models.pca import PCA as PyOD_PCA

from crsod import CRSOD

warnings.filterwarnings("ignore")


def make_synthetic_suites(seed=42):
    rng = np.random.RandomState(seed)
    suites = {}

    # S1: Marginal-preserving Linear Dependency (d=6, 3 correlated pairs, anomalies permute features)
    n_in, n_out = 1000, 60
    cov = np.eye(6)
    for p in [(0, 1), (2, 3), (4, 5)]:
        cov[p[0], p[1]] = cov[p[1], p[0]] = 0.92
    X_in = rng.multivariate_normal(np.zeros(6), cov, size=n_in)
    # Dependency anomalies: exact same marginals, break correlation by independent draws
    X_out = rng.normal(0, 1, size=(n_out, 6))
    suites["S1_LinearDep"] = (np.vstack([X_in, X_out]), np.array([0] * n_in + [1] * n_out))

    # S2: Nonlinear Non-Monotonic Quadratic (X2 = X1^2 + eps, X4 = sin(2*X3) + eps, + 4 noise)
    X_in = np.zeros((n_in, 8))
    X_in[:, 0] = rng.uniform(-2, 2, n_in)
    X_in[:, 1] = X_in[:, 0] ** 2 + rng.normal(0, 0.15, n_in)
    X_in[:, 2] = rng.uniform(-np.pi, np.pi, n_in)
    X_in[:, 3] = np.sin(X_in[:, 2]) + rng.normal(0, 0.12, n_in)
    X_in[:, 4:] = rng.normal(0, 1, (n_in, 4))
    # Marginal-preserving dependency anomalies: permute X1 and X3 independently!
    X_out = X_in[:n_out].copy()
    X_out[:, 1] = rng.choice(X_in[:, 1], size=n_out, replace=True)
    X_out[:, 3] = rng.choice(X_in[:, 3], size=n_out, replace=True)
    suites["S2_NonlinearDep"] = (np.vstack([X_in, X_out]), np.array([0] * n_in + [1] * n_out))

    # S3: Bimodal Ring / Circle Manifold (interior-hole anomalies at center!)
    theta = rng.uniform(0, 2 * np.pi, n_in)
    rad = 1.0 + rng.normal(0, 0.06, n_in)
    X_in = np.column_stack([rad * np.cos(theta), rad * np.sin(theta), rng.normal(0, 1, (n_in, 4))])
    # Interior hole anomalies near (0, 0) -- completely normal marginals!
    X_out = np.column_stack([rng.normal(0, 0.18, (n_out, 2)), rng.normal(0, 1, (n_out, 4))])
    suites["S3_BimodalRing"] = (np.vstack([X_in, X_out]), np.array([0] * n_in + [1] * n_out))

    # S4: Monotonically Warped Heavy-Tailed Dependency (exp/cube/sinh distortion)
    X_base, y_base = suites["S1_LinearDep"]
    X_warp = X_base.copy()
    X_warp[:, 0] = np.exp(2.2 * X_warp[:, 0])
    X_warp[:, 1] = np.sinh(1.5 * X_warp[:, 1]) * 1e4
    X_warp[:, 2] = (X_warp[:, 2] ** 3) * 1e-3
    X_warp[:, 3] = np.exp(1.8 * X_warp[:, 3])
    suites["S4_WarpedHeavyTail"] = (X_warp, y_base)

    # S5: High-D Irrelevant Noise Flooding (2 coupled features + 50 i.i.d. uniform noise)
    x0 = rng.normal(0, 1, n_in)
    x1 = 0.95 * x0 + np.sqrt(1 - 0.95 ** 2) * rng.normal(0, 1, n_in)
    X_in = np.column_stack([x0, x1, rng.uniform(-1, 1, (n_in, 50))])
    X_out = np.column_stack([rng.normal(0, 1, (n_out, 2)), rng.uniform(-1, 1, (n_out, 50))])
    suites["S5_NoiseFlood50D"] = (np.vstack([X_in, X_out]), np.array([0] * n_in + [1] * n_out))

    # S6: Mixed Global + Local Multi-Cluster
    c1 = rng.multivariate_normal([-3, -3, 0, 0], 0.3 * np.eye(4), n_in // 2)
    c2 = rng.multivariate_normal([3, 3, 0, 0], 0.3 * np.eye(4), n_in // 2)
    X_in = np.vstack([c1, c2])
    # Half global outliers, half local off-diagonal (-3, 3) / (3, -3)
    o_glob = rng.uniform(-8, 8, (n_out // 2, 4))
    o_loc = np.column_stack([
        rng.choice([-3.0, 3.0], n_out // 2) + rng.normal(0, 0.3, n_out // 2),
        np.zeros(n_out // 2),
        rng.normal(0, 0.5, (n_out // 2, 2)),
    ])
    o_loc[:, 1] = -o_loc[:, 0] + rng.normal(0, 0.3, n_out // 2)
    X_out = np.vstack([o_glob, o_loc])
    suites["S6_MixedGlobalLocal"] = (np.vstack([X_in, X_out]), np.array([0] * n_in + [1] * n_out))

    return suites


def eval_models_transductive(X, y, models):
    res = {}
    X_std = StandardScaler().fit_transform(X)
    for name, fn in models.items():
        t0 = time.perf_counter()
        try:
            X_use = X if name.startswith("CRSOD") or name in ("ECOD", "COPOD", "HBOS", "IForest") else X_std
            scores = fn(X_use)
            auc = roc_auc_score(y, scores)
            ap = average_precision_score(y, scores)
        except Exception as e:
            auc, ap = np.nan, np.nan
            print(f"  [ERR] {name}: {e}")
        res[name] = (auc, ap, time.perf_counter() - t0)
    return res


def get_pilot_models():
    return {
        "ECOD": lambda X: ECOD().fit(X).decision_scores_,
        "COPOD": lambda X: COPOD().fit(X).decision_scores_,
        "HBOS": lambda X: HBOS().fit(X).decision_scores_,
        "IForest": lambda X: IForest(random_state=42).fit(X).decision_scores_,
        "KNN": lambda X: KNN().fit(X).decision_scores_,
        "LOF": lambda X: LOF().fit(X).decision_scores_,
        "PCA": lambda X: PyOD_PCA().fit(X).decision_scores_,
        "CRSOD_signed": lambda X: CRSOD(mode="signed", aggregation="weighted", marginal_type="tail").fit(X).decision_scores_,
        "CRSOD_clipped": lambda X: CRSOD(mode="clipped", aggregation="weighted", marginal_type="tail").fit(X).decision_scores_,
        "CRSOD_probit": lambda X: CRSOD(mode="signed", aggregation="weighted", marginal_type="probit").fit(X).decision_scores_,
        "CRSOD_chowliu": lambda X: CRSOD(mode="signed", aggregation="chow_liu", marginal_type="tail").fit(X).decision_scores_,
        "CRSOD_maxp": lambda X: CRSOD(mode="clipped", aggregation="max_partner", marginal_type="tail").fit(X).decision_scores_,
    }


def main():
    models = get_pilot_models()

    # Warm up Numba JIT once
    _ = CRSOD().fit(np.random.RandomState(0).randn(100, 4))

    print("=== PART 1: SYNTHETIC GEOMETRY STRESS TESTS (AUROC) ===")
    suites = make_synthetic_suites(42)
    syn_rows = []
    for sname, (X, y) in suites.items():
        res = eval_models_transductive(X, y, models)
        row = {"Scenario": sname}
        for mname, (auc, ap, dt) in res.items():
            row[mname] = round(auc, 4)
        syn_rows.append(row)
    df_syn = pd.DataFrame(syn_rows)
    print(df_syn.to_string(index=False))

    # Exact monotone invariance numerical verification
    X_s1, _ = suites["S1_LinearDep"]
    X_s4, _ = suites["S4_WarpedHeavyTail"]
    s_orig = CRSOD(mode="signed").fit(X_s1).decision_scores_
    s_warp = CRSOD(mode="signed").fit(X_s4).decision_scores_
    max_diff = np.max(np.abs(s_orig - s_warp))
    print(f"\n[Invariance Check] max |CRSOD(X) - CRSOD(phi(X))| = {max_diff:.3e}")

    print("\n=== PART 2: 15-DATASET REAL ADBENCH PILOT (AUROC) ===")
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
            rng = np.random.RandomState(42)
            idx = rng.choice(len(X), 6000, replace=False)
            X, y = X[idx], y[idx]
        res = eval_models_transductive(X, y, models)
        row = {"Dataset": fname.replace(".npz", "")}
        for mname, (auc, ap, dt) in res.items():
            row[mname] = round(auc, 4)
        real_rows.append(row)
    df_real = pd.DataFrame(real_rows)
    print(df_real.to_string(index=False))
    print("\n--- Mean AUROC across 15 pilot real datasets ---")
    means = df_real.drop(columns=["Dataset"]).mean().sort_values(ascending=False)
    for k, v in means.items():
        print(f"  {k:16s}: {v:.4f}")


if __name__ == "__main__":
    main()
