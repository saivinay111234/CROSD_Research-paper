import glob
import os
import numpy as np
import pandas as pd

data_dir = "/home/antigravity/rank_slice_ad/data"
files = sorted(glob.glob(os.path.join(data_dir, "*.npz")), key=lambda p: int(os.path.basename(p).split("_")[0]))

rows = []
for f in files:
    name = os.path.basename(f).replace(".npz", "")
    d = np.load(f, allow_pickle=True)
    X, y = d["X"], d["y"].astype(int).ravel()
    n, p = X.shape
    n_anom = int(y.sum())
    ratio = n_anom / n
    n_nan = int(np.isnan(X).sum()) if np.issubdtype(X.dtype, np.floating) else 0
    # Fast row uniqueness via byte view on contiguous float64
    Xc = np.ascontiguousarray(X, dtype=np.float64)
    row_view = Xc.view(np.dtype((np.void, Xc.dtype.itemsize * p))).ravel()
    n_unique = len(np.unique(row_view))
    n_low_card = sum(len(np.unique(Xc[:, j])) <= 5 for j in range(p))
    rows.append({
        "dataset": name,
        "n": n,
        "d": p,
        "n_anom": n_anom,
        "anom_pct": round(100.0 * ratio, 2),
        "unique_pct": round(100.0 * n_unique / n, 1),
        "low_card_d": n_low_card,
        "nan": n_nan,
    })

df = pd.DataFrame(rows)
df.to_csv("/home/antigravity/rank_slice_ad/results/dataset_summary.csv", index=False)
print(df.to_string(index=False))
print(f"\nTotal datasets: {len(df)}, total samples: {df['n'].sum()}, median n: {df['n'].median()}, median d: {df['d'].median()}")
