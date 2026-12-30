"""
CRSOD: Conditional Rank-Slice Outlier Detection (Final Locked v2.0)
===================================================================
A hyperparameter-free, strictly monotone-transformation-invariant, intrinsically
explainable unsupervised tabular outlier detector based on Conditional Rank-Slice
Copula Surprise.

Mathematical Specification:
  1. Exact Inclusive Two-Sided Marginal Surprisal:
     For each feature j with reference sorted order statistics s_j and counts
     L_j(x) = |{i : x_{i,j} < x_j}|, R_j(x) = |{i : x_{i,j} <= x_j}|:
       F_{L,j}(x) = (R_j(x) + 0.5) / (n + 1),   F_{R,j}(x) = (n - L_j(x) + 0.5) / (n + 1)
       p_marg_j(x) = min(1, 2 * min(F_{L,j}(x), F_{R,j}(x)))
       s_marg_j(x) = -log(p_marg_j(x))  ~ Exp(1) exactly for continuous marginals,
       while preventing false penalties on discrete boundary atoms (e.g., zero-inflation).
     Mid-rank coordinate u_j(x) = (L_j(x) + R_j(x) + 1) / (2*(n + 1)) in (0, 1).

  2. Nonparametric Asymmetric Dependence Discovery (Bonferroni FWER-Gated):
     Zero-mean tie-adjusted m-neighbor Chatterjee rank correlation xi_{n,m}(j -> k),
     m = clip(floor(n^(1/3)), 1, 10), gated at family-wise error rate alpha = 0.05:
       tau_{n,d} = max(0.05, Phi^{-1}(1 - alpha / (d_cand*(d_cand - 1))) * sqrt(2 / (5*n))).
     Retains up to K = 5 strongest significant conditioning partners P(k) per target
     feature k with normalized weights w_{j->k} = xi_{n,m}(j->k) / sum_{j' in P(k)} xi_{n,m}(j'->k).

  3. Local Conditional Rank-Slice Density Ratio:
     Pre-sorted half-overlapping rank-slices of Stone-minimax size
     M = clip(floor(n^(2/3)), 16, 256), neighbor order r = clip(floor(sqrt(M)), 2, M//2),
     plus exact tie-block slices for discrete conditioning atoms.
     - Continuous targets: 1-D Dirichlet-regularized r-NN conditional copula density c_hat_{k|j}(x)
       calibrated against the slice's own leave-one-out median conditional density c_tilde_{k|j}(x_j):
         Delta_s_{k|j}(x) = max(0, log(c_tilde_{k|j}(x_j) / c_hat_{k|j}(x))) >= 0.
     - Discrete atom targets (atom mass p_k > max(0.02, 3/n)): exact Dirichlet-smoothed
       conditional-to-marginal log probability ratio max(0, -log(p_hat(x_k|S_j) / p_hat(x_k))).

  4. Analytical Null-Variance Equalized Additive Score (Zero Empirical Fusion Tuning):
     S_CRSOD(x) = sum_{k=1}^d s_marg_k(x)
                + sqrt(d_cand / |D|) * sum_{k in D} sum_{j in P(k)} w_{j->k} Delta_s_{k|j}(x),
     where D = {k : P(k) != empty}. Eliminates empirical MAD/IQR denominator blowup while
     preserving full SNR under high-dimensional irrelevant noise flooding and yielding exact
     additive per-feature and per-edge explainability in nats. Supports native test-time NaNs.
"""

import numpy as np
from numba import njit, prange
from scipy.stats import norm


@njit(cache=True)
def _compute_midranks_and_probs(col):
    n = col.shape[0]
    order = np.argsort(col)
    s = col[order]
    u = np.empty(n, dtype=np.float64)
    r_upper = np.empty(n, dtype=np.float64)
    atom_p = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and s[j] == s[i]:
            j += 1
        cnt = j - i
        mid = (i + j + 1.0) / (2.0 * (n + 1.0))
        prob = cnt / float(n)
        for t in range(i, j):
            idx = order[t]
            u[idx] = mid
            r_upper[idx] = float(j)
            atom_p[idx] = prob
        i = j
    return order, s, u, r_upper, atom_p


@njit(cache=True)
def _mean_abs_diff_sorted(vals_sorted):
    n = vals_sorted.shape[0]
    if n <= 1:
        return 0.0
    total = 0.0
    for i in range(n):
        total += (2.0 * i - (n - 1.0)) * vals_sorted[i]
    return (2.0 * total) / (n * (n - 1.0))


@njit(parallel=True, cache=True)
def _compute_xi_matrix(R_upper, orders, mu_r, m_lags):
    """Exact zero-mean, tie-adjusted m-neighbor Chatterjee xi(j -> k) matrix."""
    n, d = R_upper.shape
    xi = np.zeros((d, d), dtype=np.float64)
    for j in prange(d):
        ord_j = orders[j]
        for k in range(d):
            if j == k or mu_r[k] <= 1e-12:
                continue
            acc = 0.0
            for lag in range(1, m_lags + 1):
                diff_sum = 0.0
                cnt = n - lag
                for i in range(cnt):
                    a = R_upper[ord_j[i + lag], k]
                    b = R_upper[ord_j[i], k]
                    diff_sum += abs(a - b)
                acc += diff_sum / float(cnt)
            mean_diff = acc / float(m_lags)
            xi[j, k] = 1.0 - (mean_diff / mu_r[k])
    return xi


@njit(cache=True)
def _searchsorted_left(arr, val):
    lo = 0
    hi = arr.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _searchsorted_right(arr, val):
    lo = 0
    hi = arr.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] <= val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _rth_nn_1d_sorted(sorted_slice, q, r, exclude_self):
    M = sorted_slice.shape[0]
    left = _searchsorted_left(sorted_slice, q)
    right = _searchsorted_right(sorted_slice, q)
    n_ties = right - left
    if exclude_self and n_ties > 0:
        n_ties -= 1
    if n_ties >= r:
        return 0.0, n_ties

    found = n_ties
    li = left - 1
    ri = right
    dist = 0.0
    while found < r:
        if li >= 0 and ri < M:
            dl = q - sorted_slice[li]
            dr = sorted_slice[ri] - q
            if dl <= dr:
                dist = dl
                li -= 1
            else:
                dist = dr
                ri += 1
        elif li >= 0:
            dist = q - sorted_slice[li]
            li -= 1
        elif ri < M:
            dist = sorted_slice[ri] - q
            ri += 1
        else:
            break
        found += 1
    return dist, n_ties


@njit(cache=True)
def _point_cond_density(sl, uk, ap_k, eff_denom, r_eff, n_ref, alpha_prior, excl):
    if ap_k > max(0.02, 3.0 / n_ref):
        ll = _searchsorted_left(sl, uk)
        rr = _searchsorted_right(sl, uk)
        m_v = rr - ll
        if excl and m_v > 0:
            m_v -= 1
        p_cond = (m_v + alpha_prior * ap_k) / (eff_denom + alpha_prior)
        c_hat = p_cond / ap_k
    else:
        dist, _ = _rth_nn_1d_sorted(sl, uk, r_eff, excl)
        lo_b = uk - dist
        if lo_b < 0.0:
            lo_b = 0.0
        hi_b = uk + dist
        if hi_b > 1.0:
            hi_b = 1.0
        width = hi_b - lo_b
        min_width = float(r_eff) / float(n_ref)
        if width < min_width:
            width = min_width
        c_hat = (float(r_eff) + alpha_prior * width) / ((float(eff_denom) + alpha_prior) * width)
    if c_hat < 1e-9:
        c_hat = 1e-9
    return c_hat


@njit(cache=True)
def _slice_typical_log_density(sl, sl_ap, eff_M, r_eff, n_ref, alpha_prior):
    if eff_M <= 2:
        return 0.0
    eff_denom = eff_M - 1
    step = 1
    if eff_M > 64:
        step = eff_M // 64
    cnt = (eff_M + step - 1) // step
    vals = np.empty(cnt, dtype=np.float64)
    idx = 0
    for t in range(0, eff_M, step):
        c_t = _point_cond_density(sl, sl[t], sl_ap[t], eff_denom, r_eff, n_ref, alpha_prior, True)
        vals[idx] = np.log(c_t)
        idx += 1
    vals = vals[:idx]
    vals.sort()
    return vals[idx // 2]


@njit(cache=True)
def _edge_conditional_surprise(
    u_ref_k,
    atom_p_ref_k,
    x_ref_j_sorted,
    ord_j,
    x_query_j,
    u_query_k,
    atom_p_query_k,
    slice_M,
    r_nn,
    n_ref,
    is_training_query,
    mode_flag,
):
    """
    Compute conditional rank-slice surprise along directed edge (j -> k).
    mode_flag:
      0 = signed (-log c_hat)
      1 = clipped (max(0, -log c_hat))
      2 = tail (inclusive 2-sided conditional ECDF tail inside slice)
      3 = ratio (DEFAULT: max(0, log(c_tilde / c_hat)) for continuous; max(0, -log c_hat) for discrete atoms)
      4 = conformal (exact leave-one-out conformal level-set excess max(0, -log(2*p_cond)))
    Queries with NaN in x_query_j or u_query_k return NaN for clean native missingness masking.
    """
    n_q = x_query_j.shape[0]
    out = np.zeros(n_q, dtype=np.float64)

    M = min(slice_M, n_ref)
    if M < 4:
        return out
    step = max(1, M // 2)
    max_ns = max(1, (n_ref - M) // step + 2)
    starts = np.empty(max_ns, dtype=np.int64)
    idx_s = 0
    pos = 0
    while pos + M < n_ref:
        starts[idx_s] = pos
        idx_s += 1
        pos += step
    starts[idx_s] = max(0, n_ref - M)
    idx_s += 1
    n_slices = idx_s

    r_use = min(r_nn, max(1, M - 2))
    alpha_prior = 2.0
    atom_thr = max(0.02, 3.0 / n_ref)

    slices_u = np.empty((n_slices, M), dtype=np.float64)
    slices_typ = np.zeros(n_slices, dtype=np.float64)
    slices_lc = np.empty((n_slices, M if mode_flag == 4 else 1), dtype=np.float64)
    centers = np.empty(n_slices, dtype=np.float64)
    need_typ = (mode_flag == 3)
    need_lc = (mode_flag == 4)

    tmp_u = np.empty(M, dtype=np.float64)
    tmp_ap = np.empty(M, dtype=np.float64)
    for s_i in range(n_slices):
        st = starts[s_i]
        centers[s_i] = st + 0.5 * (M - 1)
        for t in range(M):
            rid = ord_j[st + t]
            tmp_u[t] = u_ref_k[rid]
            tmp_ap[t] = atom_p_ref_k[rid]
        sub_ord = np.argsort(tmp_u)
        for t in range(M):
            slices_u[s_i, t] = tmp_u[sub_ord[t]]
        if need_typ or need_lc:
            sorted_ap = np.empty(M, dtype=np.float64)
            for t in range(M):
                sorted_ap[t] = tmp_ap[sub_ord[t]]
            if need_typ:
                slices_typ[s_i] = _slice_typical_log_density(
                    slices_u[s_i], sorted_ap, M, r_use, n_ref, alpha_prior
                )
            if need_lc:
                lc_tmp = np.empty(M, dtype=np.float64)
                for t in range(M):
                    c_t = _point_cond_density(
                        slices_u[s_i], slices_u[s_i, t], sorted_ap[t], M - 1, r_use, n_ref, alpha_prior, True
                    )
                    lc_tmp[t] = np.log(c_t)
                lc_tmp.sort()
                for t in range(M):
                    slices_lc[s_i, t] = lc_tmp[t]

    # Exact tie blocks for discrete conditioning atoms
    max_blocks = max(1, n_ref // M + 1)
    blk_val = np.empty(max_blocks, dtype=np.float64)
    blk_start = np.empty(max_blocks, dtype=np.int64)
    blk_len = np.empty(max_blocks, dtype=np.int64)
    n_blks = 0
    i = 0
    while i < n_ref:
        end = i + 1
        while end < n_ref and x_ref_j_sorted[end] == x_ref_j_sorted[i]:
            end += 1
        if end - i >= M:
            blk_val[n_blks] = x_ref_j_sorted[i]
            blk_start[n_blks] = i
            blk_len[n_blks] = end - i
            n_blks += 1
        i = end

    blk_cap = min(512 if need_lc else 2048, n_ref)
    blk_u = np.empty((max(1, n_blks), blk_cap), dtype=np.float64)
    blk_eff_len = np.empty(max(1, n_blks), dtype=np.int64)
    blk_typ = np.zeros(max(1, n_blks), dtype=np.float64)
    blk_lc = np.empty((max(1, n_blks), blk_cap if need_lc else 1), dtype=np.float64)
    for b_i in range(n_blks):
        st = blk_start[b_i]
        bl = blk_len[b_i]
        eff_l = bl if bl <= blk_cap else blk_cap
        bu = np.empty(eff_l, dtype=np.float64)
        bap = np.empty(eff_l, dtype=np.float64)
        if bl <= blk_cap:
            for t in range(bl):
                rid = ord_j[st + t]
                bu[t] = u_ref_k[rid]
                bap[t] = atom_p_ref_k[rid]
        else:
            for t in range(blk_cap):
                rid = ord_j[st + (t * bl) // blk_cap]
                bu[t] = u_ref_k[rid]
                bap[t] = atom_p_ref_k[rid]
        bo = np.argsort(bu)
        for t in range(eff_l):
            blk_u[b_i, t] = bu[bo[t]]
        blk_eff_len[b_i] = eff_l
        if need_typ or need_lc:
            bap_s = np.empty(eff_l, dtype=np.float64)
            for t in range(eff_l):
                bap_s[t] = bap[bo[t]]
            r_b = max(2, min(r_use, eff_l // 4))
            if need_typ:
                blk_typ[b_i] = _slice_typical_log_density(
                    blk_u[b_i, :eff_l], bap_s, eff_l, r_b, n_ref, alpha_prior
                )
            if need_lc:
                blc_t = np.empty(eff_l, dtype=np.float64)
                for t in range(eff_l):
                    c_t = _point_cond_density(
                        blk_u[b_i, :eff_l], blk_u[b_i, t], bap_s[t], eff_l - 1, r_b, n_ref, alpha_prior, True
                    )
                    blc_t[t] = np.log(c_t)
                blc_t.sort()
                for t in range(eff_l):
                    blk_lc[b_i, t] = blc_t[t]

    for q_i in range(n_q):
        xj = x_query_j[q_i]
        uk = u_query_k[q_i]
        ap_k = atom_p_query_k[q_i]

        if np.isnan(xj) or np.isnan(uk):
            out[q_i] = np.nan
            continue

        matched_blk = -1
        for b_i in range(n_blks):
            if xj == blk_val[b_i]:
                matched_blk = b_i
                break

        if matched_blk >= 0:
            eff_M = blk_eff_len[matched_blk]
            sl = blk_u[matched_blk, :eff_M]
            excl = is_training_query and (blk_len[matched_blk] <= blk_cap)
            r_eff = max(2, min(r_use, eff_M // 4))
            eff_denom = eff_M - (1 if excl else 0)
            typ_log_c = blk_typ[matched_blk]
        else:
            lo = _searchsorted_left(x_ref_j_sorted, xj)
            hi = _searchsorted_right(x_ref_j_sorted, xj)
            pos_mid = 0.5 * (lo + hi)
            best_s = 0
            best_d = abs(pos_mid - centers[0])
            for s_i in range(1, n_slices):
                d_c = abs(pos_mid - centers[s_i])
                if d_c < best_d:
                    best_d = d_c
                    best_s = s_i
            sl = slices_u[best_s]
            eff_M = M
            excl = is_training_query and (lo >= starts[best_s] and lo < starts[best_s] + M)
            r_eff = r_use
            eff_denom = M - (1 if excl else 0)
            typ_log_c = slices_typ[best_s]

        if eff_denom <= 1:
            out[q_i] = 0.0
            continue

        if mode_flag == 2:
            ll = _searchsorted_left(sl, uk)
            rr = _searchsorted_right(sl, uk)
            if excl and rr > ll:
                rr -= 1
            fl = (rr + 0.5) / (eff_denom + 1.0)
            fr = (eff_denom - ll + 0.5) / (eff_denom + 1.0)
            tail = 2.0 * min(fl, fr)
            if tail > 1.0:
                tail = 1.0
            if tail < 1e-12:
                tail = 1e-12
            out[q_i] = -np.log(tail)
            continue

        c_hat = _point_cond_density(sl, uk, ap_k, eff_denom, r_eff, n_ref, alpha_prior, excl)
        log_c = np.log(c_hat)

        if mode_flag == 0:
            s_val = -log_c
        elif mode_flag == 1:
            s_val = -log_c if log_c < 0.0 else 0.0
        elif mode_flag == 3:
            if ap_k > atom_thr:
                s_val = -log_c if log_c < 0.0 else 0.0
            else:
                diff = typ_log_c - log_c
                s_val = diff if diff > 0.0 else 0.0
        else:
            if ap_k > atom_thr:
                s_val = -log_c if log_c < 0.0 else 0.0
            else:
                sl_lc = blk_lc[matched_blk, :eff_M] if matched_blk >= 0 else slices_lc[best_s]
                rr = _searchsorted_right(sl_lc, log_c)
                p_val = (rr + 0.5) / (eff_M + 1.0)
                if p_val > 1.0:
                    p_val = 1.0
                if p_val < 1e-12:
                    p_val = 1e-12
                s_val = -np.log(2.0 * p_val) if p_val < 0.5 else 0.0

        out[q_i] = s_val

    return out


def _robust_scale_safe(arr):
    """Zero-MAD-safe robust location and scale estimator (used only for softplus/zscore ablations)."""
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


def _right_tail_neglogp(scores_ref_sorted, scores_q):
    n = scores_ref_sorted.shape[0]
    lo = np.searchsorted(scores_ref_sorted, scores_q, side="left")
    hi = np.searchsorted(scores_ref_sorted, scores_q, side="right")
    f_hat = (lo + hi + 1.0) / (2.0 * (n + 1.0))
    p_tail = np.clip(1.0 - f_hat, 1.0 / (2.0 * (n + 1.0)), 1.0)
    return -np.log(p_tail)


class CRSOD:
    """
    Conditional Rank-Slice Outlier Detection (CRSOD).
    Zero hyperparameters by default; ablation options exposed cleanly.
    """

    def __init__(
        self,
        mode="ratio",             # "ratio" (default), "conformal", "signed", "clipped", "tail"
        fusion="snr_sum",         # "snr_sum" (default), "sum", "softplus", "fisher", "zscore", "marg_only", "cond_only"
        dep_metric="chatterjee",  # "chatterjee" (default), "spearman", "pearson", "all_ungated"
        aggregation="weighted",   # "weighted" (default), "top1", "chow_liu", "max_partner"
        inclusive_marg=True,      # True (default: exact inclusive tails), False (mid-rank ablation)
        fwer_alpha=0.05,          # Family-wise error rate for Bonferroni dependence gating
        max_partners=5,           # Cap top-K significant partners per target feature
        max_ref_samples=10000,    # Reference cap for O(n log n) scalability on huge n
        max_cand_features=200,    # Feature screening cap for ultra-high-d
        slice_M_mult=1.0,         # Multiplier on Stone minimax n^(2/3) (for sensitivity study)
        r_nn_mult=1.0,            # Multiplier on sqrt(M) (for sensitivity study)
        random_state=42,
    ):
        self.mode = mode
        self.fusion = fusion
        self.dep_metric = dep_metric
        self.aggregation = aggregation
        self.inclusive_marg = inclusive_marg
        self.fwer_alpha = fwer_alpha
        self.max_partners = max_partners
        self.max_ref_samples = max_ref_samples
        self.max_cand_features = max_cand_features
        self.slice_M_mult = slice_M_mult
        self.r_nn_mult = r_nn_mult
        self.random_state = random_state

    def _clean_ref(self, X):
        X = np.asarray(X, dtype=np.float64)
        if not np.all(np.isfinite(X)):
            X = X.copy()
            for j in range(X.shape[1]):
                bad = ~np.isfinite(X[:, j])
                if np.any(bad):
                    med = np.nanmedian(X[~bad, j]) if np.any(~bad) else 0.0
                    X[bad, j] = med
        return X

    def fit(self, X, y=None):
        X = self._clean_ref(X)
        n_orig, d_orig = X.shape
        self.d_orig_ = d_orig

        rng = np.random.RandomState(self.random_state)
        if n_orig > self.max_ref_samples:
            ref_idx = np.sort(rng.choice(n_orig, size=self.max_ref_samples, replace=False))
            X_ref = X[ref_idx]
        else:
            X_ref = X
        n_ref = X_ref.shape[0]
        self.n_ref_ = n_ref

        stds = np.std(X_ref, axis=0)
        self.active_cols_ = np.where(stds > 1e-12)[0]
        if len(self.active_cols_) == 0:
            self.active_cols_ = np.arange(d_orig)
        X_act = X_ref[:, self.active_cols_]
        d = X_act.shape[1]
        self.d_active_ = d

        self.sorted_cols_ = np.empty((d, n_ref), dtype=np.float64)
        self.orders_ = np.empty((d, n_ref), dtype=np.int64)
        self.U_ref_ = np.empty((n_ref, d), dtype=np.float64)
        self.R_upper_ = np.empty((n_ref, d), dtype=np.float64)
        self.atom_p_ref_ = np.empty((n_ref, d), dtype=np.float64)
        self.mu_r_ = np.empty(d, dtype=np.float64)

        tie_perm = rng.permutation(n_ref)
        for j in range(d):
            col = X_act[:, j]
            order = np.lexsort((tie_perm, col))
            self.orders_[j] = order
            self.sorted_cols_[j] = col[order]
            _, _, u_col, r_up, ap_col = _compute_midranks_and_probs(col)
            self.U_ref_[:, j] = u_col
            self.R_upper_[:, j] = r_up
            self.atom_p_ref_[:, j] = ap_col
            self.mu_r_[j] = _mean_abs_diff_sorted(np.sort(r_up))

        # Stone minimax 2-D slice and neighbor counts
        base_M = int(np.clip(np.floor(self.slice_M_mult * (n_ref ** (2.0 / 3.0))), 16, 256))
        self.M_ = min(base_M, max(8, n_ref // 2))
        self.r_ = int(np.clip(np.floor(self.r_nn_mult * np.sqrt(self.M_)), 2, max(2, self.M_ // 2)))

        m_lags = int(np.clip(np.floor(n_ref ** (1.0 / 3.0)), 1, 10))
        m_lags = min(m_lags, max(1, n_ref // 4))
        self.m_lags_ = m_lags

        # Dependence matrix computation
        if self.fusion == "marg_only" or d <= 1:
            self.xi_matrix_ = np.zeros((d, d), dtype=np.float64)
            self.xi_thresh_ = 1.0
            self.d_cand_ = d
        else:
            if d > self.max_cand_features:
                richness = self.mu_r_ / (n_ref / 3.0 + 1e-12)
                cand_idx = np.argsort(-richness)[: self.max_cand_features]
            else:
                cand_idx = np.arange(d)
            self.d_cand_ = len(cand_idx)

            if self.dep_metric in ("chatterjee", "all_ungated"):
                R_sub = np.ascontiguousarray(self.R_upper_[:, cand_idx])
                ord_sub = np.ascontiguousarray(self.orders_[cand_idx])
                mu_sub = np.ascontiguousarray(self.mu_r_[cand_idx])
                xi_sub = _compute_xi_matrix(R_sub, ord_sub, mu_sub, m_lags)
                self.xi_matrix_ = np.zeros((d, d), dtype=np.float64)
                for a_i, orig_a in enumerate(cand_idx):
                    for b_i, orig_b in enumerate(cand_idx):
                        self.xi_matrix_[orig_a, orig_b] = xi_sub[a_i, b_i]
            elif self.dep_metric == "spearman":
                self.xi_matrix_ = np.zeros((d, d), dtype=np.float64)
                corr = np.abs(np.corrcoef(self.U_ref_[:, cand_idx].T))
                corr = np.nan_to_num(corr, 0.0)
                for a_i, orig_a in enumerate(cand_idx):
                    for b_i, orig_b in enumerate(cand_idx):
                        if orig_a != orig_b:
                            self.xi_matrix_[orig_a, orig_b] = corr[a_i, b_i]
            elif self.dep_metric == "pearson":
                self.xi_matrix_ = np.zeros((d, d), dtype=np.float64)
                corr = np.abs(np.corrcoef(X_act[:, cand_idx].T))
                corr = np.nan_to_num(corr, 0.0)
                for a_i, orig_a in enumerate(cand_idx):
                    for b_i, orig_b in enumerate(cand_idx):
                        if orig_a != orig_b:
                            self.xi_matrix_[orig_a, orig_b] = corr[a_i, b_i]
            else:
                raise ValueError(f"Unknown dep_metric: {self.dep_metric}")

            # Exact Bonferroni FWER threshold under independence
            n_tests = max(1, len(cand_idx) * (len(cand_idx) - 1))
            if self.dep_metric == "all_ungated":
                self.xi_thresh_ = -1.0
            elif self.dep_metric in ("spearman", "pearson"):
                z_crit = norm.ppf(1.0 - self.fwer_alpha / (2.0 * n_tests))
                self.xi_thresh_ = max(0.05, z_crit / np.sqrt(max(n_ref - 1, 1)))
            else:
                z_crit = norm.ppf(1.0 - self.fwer_alpha / n_tests)
                self.xi_thresh_ = max(0.05, z_crit * np.sqrt(2.0 / (5.0 * max(n_ref, 10))))

        # Build directed dependency graph
        self.partners_ = []
        self.partner_map_ = {k: [] for k in range(d)}
        self.target_strength_ = np.zeros(d, dtype=np.float64)

        if self.fusion != "marg_only" and d > 1:
            if self.aggregation == "chow_liu":
                edges = []
                for j in range(d):
                    for k in range(j + 1, d):
                        w = max(self.xi_matrix_[j, k], self.xi_matrix_[k, j])
                        if w > self.xi_thresh_:
                            edges.append((w, j, k))
                edges.sort(reverse=True)
                parent = list(range(d))

                def find(a):
                    while parent[a] != a:
                        parent[a] = parent[parent[a]]
                        a = parent[a]
                    return a

                for w, j, k in edges:
                    ra, rb = find(j), find(k)
                    if ra != rb:
                        parent[ra] = rb
                        if self.xi_matrix_[j, k] >= self.xi_matrix_[k, j]:
                            self.partners_.append((j, k, 1.0))
                            self.partner_map_[k].append((j, 1.0))
                            self.target_strength_[k] = max(self.target_strength_[k], w)
                        else:
                            self.partners_.append((k, j, 1.0))
                            self.partner_map_[j].append((k, 1.0))
                            self.target_strength_[j] = max(self.target_strength_[j], w)
            else:
                K_cap = 1 if self.aggregation == "top1" else self.max_partners
                for k in range(d):
                    col_xi = self.xi_matrix_[:, k].copy()
                    col_xi[k] = -2.0
                    valid = np.where(col_xi > self.xi_thresh_)[0]
                    if len(valid) == 0:
                        continue
                    valid = valid[np.argsort(-col_xi[valid])[:K_cap]]
                    weights = np.maximum(col_xi[valid], 1e-6)
                    self.target_strength_[k] = float(np.max(weights))
                    w_norm = weights / np.sum(weights)
                    for j_idx, w_val in zip(valid, w_norm):
                        self.partners_.append((int(j_idx), k, float(w_val)))
                        self.partner_map_[k].append((int(j_idx), float(w_val)))

        self.has_cond_ = len(self.partners_) > 0
        self.n_dep_targets_ = int(np.sum(self.target_strength_ > 0))
        self.cond_weight_ = (
            float(np.sqrt(float(self.d_cand_) / float(self.n_dep_targets_)))
            if self.n_dep_targets_ > 0
            else 0.0
        )

        # Calibration pass ONLY needed if an ablation uses empirical fusion ("softplus", "zscore", "fisher")
        # For canonical closed-form "snr_sum" / "sum" / "marg_only" / "cond_only", no calibration pass is needed!
        need_cal = self.fusion in ("softplus", "zscore", "fisher")
        if need_cal:
            marg_ref, cond_ref, _, _, _ = self._compute_components(X_ref, _is_training=True)
            self.marg_med_, self.marg_scale_ = _robust_scale_safe(marg_ref)
            self.cond_med_, self.cond_scale_ = _robust_scale_safe(cond_ref)
            self.s_marg_ref_sorted_ = np.sort(marg_ref)
            self.s_cond_ref_sorted_ = np.sort(cond_ref)
            if n_orig <= self.max_ref_samples:
                self.decision_scores_ = self._fuse(marg_ref, cond_ref)
            else:
                self.decision_scores_ = self.decision_function(X, _is_training=False)
        else:
            self.marg_med_, self.marg_scale_ = 0.0, 1.0
            self.cond_med_, self.cond_scale_ = 0.0, 1.0
            self.s_marg_ref_sorted_ = None
            self.s_cond_ref_sorted_ = None
            self.decision_scores_ = self.decision_function(X, _is_training=(n_orig <= self.max_ref_samples))
        return self

    def _transform_query(self, X_act):
        n_q, d = X_act.shape
        n_ref = self.n_ref_
        U_q = np.empty((n_q, d), dtype=np.float64)
        atom_p_q = np.empty((n_q, d), dtype=np.float64)
        p_marg_q = np.empty((n_q, d), dtype=np.float64)
        for j in range(d):
            s = self.sorted_cols_[j]
            col = X_act[:, j]
            nan_mask = ~np.isfinite(col)
            if np.any(nan_mask):
                col_clean = np.where(nan_mask, s[n_ref // 2], col)
                lo = np.searchsorted(s, col_clean, side="left")
                hi = np.searchsorted(s, col_clean, side="right")
                u = (lo + hi + 1.0) / (2.0 * (n_ref + 1.0))
                ap = np.maximum(1, hi - lo) / float(n_ref)
                if self.inclusive_marg:
                    fl = (hi + 0.5) / (n_ref + 1.0)
                    fr = (n_ref - lo + 0.5) / (n_ref + 1.0)
                    pm = np.clip(2.0 * np.minimum(fl, fr), 1e-12, 1.0)
                else:
                    pm = np.clip(2.0 * np.minimum(u, 1.0 - u), 1e-12, 1.0)
                u[nan_mask] = np.nan
                ap[nan_mask] = np.nan
                pm[nan_mask] = np.nan
                U_q[:, j] = u
                atom_p_q[:, j] = ap
                p_marg_q[:, j] = pm
            else:
                lo = np.searchsorted(s, col, side="left")
                hi = np.searchsorted(s, col, side="right")
                u = (lo + hi + 1.0) / (2.0 * (n_ref + 1.0))
                U_q[:, j] = u
                atom_p_q[:, j] = np.maximum(1, hi - lo) / float(n_ref)
                if self.inclusive_marg:
                    fl = (hi + 0.5) / (n_ref + 1.0)
                    fr = (n_ref - lo + 0.5) / (n_ref + 1.0)
                    p_marg_q[:, j] = np.clip(2.0 * np.minimum(fl, fr), 1e-12, 1.0)
                else:
                    p_marg_q[:, j] = np.clip(2.0 * np.minimum(u, 1.0 - u), 1e-12, 1.0)
        return U_q, atom_p_q, p_marg_q

    def _compute_components(self, X, _is_training=False):
        X = np.asarray(X, dtype=np.float64)
        X_act = X[:, self.active_cols_]
        n_q, d = X_act.shape
        has_missing = not np.all(np.isfinite(X_act))

        U_q, atom_p_q, p_marg_q = self._transform_query(X_act)

        # 1. Exact Inclusive Two-Sided Marginal Surprisal (native NaN handling via observed-feature rescaling)
        if has_missing:
            obs_m = np.isfinite(p_marg_q)
            marg_mat = np.where(obs_m, -np.log(np.where(obs_m, p_marg_q, 1.0)), 0.0)
            obs_cnt = np.maximum(1, np.sum(obs_m, axis=1))
            s_marg = np.sum(marg_mat, axis=1) * (float(d) / obs_cnt)
        else:
            marg_mat = -np.log(p_marg_q)
            s_marg = np.sum(marg_mat, axis=1)

        # 2. Conditional Rank-Slice Surprise
        mode_map = {"signed": 0, "clipped": 1, "tail": 2, "ratio": 3, "conformal": 4}
        mode_flag = mode_map[self.mode]

        cond_mat = np.zeros((n_q, d), dtype=np.float64)
        cond_w_obs = np.zeros((n_q, d), dtype=np.float64)
        edge_scores = {}

        if self.aggregation == "max_partner":
            has_p = np.zeros((n_q, d), dtype=bool)
            for (j, k, w) in self.partners_:
                s_jk = _edge_conditional_surprise(
                    self.U_ref_[:, k],
                    self.atom_p_ref_[:, k],
                    self.sorted_cols_[j],
                    self.orders_[j],
                    X_act[:, j],
                    U_q[:, k],
                    atom_p_q[:, k],
                    self.M_,
                    self.r_,
                    self.n_ref_,
                    _is_training,
                    mode_flag,
                )
                edge_scores[(j, k)] = s_jk
                valid = np.isfinite(s_jk)
                upd_first = valid & (~has_p[:, k])
                upd_max = valid & has_p[:, k]
                cond_mat[upd_first, k] = s_jk[upd_first]
                cond_mat[upd_max, k] = np.maximum(cond_mat[upd_max, k], s_jk[upd_max])
                has_p[:, k] |= valid
                cond_w_obs[valid, k] = 1.0
        else:
            for (j, k, w) in self.partners_:
                s_jk = _edge_conditional_surprise(
                    self.U_ref_[:, k],
                    self.atom_p_ref_[:, k],
                    self.sorted_cols_[j],
                    self.orders_[j],
                    X_act[:, j],
                    U_q[:, k],
                    atom_p_q[:, k],
                    self.M_,
                    self.r_,
                    self.n_ref_,
                    _is_training,
                    mode_flag,
                )
                edge_scores[(j, k)] = s_jk
                if has_missing:
                    valid = np.isfinite(s_jk)
                    cond_mat[valid, k] += w * s_jk[valid]
                    cond_w_obs[valid, k] += w
                else:
                    cond_mat[:, k] += w * s_jk
                    cond_w_obs[:, k] += w

        if has_missing and self.has_cond_:
            nz = cond_w_obs > 0
            cond_mat = np.where(nz, cond_mat / np.where(nz, cond_w_obs, 1.0), 0.0)
            n_obs_t = np.sum(nz, axis=1)
            s_cond = np.where(
                n_obs_t > 0,
                np.sum(cond_mat, axis=1) * (float(self.n_dep_targets_) / np.maximum(1, n_obs_t)),
                0.0,
            )
        else:
            s_cond = np.sum(cond_mat, axis=1)

        return s_marg, s_cond, marg_mat, cond_mat, edge_scores

    def _fuse(self, s_marg, s_cond):
        if self.fusion == "marg_only" or not self.has_cond_:
            return s_marg
        if self.fusion == "cond_only":
            return s_cond
        if self.fusion == "snr_sum":
            return s_marg + self.cond_weight_ * s_cond
        if self.fusion == "sum":
            return s_marg + s_cond
        if self.fusion == "fisher":
            nm = _right_tail_neglogp(self.s_marg_ref_sorted_, s_marg)
            nc = _right_tail_neglogp(self.s_cond_ref_sorted_, s_cond)
            return nm + nc
        zm = (s_marg - self.marg_med_) / self.marg_scale_
        zc = (s_cond - self.cond_med_) / self.cond_scale_
        if self.fusion == "zscore":
            return zm + zc
        if self.fusion == "softplus":
            return np.logaddexp(0.0, zm) + np.logaddexp(0.0, zc)
        raise ValueError(f"Unknown fusion: {self.fusion}")

    def explain_scores(self, X, _is_training=False):
        s_marg, s_cond, marg_mat, cond_mat, edge_scores = self._compute_components(X, _is_training=_is_training)
        total = self._fuse(s_marg, s_cond)
        return total, s_marg, s_cond, marg_mat, cond_mat, edge_scores

    def decision_function(self, X, _is_training=False):
        total, _, _, _, _, _ = self.explain_scores(X, _is_training=_is_training)
        return total
