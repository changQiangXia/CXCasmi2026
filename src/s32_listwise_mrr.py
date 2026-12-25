"""S32 Core Module: `S32-L0-R2ONLY` — 10-Feature Nonnegative Calibrated Listwise MRR Residual Model (Codex Binding Spec).

Binding Contract (Sections B, C, D, E, I):
  1. Exact 10 features in fixed canonical order (`S32_R2ONLY_FEATS`):
       0: p4_mean_z       5: cons_4p_xp_min
       1: p4_min_z        6: mn_mod_w_z
       2: p4_agree_lead   7: mn_mod_max_z
       3: xp_raw_mean     8: mn_nl_w_z
       4: dd_mean_z       9: mn_bio_w_z
  2. Residual over verified GREEN `S31a`:
       B_i = 1.2 * (2.0 / (r_i + 1) - 0.5 * log(r_i + 1))
       s_i = B_i + alpha * (w^T x_tilde_i)
     - `base_scale = 1.2` FIXED (never fitted).
     - `w_j >= 0` strictly enforced via L-BFGS-B `bounds=[(0.0, None)] * 10`.
     - L2 penalty `lambda = 60.0`, `mrr_weight_power = 0.35`, `maxiter = 500`, reject non-converged fits!
  3. Zero missing-to-zero or median imputation:
     - XPhys requires ALL provided XPhys models finite on ALL candidates with nonzero dispersion.
     - D2/DNX (`dd_avail`) requires BOTH D2 and DNX finite on ALL candidates with nonzero dispersion.
     - Scaler `(mu, sd)` for `dd_mean_z` is fitted ONLY on `dd_avail=True` training lists, and masked
       to 0.0 when `dd_avail=False` during training (so `tof2k` zeros NEVER contaminate `dd_mean_z`!).
     - At production inference (`require_dd=True`), any list failing `4P`, `XPhys`, `D2/DNX`, or `BT4`
       completeness sets `alpha = 0.0` and preserves the exact `S31a` list untouched.
  4. Strict `L0-R2ONLY` ordering:
     - `new[0] == old[0]` ALWAYS (Rank-1 changes == 0 on 100% of molecules).
     - Stable-sorts only `1..K-1` descending by score, breaking ties by original `S31a` index.
     - `Counter(new) == Counter(old)` and `len(new) == len(old)` strictly asserted.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
from typing import Any

import numpy as np
from scipy.optimize import minimize

S32_R2ONLY_FEATS: tuple[str, ...] = (
    "p4_mean_z",
    "p4_min_z",
    "p4_agree_lead",
    "xp_raw_mean",
    "dd_mean_z",
    "cons_4p_xp_min",
    "mn_mod_w_z",
    "mn_mod_max_z",
    "mn_nl_w_z",
    "mn_bio_w_z",
)
DD_COL_IDX: int = S32_R2ONLY_FEATS.index("dd_mean_z")
BAD_SMILES_TOKENS = frozenset(("", "C", "CC", "CCC"))


def _strict_z(v: np.ndarray, clip: float = 4.0) -> tuple[np.ndarray, bool]:
    """Strict within-slate z-score: returns `(z, ok)` where `ok=True` iff ALL entries finite & std > 1e-9."""
    a = np.asarray(v, dtype=np.float64)
    if len(a) < 2 or not np.all(np.isfinite(a)):
        return np.zeros_like(a, dtype=np.float64), False
    sd = float(np.std(a))
    if sd <= 1e-9:
        return np.zeros_like(a, dtype=np.float64), False
    mu = float(np.mean(a))
    return np.clip((a - mu) / sd, -clip, clip), True


def _strict_vec(d: dict[str, float] | None, smis: list[str]) -> tuple[np.ndarray, bool]:
    """Extract candidate vector strictly; returns `(arr, all_finite)` with ZERO imputation."""
    if not d or not smis:
        return np.full(len(smis), np.nan, dtype=np.float64), False
    vals = []
    for s in smis:
        v = d.get(s)
        if v is None:
            return np.full(len(smis), np.nan, dtype=np.float64), False
        fv = float(v)
        if not math.isfinite(fv):
            return np.full(len(smis), np.nan, dtype=np.float64), False
        vals.append(fv)
    return np.asarray(vals, dtype=np.float64), True


def compute_s31a_base_anchor(K: int, base_scale: float = 1.2) -> np.ndarray:
    """Exact Section B monotonic S31a anchor: B_i = base_scale * (2/(r_i+1) - 0.5*log(r_i+1))."""
    r = np.arange(K, dtype=np.float64)
    return float(base_scale) * (2.0 / (r + 1.0) - 0.5 * np.log(r + 1.0))


def build_r2only_slate_features(
    smis: list[str],
    s31a_ord: list[int],
    n4_dicts: list[dict[str, float]],
    x_dicts: list[dict[str, float]],
    d2_dict: dict[str, float] | None = None,
    dnx_dict: dict[str, float] | None = None,
    mn_map: dict[str, np.ndarray] | None = None,
    require_all_4p: bool = False,
    require_all_xphys: bool = True,
    require_dd: bool = False,
    require_bt4: bool = False,
    base_scale: float = 1.2,
) -> dict[str, Any]:
    """Build exact 10-feature matrix + availability flags with ZERO median/zero imputation.

    Returns dict with:
      - `X`: `(K, 10)` float64 feature matrix (finite everywhere; masked by availability)
      - `B`: `(K,)` float64 base anchor (pre-scaled by `base_scale`)
      - `dd_avail`: bool (True iff BOTH D2 and DNX are finite on all K candidates & nonzero dispersion)
      - `p4_avail`: bool, `xp_avail`: bool, `bt4_avail`: bool
      - `eligible`: bool (True iff list satisfies all required completeness gates and K >= 2 & valid lead)
      - `skip_reason`: str ("" if eligible, else exact reason)
    """
    K = len(s31a_ord)
    ord_smis = [smis[i] for i in s31a_ord]
    B = compute_s31a_base_anchor(K, base_scale=base_scale)
    X = np.zeros((K, len(S32_R2ONLY_FEATS)), dtype=np.float64)

    if K < 2 or not ord_smis or ord_smis[0] in BAD_SMILES_TOKENS:
        return dict(
            X=X, B=B, dd_avail=False, p4_avail=False, xp_avail=False, bt4_avail=False,
            eligible=False, skip_reason="too_few_or_bad_lead",
        )

    # 1) 4P family (zero imputation: only use models complete & dispersed on all K candidates)
    p4_zs, p4_gt = [], []
    n_p4_complete = 0
    for d in n4_dicts:
        v, ok_v = _strict_vec(d, ord_smis)
        if not ok_v:
            continue
        zv, ok_z = _strict_z(v)
        if not ok_z:
            continue
        n_p4_complete += 1
        p4_zs.append(zv)
        p4_gt.append((v > v[0]).astype(np.float64))
    p4_avail = (n_p4_complete == len(n4_dicts)) if require_all_4p else (n_p4_complete >= 1)
    if p4_avail and p4_zs:
        p4_mat = np.stack(p4_zs, axis=0)
        p4_mean = p4_mat.mean(axis=0)
        p4_min = p4_mat.min(axis=0)
        p4_agr = np.mean(p4_gt, axis=0)
        X[:, 0] = p4_mean
        X[:, 1] = p4_min
        X[:, 2] = p4_agr
    else:
        p4_mean = np.zeros(K, dtype=np.float64)

    # 2) XPhys family (ZERO median imputation! All provided XPhys models must be complete & dispersed!)
    xp_zs, xp_raws = [], []
    n_xp_complete = 0
    for d in x_dicts:
        v, ok_v = _strict_vec(d, ord_smis)
        if not ok_v:
            continue
        zv, ok_z = _strict_z(v)
        if not ok_z:
            continue
        n_xp_complete += 1
        xp_zs.append(zv)
        xp_raws.append(v)
    xp_avail = (len(x_dicts) > 0 and n_xp_complete == len(x_dicts)) if require_all_xphys else (n_xp_complete >= 1)
    if xp_avail and xp_zs:
        xp_mean_z = np.mean(xp_zs, axis=0)
        xp_raw_mean = np.mean(xp_raws, axis=0)
        X[:, 3] = xp_raw_mean
    else:
        xp_mean_z = np.zeros(K, dtype=np.float64)

    # 3) D2 + DNX family (STRICT: BOTH D2 and DNX must be finite on ALL K cands & nonzero dispersion!)
    v_d2, ok_d2v = _strict_vec(d2_dict, ord_smis)
    v_dnx, ok_dnxv = _strict_vec(dnx_dict, ord_smis)
    z_d2, ok_d2z = _strict_z(v_d2) if ok_d2v else (np.zeros(K), False)
    z_dnx, ok_dnxz = _strict_z(v_dnx) if ok_dnxv else (np.zeros(K), False)
    dd_avail = bool(ok_d2v and ok_dnxv and ok_d2z and ok_dnxz)
    if dd_avail:
        X[:, 4] = 0.5 * (z_d2 + z_dnx)

    # 4) Cross-family consensus: min(p4_mean_z, xp_mean_z)
    if p4_avail and xp_avail:
        X[:, 5] = np.minimum(p4_mean, xp_mean_z)

    # 5) BT-4 Molecular Networking (ZERO fillna(0): all K candidates must exist & be finite in mn_map!)
    bt4_avail = False
    if mn_map:
        m_rows = []
        ok_mn = True
        for s in ord_smis:
            v = mn_map.get(s)
            if v is None or len(v) < 10:
                ok_mn = False
                break
            a = np.asarray(v[:10], dtype=np.float64)
            if not np.all(np.isfinite(a)):
                ok_mn = False
                break
            m_rows.append(a)
        if ok_mn and len(m_rows) == K:
            bt4_avail = True
            m_mat = np.stack(m_rows, axis=0)
            best_sim = float(np.max(m_mat[:, 8]))
            conf = float(np.clip((best_sim - 0.20) / 0.40, 0.0, 1.0))
            if conf > 1e-6:
                for out_col, mn_idx in ((6, 0), (7, 2), (8, 3), (9, 5)):
                    zm, ok_zm = _strict_z(m_mat[:, mn_idx])
                    if ok_zm:
                        X[:, out_col] = zm * conf

    # Completeness gate check
    skip_reason = ""
    if not p4_avail:
        skip_reason = "incomplete_p4"
    elif not xp_avail:
        skip_reason = "incomplete_xphys"
    elif require_dd and not dd_avail:
        skip_reason = "incomplete_d2dnx"
    elif require_bt4 and not bt4_avail:
        skip_reason = "incomplete_bt4"
    elif not np.all(np.isfinite(X)):
        skip_reason = "nonfinite_features"

    return dict(
        X=X,
        B=B,
        dd_avail=dd_avail,
        p4_avail=p4_avail,
        xp_avail=xp_avail,
        bt4_avail=bt4_avail,
        eligible=(skip_reason == ""),
        skip_reason=skip_reason,
    )


class NonnegListwiseR2Model:
    """Strictly Nonnegative L2-Regularized Calibrated Listwise Conditional Logit (`S32-L0-R2ONLY`).

    Enforces:
      - `bounds=[(0.0, None)] * D` (strictly nonnegative weights, zero sign-flipping possible!)
      - Fixed `base_scale = 1.2` (never fitted)
      - Masked `dd_mean_z` scaling: `mu[DD]` and `sd[DD]` computed ONLY over `dd_avail == True` rows,
        and `x_tilde[:, DD] = 0.0` whenever `dd_avail == False` (zero `tof2k` contamination!).
      - Rejects non-converged L-BFGS-B fits (`assert res.success`).
    """

    def __init__(
        self,
        feat_names: tuple[str, ...] = S32_R2ONLY_FEATS,
        lam: float = 60.0,
        base_scale: float = 1.2,
        mrr_weight_power: float = 0.35,
        maxiter: int = 500,
        seed: int = 42,
    ) -> None:
        self.feat_names = tuple(feat_names)
        self.lam = float(lam)
        self.base_scale = float(base_scale)
        self.mrr_weight_power = float(mrr_weight_power)
        self.maxiter = int(maxiter)
        self.seed = int(seed)
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.train_data_sha256_: str = ""
        self.fit_info_: dict[str, Any] = {}

    def _standardize(self, X: np.ndarray, dd_avail: bool) -> np.ndarray:
        assert self.mu_ is not None and self.sd_ is not None
        Xs = (X - self.mu_) / self.sd_
        if not dd_avail and "dd_mean_z" in self.feat_names:
            dd_i = self.feat_names.index("dd_mean_z")
            Xs = Xs.copy()
            Xs[:, dd_i] = 0.0
        return Xs

    def fit(
        self,
        X_list: list[np.ndarray],
        B_list: list[np.ndarray],
        t_list: list[int],
        dd_avail_list: list[bool],
        mol_weights: np.ndarray | None = None,
    ) -> "NonnegListwiseR2Model":
        valid = [i for i, t in enumerate(t_list) if 0 <= t < len(X_list[i]) and len(X_list[i]) >= 2]
        assert len(valid) >= 10, f"Too few valid training slates: {len(valid)}"

        D = X_list[valid[0]].shape[1]
        assert D == len(self.feat_names), f"Feature dim mismatch: {D} vs {len(self.feat_names)}"

        # Compute training data fingerprint for reproducibility receipt
        h_tr = hashlib.sha256()
        for i in valid:
            h_tr.update(np.ascontiguousarray(X_list[i], dtype=np.float64).tobytes())
            h_tr.update(int(t_list[i]).to_bytes(4, "little", signed=True))
            h_tr.update(b"\x01" if dd_avail_list[i] else b"\x00")
        self.train_data_sha256_ = h_tr.hexdigest()

        # Fit (mu, sd) strictly masking dd_mean_z to dd_avail == True rows ONLY!
        X_cat = np.concatenate([X_list[i] for i in valid], axis=0)
        dd_row_mask = np.concatenate([
            np.full(len(X_list[i]), bool(dd_avail_list[i]), dtype=bool) for i in valid
        ])
        mu = np.zeros(D, dtype=np.float64)
        sd = np.ones(D, dtype=np.float64)
        dd_i = self.feat_names.index("dd_mean_z") if "dd_mean_z" in self.feat_names else -1
        for j in range(D):
            col = X_cat[dd_row_mask, j] if (j == dd_i and np.any(dd_row_mask)) else X_cat[:, j]
            mu[j] = float(np.mean(col))
            s = float(np.std(col))
            sd[j] = s if s > 1e-6 else 1.0
        self.mu_ = mu
        self.sd_ = sd

        Xs = [self._standardize(X_list[i], bool(dd_avail_list[i])) for i in valid]
        Bs = [np.asarray(B_list[i], dtype=np.float64) for i in valid]
        Ts = [int(t_list[i]) for i in valid]

        mw = np.ones(len(valid), dtype=np.float64) if mol_weights is None else np.asarray([mol_weights[i] for i in valid], dtype=np.float64)
        if self.mrr_weight_power > 0.0:
            for k, t in enumerate(Ts):
                mw[k] *= (1.0 / (t + 1.0)) ** self.mrr_weight_power + 0.25
        mw = mw / max(float(mw.mean()), 1e-12)

        K_lens = [len(x) for x in Xs]
        X_all = np.concatenate(Xs, axis=0)
        B_all = np.concatenate(Bs, axis=0)
        n_slates = len(Xs)
        sl_starts = np.zeros(n_slates, dtype=np.int64)
        np.cumsum(K_lens[:-1], out=sl_starts[1:])
        t_global = sl_starts + np.asarray(Ts, dtype=np.int64)
        sl_id = np.repeat(np.arange(n_slates, dtype=np.int64), K_lens)
        mw_rep = np.repeat(mw, K_lens)

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            s = B_all + X_all @ w
            s_max_sl = np.maximum.reduceat(s, sl_starts)
            s_shift = s - s_max_sl[sl_id]
            ex = np.exp(s_shift)
            z_sl = np.add.reduceat(ex, sl_starts)
            p = ex / z_sl[sl_id]
            loss = 0.5 * self.lam * float(np.dot(w, w)) + float(np.dot(mw, -(s_shift[t_global]) + np.log(z_sl)))
            p_diff = p * mw_rep
            p_diff[t_global] -= mw
            g_w = self.lam * w + X_all.T @ p_diff
            return loss, g_w

        w0 = np.zeros(D, dtype=np.float64)
        bounds = [(0.0, None)] * D
        res = minimize(
            loss_and_grad,
            w0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": self.maxiter, "ftol": 1e-12, "gtol": 1e-8},
        )
        assert res.success, f"NonnegListwiseR2Model L-BFGS-B failed to converge: {res.message}"
        assert np.all(np.isfinite(res.x)) and np.all(res.x >= -1e-12), f"Invalid weights: {res.x}"
        self.w_ = np.maximum(res.x, 0.0).astype(np.float64)
        self.fit_info_ = dict(
            n_slates=n_slates,
            n_dd_avail_slates=int(sum(bool(dd_avail_list[i]) for i in valid)),
            nit=int(res.nit),
            fun=round(float(res.fun), 6),
            success=bool(res.success),
        )
        return self

    def predict_residual(self, X: np.ndarray, dd_avail: bool = True) -> np.ndarray:
        assert self.w_ is not None
        Xs = self._standardize(X, dd_avail=dd_avail)
        return Xs @ self.w_

    def score_slate(self, X: np.ndarray, B: np.ndarray, dd_avail: bool = True, alpha: float = 1.0) -> np.ndarray:
        if alpha == 0.0:
            return np.asarray(B, dtype=np.float64).copy()
        return np.asarray(B, dtype=np.float64) + float(alpha) * self.predict_residual(X, dd_avail=dd_avail)

    def to_dict(self) -> dict[str, Any]:
        assert self.w_ is not None and self.mu_ is not None and self.sd_ is not None
        payload = dict(
            model_type="NonnegListwiseR2Model_S32_L0_R2ONLY",
            feature_names=list(self.feat_names),
            base_scale=self.base_scale,
            lam=self.lam,
            mrr_weight_power=self.mrr_weight_power,
            seed=self.seed,
            mu=[float(x) for x in self.mu_],
            sd=[float(x) for x in self.sd_],
            w=[float(x) for x in self.w_],
            train_data_sha256=self.train_data_sha256_,
            fit_info=self.fit_info_,
        )
        canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        payload["model_sha256"] = hashlib.sha256(canon).hexdigest()
        return payload

    @classmethod
    def from_dict(cls, d: dict[str, Any], verify_sha: bool = True) -> "NonnegListwiseR2Model":
        if verify_sha and "model_sha256" in d:
            expected = str(d["model_sha256"])
            check_d = {k: v for k, v in d.items() if k != "model_sha256"}
            got = hashlib.sha256(json.dumps(check_d, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            assert got == expected, f"S32 model SHA mismatch: got {got}, expected {expected}"
        obj = cls(
            feat_names=tuple(d["feature_names"]),
            lam=float(d["lam"]),
            base_scale=float(d["base_scale"]),
            mrr_weight_power=float(d.get("mrr_weight_power", 0.35)),
            seed=int(d.get("seed", 42)),
        )
        obj.mu_ = np.asarray(d["mu"], dtype=np.float64)
        obj.sd_ = np.asarray(d["sd"], dtype=np.float64)
        obj.w_ = np.asarray(d["w"], dtype=np.float64)
        assert tuple(obj.feat_names) == S32_R2ONLY_FEATS, f"Unexpected feature order: {obj.feat_names}"
        assert len(obj.w_) == len(S32_R2ONLY_FEATS) and np.all(np.isfinite(obj.w_)) and np.all(obj.w_ >= 0.0)
        obj.train_data_sha256_ = str(d.get("train_data_sha256", ""))
        obj.fit_info_ = dict(d.get("fit_info", {}))
        return obj


def order_r2only(
    scores: np.ndarray,
    s31a_ord: list[int],
    alpha: float = 1.0,
    eligible: bool = True,
) -> list[int]:
    """Strict Section C `S32-L0-R2ONLY` ordering: Rank-1 NEVER changes; stable-sorts only ranks 2..K!"""
    K = len(s31a_ord)
    if alpha == 0.0 or (not eligible) or K <= 1:
        return list(s31a_ord)
    if len(scores) != K or not np.all(np.isfinite(scores)):
        return list(s31a_ord)
    tail_local = sorted(range(1, K), key=lambda i: (-float(scores[i]), i))
    new_ord = [s31a_ord[0]] + [s31a_ord[i] for i in tail_local]
    assert len(new_ord) == K and new_ord[0] == s31a_ord[0]
    assert collections.Counter(new_ord) == collections.Counter(s31a_ord)
    return new_ord
