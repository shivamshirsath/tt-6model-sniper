"""
V23 Apex Selective-Sniper Super-Engine (347 Features | Market-Routed | GroupKFold Meta | Calibrated Trap Sniper).

Run from D:\tt_engine>:
    python train_v23_tt.py

Uses cached data/v23_2_bo5_cache.parquet (instant load).
Saves to:
    models/v23_tt_master.joblib
    models/v23_tt_report.json
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
import warnings
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer

from features_tt_v22 import SCORELINE_TO_IDX, TT_FEATURES_V22
from features_tt_v23 import TT_FEATURES_V23, mirror_features_v23
from verify_v23_v2 import CACHE_V23_2, V23_2_ADDON

warnings.filterwarnings("ignore")
os.makedirs("models", exist_ok=True)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

TT_FEATURES_V23_FULL = TT_FEATURES_V23 + V23_2_ADDON
assert len(TT_FEATURES_V23) == 329
assert len(TT_FEATURES_V23_FULL) == 347

# Proven 323-feature Pure-ML subset (drops set_vol / dead_rubber noise from ML & Markov)
V23_ML_CLEAN_ADDON = [
    "melo_abs_style_edge", "melo_abs_diff", "pod_co_cnt",
    "rating_prob_std", "rating_prob_rng", "max_step_up",
    "h_melo_r", "a_melo_r", "h_melo_norm", "a_melo_norm",
    "h_pod_co_ss", "a_pod_co_ss", "h_step_up", "a_step_up",
    "melo_r_diff", "melo_style_edge", "melo_total_logit",
    "pod_co_edge", "step_up_diff", "melo_vs_elo_gap",
    "melo_prob", "rating_prob_mean",
]
TT_FEATURES_V23_ML = TT_FEATURES_V22 + V23_ML_CLEAN_ADDON
ML_COL_IDX = np.array([TT_FEATURES_V23_FULL.index(c) for c in TT_FEATURES_V23_ML], dtype=np.int64)
assert len(ML_COL_IDX) == 323

CANONICAL_TARGETS = ["ML", "+1.5 Sets", "+2.5 Sets", "Over 3.5 Sets"]
SCORELINE_MAP = {
    "ML": [0, 1, 2],
    "+1.5 Sets": [0, 1, 2, 3],
    "+2.5 Sets": [0, 1, 2, 3, 4],
    "Over 3.5 Sets": [1, 2, 3, 4],
}

# Expanded Context + Trap features for GroupKFold Meta-Stacker & Calibrated Trap Detector
CTX_COLS = [
    "rd_sum", "abs_elo_slow_diff", "abs_set_elo_diff", "abs_bt_diff",
    "kalman_var_sum", "abs_kalman_diff", "max_collapse_risk",
    "max_clash_sweep_risk", "g2_vol_sum", "max_zero_set_r20",
    "max_ss_std10", "common_opp_cnt", "h2h_log_meetings",
    # V23 Disagreement & Trap Triggers
    "rating_prob_std", "rating_prob_rng", "melo_abs_style_edge",
    "pod_co_cnt", "is_rematch_today", "h_tilt", "a_tilt",
    "h_elo_form_div", "a_elo_form_div", "sum_dead_rubber", "set_vol_sum",
]
CTX_IDX = [TT_FEATURES_V23_FULL.index(c) for c in CTX_COLS]

# Exact mirror indices for the last 18 V23_2_ADDON features
_A2_PAIR_H = np.array([2, 5, 7, 9, 11, 13, 15], dtype=np.int64)
_A2_PAIR_A = np.array([3, 6, 8, 10, 12, 14, 16], dtype=np.int64)
_A2_NEG = np.array([4], dtype=np.int64)


def mirror_features_v23_full(X_num: np.ndarray) -> np.ndarray:
    """Exact O(N) Home <-> Away symmetry mirror for all 347 V23.2 features."""
    Xm = np.empty_like(X_num)
    Xm[:, :329] = mirror_features_v23(X_num[:, :329])
    a2 = X_num[:, 329:]
    a2m = a2.copy()
    a2m[:, _A2_PAIR_H] = a2[:, _A2_PAIR_A]
    a2m[:, _A2_PAIR_A] = a2[:, _A2_PAIR_H]
    a2m[:, _A2_NEG] = -a2[:, _A2_NEG]
    Xm[:, 329:] = a2m
    return Xm


def time_split_4way(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ts = np.sort(df["Timestamp"].unique())
    t1, t2, t3 = ts[int(len(ts) * 0.60)], ts[int(len(ts) * 0.70)], ts[int(len(ts) * 0.85)]
    masks = [
        df["Timestamp"] < t1,
        (df["Timestamp"] >= t1) & (df["Timestamp"] < t2),
        (df["Timestamp"] >= t2) & (df["Timestamp"] < t3),
        df["Timestamp"] >= t3,
    ]
    return {n: df.loc[m].copy().reset_index(drop=True) for n, m in zip(["fit", "es", "cal", "test"], masks)}


def bo5_markov_canonical(p_set: np.ndarray) -> dict[str, np.ndarray]:
    p = np.clip(p_set, 0.04, 0.96)
    q = 1.0 - p
    return {
        "ML": (p ** 3) * (1.0 + 3.0 * q + 6.0 * (q ** 2)),
        "+1.5 Sets": 1.0 - (q ** 3) * (1.0 + 3.0 * p),
        "+2.5 Sets": 1.0 - (q ** 3),
        "Over 3.5 Sets": 1.0 - (p ** 3) - (q ** 3),
    }


def _meta_features(prob_mat: np.ndarray, X_ctx: np.ndarray) -> np.ndarray:
    p = np.clip(prob_mat, 1e-4, 1.0 - 1e-4)
    logits = np.log(p / (1.0 - p))
    p_std = np.std(p, axis=1, keepdims=True)
    p_rng = np.max(p, axis=1, keepdims=True) - np.min(p, axis=1, keepdims=True)
    p_mean = np.mean(p, axis=1, keepdims=True)
    p_min = np.min(p, axis=1, keepdims=True)
    return np.hstack([np.log(p), -np.log(1.0 - p), logits, p_mean, p_min, p_std, p_rng, X_ctx])


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 12) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return ece


if HAS_TORCH:
    class _PeriodicEmbeddings(nn.Module):
        def __init__(self, n_num: int, n_freq: int = 4, out_dim: int = 256):
            super().__init__()
            self.freqs = nn.Parameter(torch.randn(n_num, n_freq) * 0.2)
            self.proj = nn.Linear(n_num * n_freq * 2, out_dim)
            self.norm = nn.LayerNorm(out_dim)

        def forward(self, x):
            v = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
            emb = torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(1)
            return self.norm(F.silu(self.proj(emb)))

    class _CrossLayerV2(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.linear = nn.Linear(dim, dim)
            self.norm = nn.LayerNorm(dim)

        def forward(self, x0, xl):
            return self.norm(x0 * self.linear(xl) + xl)

    class _GatedResBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.25):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc_val = nn.Linear(dim, dim)
            self.fc_gate = nn.Linear(dim, dim)
            self.drop = nn.Dropout(dropout)
            self.fc_out = nn.Linear(dim, dim)

        def forward(self, x):
            h = self.norm(x)
            h = self.fc_val(h) * F.silu(self.fc_gate(h))
            return x + self.drop(self.fc_out(self.drop(h)))

    class GatedPeriodicDCNNetV23(nn.Module):
        def __init__(self, n_num: int, n_lg: int, n_grp: int, hidden: int = 384):
            super().__init__()
            self.periodic = _PeriodicEmbeddings(n_num, n_freq=4, out_dim=256)
            self.lg_emb = nn.Embedding(n_lg, 16)
            self.grp_emb = nn.Embedding(n_grp, 8)
            in_dim = n_num + 256 + 24
            self.in_norm = nn.LayerNorm(in_dim)
            self.c1 = _CrossLayerV2(in_dim)
            self.c2 = _CrossLayerV2(in_dim)
            self.res_in = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.22)
            )
            self.r1 = _GatedResBlock(hidden, dropout=0.25)
            self.r2 = _GatedResBlock(hidden, dropout=0.25)
            self.r3 = _GatedResBlock(hidden, dropout=0.20)
            self.head = nn.Sequential(nn.LayerNorm(in_dim + hidden), nn.Linear(in_dim + hidden, 11))

        def forward(self, x_num, x_lg, x_grp):
            xp = self.periodic(x_num)
            x0 = self.in_norm(torch.cat([x_num, xp, self.lg_emb(x_lg), self.grp_emb(x_grp)], dim=1))
            xc = self.c2(x0, self.c1(x0, x0))
            xr = self.r3(self.r2(self.r1(self.res_in(x0))))
            return self.head(torch.cat([xc, xr], dim=1))


def _nn_predict(model, X_q: np.ndarray, lg: np.ndarray, grp: np.ndarray, device):
    dl = DataLoader(
        TensorDataset(
            torch.from_numpy(X_q.astype(np.float32)),
            torch.from_numpy(lg.astype(np.int64)),
            torch.from_numpy(grp.astype(np.int64)),
        ),
        batch_size=4096, shuffle=False,
    )
    bin_list, sc_list, sp_list = [], [], []
    model.eval()
    with torch.no_grad():
        for xb, lb, gb in dl:
            out = model(xb.to(device), lb.to(device), gb.to(device))
            bin_list.append(torch.sigmoid(out[:, :4]).cpu().numpy())
            sc_list.append(torch.softmax(out[:, 4:10], dim=1).cpu().numpy())
            sp_list.append(torch.sigmoid(out[:, 10]).cpu().numpy())
    return np.vstack(bin_list), np.vstack(sc_list), np.concatenate(sp_list)


def train_gated_nn_v23(
    X_fit_q, lg_fit, grp_fit, y_bin_fit, y_sc_fit, y_sp_fit, w_fit,
    X_es_q, lg_es, grp_es, y_bin_es, y_sc_es,
    n_lg: int, n_grp: int,
):
    if not HAS_TORCH:
        print("   PyTorch not installed; skipping GatedPeriodicDCNNetV23.")
        return None, None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   Training PyTorch Gated-Periodic-DCN V23 (Top-3 SWA) on [{device}]...")
    torch.manual_seed(2033)
    np.random.seed(2033)

    model = GatedPeriodicDCNNetV23(X_fit_q.shape[1], n_lg, n_grp, hidden=384).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=6e-4)
    epochs = 22
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    dl_fit = DataLoader(
        TensorDataset(
            torch.from_numpy(X_fit_q.astype(np.float32)),
            torch.from_numpy(lg_fit.astype(np.int64)),
            torch.from_numpy(grp_fit.astype(np.int64)),
            torch.from_numpy(y_bin_fit.astype(np.float32)),
            torch.from_numpy(y_sc_fit.astype(np.int64)),
            torch.from_numpy(y_sp_fit.astype(np.float32)),
            torch.from_numpy(w_fit.astype(np.float32)),
        ),
        batch_size=2048, shuffle=True,
    )
    dl_es = DataLoader(
        TensorDataset(
            torch.from_numpy(X_es_q.astype(np.float32)),
            torch.from_numpy(lg_es.astype(np.int64)),
            torch.from_numpy(grp_es.astype(np.int64)),
            torch.from_numpy(y_bin_es.astype(np.float32)),
            torch.from_numpy(y_sc_es.astype(np.int64)),
        ),
        batch_size=4096, shuffle=False,
    )

    top_states, best_loss, bad = [], float("inf"), 0
    for ep in range(1, epochs + 1):
        model.train()
        for xb, lb, gb, yb, ysc, ysp, wb in dl_fit:
            xb, lb, gb = xb.to(device), lb.to(device), gb.to(device)
            yb, ysc, ysp, wb = yb.to(device), ysc.to(device), ysp.to(device), wb.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(xb, lb, gb)
            l_bin = F.binary_cross_entropy_with_logits(out[:, :4], yb, reduction="none").mean(dim=1)
            l_sc = F.cross_entropy(out[:, 4:10], ysc, reduction="none", label_smoothing=0.01)
            l_sp = F.binary_cross_entropy_with_logits(out[:, 10], ysp, reduction="none")
            loss = ((l_bin + 0.35 * l_sc + 1.25 * l_sp) * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        es_losses = []
        with torch.no_grad():
            for xb, lb, gb, yb, ysc in dl_es:
                out = model(xb.to(device), lb.to(device), gb.to(device))
                es_losses.append(F.binary_cross_entropy_with_logits(out[:, :4], yb.to(device)).item())
        vl = float(np.mean(es_losses))
        st_cpu = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        top_states.append((vl, st_cpu))
        top_states.sort(key=lambda x: x[0])
        top_states = top_states[:3]

        if vl < best_loss - 1e-5:
            best_loss = vl
            bad = 0
        else:
            bad += 1
            if bad >= 4:
                print(f"      Early stopped at epoch {ep} | Best ES Binary Loss: {best_loss:.5f}")
                break

    k_avg = len(top_states)
    avg_state = {k: sum(top_states[i][1][k] for i in range(k_avg)) / float(k_avg) for k in top_states[0][1]}
    model.load_state_dict({k: v.to(device) for k, v in avg_state.items()})
    nn_art = {"state_dict": avg_state, "n_num": X_fit_q.shape[1], "n_lg": n_lg, "n_grp": n_grp}
    return model, nn_art


def _build_tree_frames(X_num: np.ndarray, lg: np.ndarray, grp: np.ndarray, n_lg: int, n_grp: int, cols: list[str]):
    X_tree = pd.DataFrame(X_num, columns=cols)
    X_tree["league_id"] = lg.astype(np.int32)
    X_tree["group_id"] = grp.astype(np.int32)
    X_xgb = X_tree.copy()
    X_xgb["league_id"] = pd.Categorical(X_xgb["league_id"], categories=list(range(n_lg)))
    X_xgb["group_id"] = pd.Categorical(X_xgb["group_id"], categories=list(range(n_grp)))
    return X_tree, X_xgb


def _canonical_raw_preds_v23(art: dict, X_num: np.ndarray, lg: np.ndarray, grp: np.ndarray, nn_model=None, device=None):
    X_tree_347, X_xgb_347 = _build_tree_frames(X_num, lg, grp, art["n_lg"], art["n_grp"], TT_FEATURES_V23_FULL)
    X_tree_323, X_xgb_323 = _build_tree_frames(X_num[:, ML_COL_IDX], lg, grp, art["n_lg"], art["n_grp"], TT_FEATURES_V23_ML)

    X_q = art["qt"].transform(X_num).astype(np.float32)
    X_q_ml = X_q[:, ML_COL_IDX]
    X_ctx = X_q[:, CTX_IDX]

    if nn_model is not None:
        nn_bin, nn_sc, nn_sp = _nn_predict(nn_model, X_q, lg, grp, device)
    else:
        n = len(X_num)
        nn_bin = np.full((n, 4), 0.5, dtype=np.float32)
        nn_sc = np.full((n, 6), 1.0 / 6.0, dtype=np.float32)
        nn_sp = np.full(n, 0.5, dtype=np.float32)

    sc_lgb = art["sc_engine"]["lgb"].predict_proba(X_tree_347)
    sc_cat = art["sc_engine"]["cat"].predict_proba(X_tree_347)
    sc_xgb = art["sc_engine"]["xgb"].predict_proba(X_xgb_347)
    sc_avg_23 = (sc_lgb[:, 3] + sc_cat[:, 3] + sc_xgb[:, 3]) / 3.0  # P(exact 2-3)

    sp_eng = art["sp_engine"]
    sp_cols = [
        np.clip(sp_eng["lgb"].predict(X_tree_323), 0.04, 0.96),
        np.clip(sp_eng["cat"].predict(X_tree_323), 0.04, 0.96),
        np.clip(sp_eng["xgb"].predict(X_xgb_323), 0.04, 0.96),
    ]
    if nn_model is not None:
        sp_cols.append(np.clip(nn_sp, 0.04, 0.96))
    p_set = np.clip(sp_eng["blender"].predict(np.column_stack(sp_cols)), 0.04, 0.96)
    mk_map = bo5_markov_canonical(p_set)

    probs, stds, trap_risks = {}, {}, {}
    for idx, t_name in enumerate(CANONICAL_TARGETS):
        b = art["markets"][t_name]
        Xt = X_tree_323 if t_name == "ML" else X_tree_347
        Xx = X_xgb_323 if t_name == "ML" else X_xgb_347
        Xq = X_q_ml if t_name == "ML" else X_q

        p_lgb = b["lgb"].predict_proba(Xt)[:, 1]
        p_et = b["lgb_et"].predict_proba(Xt)[:, 1]
        p_cat = b["cat"].predict_proba(Xt)[:, 1]
        p_xgb = b["xgb"].predict_proba(Xx)[:, 1]
        p_lr = b["lr"].predict_proba(Xq)[:, 1]
        p_mk = mk_map[t_name]
        p_sc_lgb = sc_lgb[:, SCORELINE_MAP[t_name]].sum(axis=1)
        p_sc_cat = sc_cat[:, SCORELINE_MAP[t_name]].sum(axis=1)
        p_sc_xgb = sc_xgb[:, SCORELINE_MAP[t_name]].sum(axis=1)

        base_cols = [p_lgb, p_et, p_cat, p_xgb, p_sc_lgb, p_sc_cat, p_sc_xgb]
        if nn_model is not None:
            p_nn_b = nn_bin[:, idx]
            p_nn_s = nn_sc[:, SCORELINE_MAP[t_name]].sum(axis=1)
            stack_list = base_cols + [p_nn_b, p_nn_s, p_lr, p_mk]
            std_list = base_cols + [p_nn_b, p_mk]
        else:
            stack_list = base_cols + [p_lr, p_mk]
            std_list = base_cols + [p_mk]

        # Inject Decomposed +1.5 = ML_prob + P(exact 2-3)
        if t_name == "+1.5 Sets":
            p_decomp = np.clip(probs["ML"] + sc_avg_23, 1e-4, 1.0 - 1e-4)
            stack_list.append(p_decomp)

        stack = np.column_stack(stack_list)
        std_arr = np.std(np.column_stack(std_list), axis=1)

        mf = _meta_features(stack, X_ctx)
        w = b["meta_weights"]
        p_raw = (
            w[0] * b["meta_lr"].predict_proba(mf)[:, 1]
            + w[1] * b["meta_lgb"].predict_proba(mf)[:, 1]
            + w[2] * b["meta_cat"].predict_proba(mf)[:, 1]
        )
        iso_w = float(b.get("iso_weight", 0.0))
        if iso_w > 0.0 and b.get("iso_cal") is not None:
            p_iso = np.clip(b["iso_cal"].predict(p_raw), 1e-4, 1.0 - 1e-4)
            p_final = (1.0 - iso_w) * p_raw + iso_w * p_iso
        else:
            p_final = p_raw

        if b.get("trap_clf") is not None:
            trap_x = np.column_stack([p_final, std_arr, mf])
            t_risk = b["trap_clf"].predict_proba(trap_x)[:, 1]
        else:
            t_risk = 1.0 - p_final

        probs[t_name] = p_final
        stds[t_name] = std_arr
        trap_risks[t_name] = t_risk

    return probs, stds, trap_risks


def predict_v23_dataframe(art: dict, df: pd.DataFrame):
    """Returns (probs_out, stds_out, sniper_lcb_out) for all 10 Bo5 markets with exact TTA."""
    X_num = np.nan_to_num(df[TT_FEATURES_V23_FULL].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lg = df["League"].map(art["lg_vocab"]).fillna(0).astype(np.int64).values
    grp = df["LeagueGroup"].map(art["grp_vocab"]).fillna(0).astype(np.int64).values

    nn_model, device = None, None
    if HAS_TORCH and art.get("nn_art") is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        na = art["nn_art"]
        nn_model = GatedPeriodicDCNNetV23(na["n_num"], na["n_lg"], na["n_grp"], hidden=384).to(device)
        nn_model.load_state_dict({k: v.to(device) for k, v in na["state_dict"].items()})
        nn_model.eval()

    p_dir, s_dir, tr_dir = _canonical_raw_preds_v23(art, X_num, lg, grp, nn_model, device)
    p_swp, s_swp, tr_swp = _canonical_raw_preds_v23(art, mirror_features_v23_full(X_num), lg, grp, nn_model, device)

    h_ml = 0.5 * (p_dir["ML"] + (1.0 - p_swp["ML"]))
    a_ml = 1.0 - h_ml
    h_p15 = np.maximum(p_dir["+1.5 Sets"], h_ml)
    a_p15 = np.maximum(p_swp["+1.5 Sets"], a_ml)
    h_m15, a_m15 = 1.0 - a_p15, 1.0 - h_p15
    h_p25 = np.maximum(p_dir["+2.5 Sets"], h_p15)
    a_p25 = np.maximum(p_swp["+2.5 Sets"], a_p15)
    ov35 = 0.5 * (p_dir["Over 3.5 Sets"] + p_swp["Over 3.5 Sets"])
    un35 = 1.0 - ov35

    probs_out = {
        "Home ML": h_ml, "Away ML": a_ml,
        "Home -1.5 Sets": h_m15, "Away -1.5 Sets": a_m15,
        "Home +1.5 Sets": h_p15, "Away +1.5 Sets": a_p15,
        "Home +2.5 Sets": h_p25, "Away +2.5 Sets": a_p25,
        "Over 3.5 Sets": ov35, "Under 3.5 Sets": un35,
    }
    ml_std = 0.5 * (s_dir["ML"] + s_swp["ML"])
    ov_std = 0.5 * (s_dir["Over 3.5 Sets"] + s_swp["Over 3.5 Sets"])
    stds_out = {
        "Home ML": ml_std, "Away ML": ml_std,
        "Home -1.5 Sets": s_swp["+1.5 Sets"], "Away -1.5 Sets": s_dir["+1.5 Sets"],
        "Home +1.5 Sets": s_dir["+1.5 Sets"], "Away +1.5 Sets": s_swp["+1.5 Sets"],
        "Home +2.5 Sets": s_dir["+2.5 Sets"], "Away +2.5 Sets": s_swp["+2.5 Sets"],
        "Over 3.5 Sets": ov_std, "Under 3.5 Sets": ov_std,
    }

    # Calibrated Sniper LCB Score (true upset risk, no class_weight distortion)
    sniper_out = {
        "Home ML": h_ml - 1.25 * ml_std - 0.60 * tr_dir["ML"],
        "Away ML": a_ml - 1.25 * ml_std - 0.60 * tr_swp["ML"],
        "Home -1.5 Sets": h_m15 - 1.25 * s_swp["+1.5 Sets"],
        "Away -1.5 Sets": a_m15 - 1.25 * s_dir["+1.5 Sets"],
        "Home +1.5 Sets": h_p15 - 1.25 * s_dir["+1.5 Sets"] - 0.60 * tr_dir["+1.5 Sets"],
        "Away +1.5 Sets": a_p15 - 1.25 * s_swp["+1.5 Sets"] - 0.60 * tr_swp["+1.5 Sets"],
        "Home +2.5 Sets": h_p25 - 1.25 * s_dir["+2.5 Sets"] - 0.60 * tr_dir["+2.5 Sets"],
        "Away +2.5 Sets": a_p25 - 1.25 * s_swp["+2.5 Sets"] - 0.60 * tr_swp["+2.5 Sets"],
        "Over 3.5 Sets": ov35 - 1.25 * ov_std - 0.60 * (0.5 * (tr_dir["Over 3.5 Sets"] + tr_swp["Over 3.5 Sets"])),
        "Under 3.5 Sets": un35 - 1.25 * ov_std,
    }
    return probs_out, stds_out, sniper_out


def _extract_canonical_targets(df: pd.DataFrame):
    hs, as_ = df["HomeSets"].values.astype(int), df["AwaySets"].values.astype(int)
    y_bin = np.column_stack([
        (hs > as_).astype(np.float32),
        ((hs - as_) >= -1).astype(np.float32),
        ((hs - as_) >= -2).astype(np.float32),
        ((hs + as_) >= 4).astype(np.float32),
    ])
    y_sc = np.array([SCORELINE_TO_IDX[(int(h), int(a))] for h, a in zip(hs, as_)], dtype=np.int64)
    y_sp = (hs / np.maximum(hs + as_, 1)).astype(np.float32)
    return y_bin, y_sc, y_sp


def _mirror_targets(y_bin, y_sc, y_sp, df):
    hs, as_ = df["HomeSets"].values.astype(int), df["AwaySets"].values.astype(int)
    y_bin_m = np.column_stack([
        (as_ > hs).astype(np.float32),
        ((as_ - hs) >= -1).astype(np.float32),
        ((as_ - hs) >= -2).astype(np.float32),
        ((hs + as_) >= 4).astype(np.float32),
    ])
    return y_bin_m, 5 - y_sc, 1.0 - y_sp


def _fit_group_oof_meta_and_trap_v23(
    mf_cal: np.ndarray,
    std_cal: np.ndarray,
    y_c: np.ndarray,
    groups_cal: np.ndarray,
    seed: int,
):
    """
    Leak-Free 5-fold GroupKFold stacker (mirrored pairs stay in the same fold)
    + Isotonic tail guard + Calibrated Stage-2 Trap Detector (no class_weight distortion).
    """
    gkf = GroupKFold(n_splits=5)
    oof1 = np.zeros(len(y_c), dtype=np.float64)
    oof2 = np.zeros(len(y_c), dtype=np.float64)
    oof3 = np.zeros(len(y_c), dtype=np.float64)

    for tr_i, va_i in gkf.split(mf_cal, y_c, groups=groups_cal):
        m1 = LogisticRegression(C=0.15, max_iter=400).fit(mf_cal[tr_i], y_c[tr_i])
        m2 = lgb.LGBMClassifier(
            n_estimators=160, learning_rate=0.025, num_leaves=7, max_depth=3,
            min_child_samples=350, subsample=0.8, colsample_bytree=0.75,
            reg_lambda=60.0, random_state=seed, verbose=-1, n_jobs=-1
        ).fit(mf_cal[tr_i], y_c[tr_i])
        m3 = CatBoostClassifier(
            iterations=240, learning_rate=0.025, depth=3, l2_leaf_reg=45.0,
            random_seed=seed, verbose=0, thread_count=-1
        ).fit(mf_cal[tr_i], y_c[tr_i])
        oof1[va_i] = m1.predict_proba(mf_cal[va_i])[:, 1]
        oof2[va_i] = m2.predict_proba(mf_cal[va_i])[:, 1]
        oof3[va_i] = m3.predict_proba(mf_cal[va_i])[:, 1]

    best_w, best_ll = (0.5, 0.25, 0.25), 1e9
    for w1 in np.linspace(0.1, 0.85, 16):
        for w2 in np.linspace(0.0, 0.9 - w1, 16):
            w3 = max(0.0, 1.0 - w1 - w2)
            p_b = np.clip(w1 * oof1 + w2 * oof2 + w3 * oof3, 1e-6, 1.0 - 1e-6)
            ll = float(log_loss(y_c, p_b))
            if ll < best_ll:
                best_ll, best_w = ll, (round(float(w1), 3), round(float(w2), 3), round(float(w3), 3))

    oof_blend = np.clip(best_w[0] * oof1 + best_w[1] * oof2 + best_w[2] * oof3, 1e-5, 1.0 - 1e-5)

    oof_iso = np.zeros(len(y_c), dtype=np.float64)
    for tr_i, va_i in gkf.split(mf_cal, y_c, groups=groups_cal):
        iso = IsotonicRegression(y_min=0.005, y_max=0.995, out_of_bounds="clip")
        iso.fit(oof_blend[tr_i], y_c[tr_i])
        oof_iso[va_i] = iso.predict(oof_blend[va_i])

    best_iso_w, best_iso_ll = 0.0, best_ll
    for iw in (0.0, 0.05, 0.10, 0.15, 0.20):
        p_try = np.clip((1.0 - iw) * oof_blend + iw * oof_iso, 1e-6, 1.0 - 1e-6)
        ll = float(log_loss(y_c, p_try))
        if ll < best_iso_ll:
            best_iso_ll, best_iso_w = ll, iw

    oof_final = (1.0 - best_iso_w) * oof_blend + best_iso_w * oof_iso

    # Calibrated Stage-2 Trap Detector (true upset probability on p >= 0.78 picks)
    conf_mask = oof_final >= 0.78
    trap_clf = None
    if int(conf_mask.sum()) >= 500 and int((y_c[conf_mask] == 0).sum()) >= 30:
        trap_x = np.column_stack([oof_final[conf_mask], std_cal[conf_mask], mf_cal[conf_mask]])
        trap_y = (y_c[conf_mask] == 0).astype(int)
        trap_clf = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.025, num_leaves=7, max_depth=3,
            min_child_samples=150, subsample=0.8, colsample_bytree=0.70,
            reg_lambda=65.0, random_state=seed + 77, verbose=-1, n_jobs=-1
        ).fit(trap_x, trap_y)

    meta_lr = LogisticRegression(C=0.15, max_iter=400).fit(mf_cal, y_c)
    meta_lgb = lgb.LGBMClassifier(
        n_estimators=160, learning_rate=0.025, num_leaves=7, max_depth=3,
        min_child_samples=350, subsample=0.8, colsample_bytree=0.75,
        reg_lambda=60.0, random_state=seed, verbose=-1, n_jobs=-1
    ).fit(mf_cal, y_c)
    meta_cat = CatBoostClassifier(
        iterations=240, learning_rate=0.025, depth=3, l2_leaf_reg=45.0,
        random_seed=seed, verbose=0, thread_count=-1
    ).fit(mf_cal, y_c)
    iso_cal = IsotonicRegression(y_min=0.005, y_max=0.995, out_of_bounds="clip").fit(oof_blend, y_c)
    return meta_lr, meta_lgb, meta_cat, best_w, iso_cal, best_iso_w, trap_clf, oof_final


def main():
    t0 = time.time()
    print("=" * 118)
    print("V23 APEX SELECTIVE-SNIPER SUPER-ENGINE | 347 Features | Market-Routed | GroupKFold Meta | Calibrated Trap Sniper")
    print("=" * 118)

    if not os.path.exists(CACHE_V23_2):
        raise FileNotFoundError(f"Missing {CACHE_V23_2}. Run verify_v23_v2.py first to build the cache.")

    df = pd.read_parquet(CACHE_V23_2)
    parts = time_split_4way(df)
    fit_df, es_df, cal_df, te_df = parts["fit"], parts["es"], parts["cal"], parts["test"]
    print(f"1. Loaded {len(df):,} cached Bo5 rows | Fit: {len(fit_df):,} (x2={len(fit_df)*2:,}) | ES: {len(es_df):,} | Cal: {len(cal_df):,} | TEST: {len(te_df):,}")

    lg_counts = fit_df["League"].value_counts()
    lg_vocab = {lg: idx + 1 for idx, lg in enumerate(lg_counts[lg_counts >= 100].index)}
    grp_counts = fit_df["LeagueGroup"].value_counts()
    grp_vocab = {g: idx + 1 for idx, g in enumerate(grp_counts[grp_counts >= 100].index)}
    n_lg, n_grp = len(lg_vocab) + 1, len(grp_vocab) + 1

    def _split_arrays(d):
        X = np.nan_to_num(d[TT_FEATURES_V23_FULL].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        lg = d["League"].map(lg_vocab).fillna(0).astype(np.int64).values
        grp = d["LeagueGroup"].map(grp_vocab).fillna(0).astype(np.int64).values
        yb, ysc, ysp = _extract_canonical_targets(d)
        return X, lg, grp, yb, ysc, ysp

    X_fit0, lg_fit0, grp_fit0, yb_fit0, ysc_fit0, ysp_fit0 = _split_arrays(fit_df)
    X_es0, lg_es0, grp_es0, yb_es0, ysc_es0, ysp_es0 = _split_arrays(es_df)
    X_cal0, lg_cal0, grp_cal0, yb_cal0, ysc_cal0, ysp_cal0 = _split_arrays(cal_df)

    yb_fit_m, ysc_fit_m, ysp_fit_m = _mirror_targets(yb_fit0, ysc_fit0, ysp_fit0, fit_df)
    X_fit = np.vstack([X_fit0, mirror_features_v23_full(X_fit0)])
    lg_fit, grp_fit = np.concatenate([lg_fit0, lg_fit0]), np.concatenate([grp_fit0, grp_fit0])
    yb_fit = np.vstack([yb_fit0, yb_fit_m])
    ysc_fit, ysp_fit = np.concatenate([ysc_fit0, ysc_fit_m]), np.concatenate([ysp_fit0, ysp_fit_m])

    w_base = np.exp(np.linspace(-0.85, 0.0, len(fit_df))).astype(np.float32)
    w_fit = np.concatenate([w_base, w_base])
    sets_base = (fit_df["HomeSets"].values + fit_df["AwaySets"].values).astype(np.float32)
    w_fit_sets = w_fit * np.concatenate([sets_base, sets_base])

    yb_cal_m, _, ysp_cal_m = _mirror_targets(yb_cal0, ysc_cal0, ysp_cal0, cal_df)
    X_cal = np.vstack([X_cal0, mirror_features_v23_full(X_cal0)])
    lg_cal, grp_cal = np.concatenate([lg_cal0, lg_cal0]), np.concatenate([grp_cal0, grp_cal0])
    yb_cal, ysp_cal = np.vstack([yb_cal0, yb_cal_m]), np.concatenate([ysp_cal0, ysp_cal_m])
    groups_cal = np.concatenate([np.arange(len(cal_df)), np.arange(len(cal_df))])

    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=2033)
    X_fit_q = qt.fit_transform(X_fit).astype(np.float32)
    X_es_q = qt.transform(X_es0).astype(np.float32)
    X_cal_q = qt.transform(X_cal).astype(np.float32)
    X_cal_ctx = X_cal_q[:, CTX_IDX]

    X_fit_347, X_fit_xgb_347 = _build_tree_frames(X_fit, lg_fit, grp_fit, n_lg, n_grp, TT_FEATURES_V23_FULL)
    X_es_347, X_es_xgb_347 = _build_tree_frames(X_es0, lg_es0, grp_es0, n_lg, n_grp, TT_FEATURES_V23_FULL)
    X_cal_347, X_cal_xgb_347 = _build_tree_frames(X_cal, lg_cal, grp_cal, n_lg, n_grp, TT_FEATURES_V23_FULL)

    X_fit_323, X_fit_xgb_323 = _build_tree_frames(X_fit[:, ML_COL_IDX], lg_fit, grp_fit, n_lg, n_grp, TT_FEATURES_V23_ML)
    X_es_323, X_es_xgb_323 = _build_tree_frames(X_es0[:, ML_COL_IDX], lg_es0, grp_es0, n_lg, n_grp, TT_FEATURES_V23_ML)
    X_cal_323, X_cal_xgb_323 = _build_tree_frames(X_cal[:, ML_COL_IDX], lg_cal, grp_cal, n_lg, n_grp, TT_FEATURES_V23_ML)

    print("2. Training Gated-Periodic-DCN V23 Multi-Task Network (347 features)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if HAS_TORCH else None
    nn_model, nn_art = train_gated_nn_v23(
        X_fit_q, lg_fit, grp_fit, yb_fit, ysc_fit, ysp_fit, w_fit,
        X_es_q, lg_es0, grp_es0, yb_es0, ysc_es0, n_lg, n_grp,
    )
    nn_bin_cal, nn_sc_cal, nn_sp_cal = _nn_predict(nn_model, X_cal_q, lg_cal, grp_cal, device) if nn_model is not None else (None, None, None)

    print("3. Training 6-Class Exact Bo5 Scoreline Ensembles (347 features: LGB + CatBoost + XGBoost)...")
    sc_lgb = lgb.LGBMClassifier(
        objective="multiclass", num_class=6, n_estimators=1600, learning_rate=0.02,
        num_leaves=63, subsample=0.8, colsample_bytree=0.45, min_child_samples=150,
        reg_lambda=35.0, random_state=2033, verbose=-1, n_jobs=-1
    ).fit(
        X_fit_347, ysc_fit, sample_weight=w_fit,
        eval_set=[(X_es_347, ysc_es0)], categorical_feature=["league_id", "group_id"],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    sc_cat = CatBoostClassifier(
        loss_function="MultiClass", iterations=1600, learning_rate=0.035, depth=6,
        l2_leaf_reg=25.0, random_seed=2033, verbose=0, thread_count=-1
    ).fit(
        X_fit_347, ysc_fit, sample_weight=w_fit,
        cat_features=["league_id", "group_id"],
        eval_set=(X_es_347, ysc_es0), early_stopping_rounds=60,
    )
    sc_xgb = xgb.XGBClassifier(
        objective="multi:softprob", num_class=6, n_estimators=1400, learning_rate=0.025,
        max_depth=6, subsample=0.8, colsample_bytree=0.45, min_child_weight=80,
        reg_lambda=35.0, tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        eval_metric="mlogloss", early_stopping_rounds=50, random_state=2033, n_jobs=-1
    ).fit(
        X_fit_xgb_347, ysc_fit, sample_weight=w_fit,
        eval_set=[(X_es_xgb_347, ysc_es0)], verbose=False,
    )
    cal_sc_lgb = sc_lgb.predict_proba(X_cal_347)
    cal_sc_cat = sc_cat.predict_proba(X_cal_347)
    cal_sc_xgb = sc_xgb.predict_proba(X_cal_xgb_347)
    cal_sc_avg_23 = (cal_sc_lgb[:, 3] + cal_sc_cat[:, 3] + cal_sc_xgb[:, 3]) / 3.0

    print("4. Training Bo5 Set-Share Markov Engine (323 Pure-ML features: LGB + CatBoost + XGBoost)...")
    sp_lgb = lgb.LGBMRegressor(
        n_estimators=1600, learning_rate=0.02, num_leaves=63, subsample=0.8,
        colsample_bytree=0.48, min_child_samples=120, reg_lambda=25.0,
        random_state=2033, verbose=-1, n_jobs=-1
    ).fit(
        X_fit_323, ysp_fit, sample_weight=w_fit_sets,
        eval_set=[(X_es_323, ysp_es0)], categorical_feature=["league_id", "group_id"],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    sp_cat = CatBoostRegressor(
        iterations=1800, learning_rate=0.03, depth=6, l2_leaf_reg=20.0,
        random_seed=2033, verbose=0, thread_count=-1
    ).fit(
        X_fit_323, ysp_fit, sample_weight=w_fit_sets,
        cat_features=["league_id", "group_id"],
        eval_set=(X_es_323, ysp_es0), early_stopping_rounds=60,
    )
    sp_xgb = xgb.XGBRegressor(
        n_estimators=1600, learning_rate=0.02, max_depth=6, subsample=0.8,
        colsample_bytree=0.48, min_child_weight=60, reg_lambda=25.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        early_stopping_rounds=50, random_state=2033, n_jobs=-1
    ).fit(
        X_fit_xgb_323, ysp_fit, sample_weight=w_fit_sets,
        eval_set=[(X_es_xgb_323, ysp_es0)], verbose=False,
    )
    sp_cal_cols = [
        np.clip(sp_lgb.predict(X_cal_323), 0.04, 0.96),
        np.clip(sp_cat.predict(X_cal_323), 0.04, 0.96),
        np.clip(sp_xgb.predict(X_cal_xgb_323), 0.04, 0.96),
    ]
    if nn_sp_cal is not None:
        sp_cal_cols.append(np.clip(nn_sp_cal, 0.04, 0.96))
    sp_blender = Ridge(alpha=30.0, positive=True).fit(np.column_stack(sp_cal_cols), ysp_cal)
    mk_cal = bo5_markov_canonical(np.clip(sp_blender.predict(np.column_stack(sp_cal_cols)), 0.04, 0.96))

    print("5. Training 4 Market-Routed Ensembles + GroupKFold Stackers + Calibrated Trap Detectors...")
    markets = {}
    oof_ml_cal = None

    for idx, t_name in enumerate(CANONICAL_TARGETS):
        is_ml = (t_name == "ML")
        Xf, Xe, Xc = (X_fit_323, X_es_323, X_cal_323) if is_ml else (X_fit_347, X_es_347, X_cal_347)
        Xfx, Xex, Xcx = (X_fit_xgb_323, X_es_xgb_323, X_cal_xgb_323) if is_ml else (X_fit_xgb_347, X_es_xgb_347, X_cal_xgb_347)
        Xfq, Xcq = (X_fit_q[:, ML_COL_IDX], X_cal_q[:, ML_COL_IDX]) if is_ml else (X_fit_q, X_cal_q)

        print(f"   [{idx+1}/4] Training [{t_name}] ({'323 Pure-ML' if is_ml else '347 Full'} cols) on {len(X_fit):,} mirrored rows...")
        y_f, y_e, y_c = yb_fit[:, idx].astype(int), yb_es0[:, idx].astype(int), yb_cal[:, idx].astype(int)

        m_lgb = lgb.LGBMClassifier(
            n_estimators=1800, learning_rate=0.02, num_leaves=63, subsample=0.8,
            colsample_bytree=0.45, min_child_samples=120, reg_lambda=30.0,
            random_state=2033 + idx, verbose=-1, n_jobs=-1
        ).fit(
            Xf, y_f, sample_weight=w_fit,
            eval_set=[(Xe, y_e)], categorical_feature=["league_id", "group_id"],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        m_lgb_et = lgb.LGBMClassifier(
            extra_trees=True, n_estimators=2000, learning_rate=0.02, num_leaves=95,
            subsample=0.8, colsample_bytree=0.40, min_child_samples=150, reg_lambda=40.0,
            random_state=3033 + idx, verbose=-1, n_jobs=-1
        ).fit(
            Xf, y_f, sample_weight=w_fit,
            eval_set=[(Xe, y_e)], categorical_feature=["league_id", "group_id"],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        m_cat = CatBoostClassifier(
            iterations=1800, learning_rate=0.03, depth=6, l2_leaf_reg=25.0,
            random_seed=2033 + idx, verbose=0, thread_count=-1
        ).fit(
            Xf, y_f, sample_weight=w_fit,
            cat_features=["league_id", "group_id"],
            eval_set=(Xe, y_e), early_stopping_rounds=60,
        )
        m_xgb = xgb.XGBClassifier(
            n_estimators=1800, learning_rate=0.02, max_depth=6, subsample=0.8,
            colsample_bytree=0.45, min_child_weight=60, reg_lambda=30.0,
            tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
            eval_metric="logloss", early_stopping_rounds=50, random_state=2033 + idx, n_jobs=-1
        ).fit(
            Xfx, y_f, sample_weight=w_fit,
            eval_set=[(Xex, y_e)], verbose=False,
        )
        m_lr = LogisticRegression(C=0.10, max_iter=300).fit(Xfq, y_f, sample_weight=w_fit)

        c_lgb = m_lgb.predict_proba(Xc)[:, 1]
        c_et = m_lgb_et.predict_proba(Xc)[:, 1]
        c_cat = m_cat.predict_proba(Xc)[:, 1]
        c_xgb = m_xgb.predict_proba(Xcx)[:, 1]
        c_lr = m_lr.predict_proba(Xcq)[:, 1]
        c_mk = mk_cal[t_name]
        c_sc_lgb = cal_sc_lgb[:, SCORELINE_MAP[t_name]].sum(axis=1)
        c_sc_cat = cal_sc_cat[:, SCORELINE_MAP[t_name]].sum(axis=1)
        c_sc_xgb = cal_sc_xgb[:, SCORELINE_MAP[t_name]].sum(axis=1)

        base_cols = [c_lgb, c_et, c_cat, c_xgb, c_sc_lgb, c_sc_cat, c_sc_xgb]
        if nn_bin_cal is not None:
            c_nn_b = nn_bin_cal[:, idx]
            c_nn_s = nn_sc_cal[:, SCORELINE_MAP[t_name]].sum(axis=1)
            stack_list = base_cols + [c_nn_b, c_nn_s, c_lr, c_mk]
            std_list = base_cols + [c_nn_b, c_mk]
        else:
            stack_list = base_cols + [c_lr, c_mk]
            std_list = base_cols + [c_mk]

        # Decomposed +1.5 Sets = OOF ML + P(exact 2-3)
        if t_name == "+1.5 Sets":
            c_decomp = np.clip(oof_ml_cal + cal_sc_avg_23, 1e-4, 1.0 - 1e-4)
            stack_list.append(c_decomp)

        cal_stack = np.column_stack(stack_list)
        cal_std = np.std(np.column_stack(std_list), axis=1)
        mf_cal = _meta_features(cal_stack, X_cal_ctx)

        meta_lr, meta_lgb, meta_cat, meta_w, iso_cal, iso_w, trap_clf, oof_final = _fit_group_oof_meta_and_trap_v23(
            mf_cal, cal_std, y_c, groups_cal, seed=2033 + idx
        )
        if is_ml:
            oof_ml_cal = oof_final

        print(f"      GroupKFold Meta Weights: {meta_w} | Iso Guard: {iso_w:.2f} | Calibrated Trap: {'ACTIVE' if trap_clf else 'OFF'}")

        markets[t_name] = {
            "lgb": m_lgb, "lgb_et": m_lgb_et, "cat": m_cat, "xgb": m_xgb, "lr": m_lr,
            "meta_lr": meta_lr, "meta_lgb": meta_lgb, "meta_cat": meta_cat,
            "meta_weights": meta_w, "iso_cal": iso_cal, "iso_weight": iso_w, "trap_clf": trap_clf,
        }

    bundle = {
        "version": "V23_ApexSniper",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "features": TT_FEATURES_V23_FULL,
        "ml_features": TT_FEATURES_V23_ML,
        "lg_vocab": lg_vocab, "grp_vocab": grp_vocab, "n_lg": n_lg, "n_grp": n_grp,
        "qt": qt, "nn_art": nn_art,
        "sc_engine": {"lgb": sc_lgb, "cat": sc_cat, "xgb": sc_xgb},
        "sp_engine": {"lgb": sp_lgb, "cat": sp_cat, "xgb": sp_xgb, "blender": sp_blender},
        "markets": markets,
    }

    print("\n6. Running Full TTA + Calibrated Sniper Audit on Strictly Unseen Bo5 Test Set...")
    te_probs, te_stds, te_sniper = predict_v23_dataframe(bundle, te_df)
    hs_te, as_te = te_df["HomeSets"].values, te_df["AwaySets"].values
    te_truth = {
        "Home ML": (hs_te > as_te).astype(int),
        "Away ML": (as_te > hs_te).astype(int),
        "Home -1.5 Sets": ((hs_te - as_te) >= 2).astype(int),
        "Away -1.5 Sets": ((as_te - hs_te) >= 2).astype(int),
        "Home +1.5 Sets": ((hs_te - as_te) >= -1).astype(int),
        "Away +1.5 Sets": ((as_te - hs_te) >= -1).astype(int),
        "Home +2.5 Sets": ((hs_te - as_te) >= -2).astype(int),
        "Away +2.5 Sets": ((as_te - hs_te) >= -2).astype(int),
        "Over 3.5 Sets": ((hs_te + as_te) >= 4).astype(int),
        "Under 3.5 Sets": ((hs_te + as_te) <= 3).astype(int),
    }

    v21_rep = json.load(open("models/v21_tt_report.json")).get("markets", {}) if os.path.exists("models/v21_tt_report.json") else {}
    v22_rep = json.load(open("models/v22_tt_report.json")).get("markets", {}) if os.path.exists("models/v22_tt_report.json") else {}

    n_te = len(te_df)
    n_days = max(1, len(np.unique(te_df["Timestamp"].values // 86400)))
    print("\n" + "=" * 120)
    print(f"V23 APEX SNIPER AUDIT ON {n_te:,} STRICTLY UNSEEN Bo5 MATCHES ({n_days} days) — vs V21 & V22")
    print("=" * 120)
    print(f"{'Market':16s} | {'LogLoss':8s} | {'vs V21':9s} | {'vs V22':9s} | {'Brier':8s} | {'AUC':7s} | {'ECE':7s} | {'Acc50':6s}")
    print("-" * 120)

    report = {"version": "V23_ApexSniper", "unseen_matches": n_te, "unseen_days": n_days, "markets": {}}
    for m_name, y_m in te_truth.items():
        p_m = te_probs[m_name]
        ll = float(log_loss(y_m, np.clip(p_m, 1e-6, 1.0 - 1e-6)))
        bs = float(brier_score_loss(y_m, p_m))
        auc = float(roc_auc_score(y_m, p_m))
        ece = float(expected_calibration_error(y_m, p_m))
        acc = float(accuracy_score(y_m, p_m >= 0.5))
        report["markets"][m_name] = {"log_loss": round(ll, 5), "brier": round(bs, 5), "auc": round(auc, 5), "ece": round(ece, 5)}

        d21 = f"{ll - float(v21_rep[m_name]['log_loss']):+.5f}" if m_name in v21_rep else "—"
        d22 = f"{ll - float(v22_rep[m_name]['log_loss']):+.5f}" if m_name in v22_rep else "—"
        print(f"{m_name:16s} | {ll:8.5f} | {d21:9s} | {d22:9s} | {bs:8.5f} | {auc:7.4f} | {ece:7.4f} | {acc*100:5.1f}%")

    print("\n" + "=" * 106)
    print("V23 CALIBRATED SNIPER LCB BANDS (TRAP-FILTERED >95% SURE-BET ZONE — STRICTLY UNSEEN TEST)")
    print("=" * 106)
    print(f"{'Market':16s} | {'Top%':6s} | {'Picks':6s} | {'/Day':5s} | {'MinProb':7s} | {'TrueWR%':8s} | {'BreakevenOdds':13s}")
    print("-" * 106)
    for m_name in ["Home +2.5 Sets", "Away +2.5 Sets", "Home +1.5 Sets", "Away +1.5 Sets", "Home ML", "Away ML"]:
        y_m, p_m, sc_m = te_truth[m_name], te_probs[m_name], te_sniper[m_name]
        order = np.argsort(-sc_m)
        for frac in (0.01, 0.02, 0.05, 0.10):
            k_top = max(20, int(len(y_m) * frac))
            idx_top = order[:k_top]
            wr = float(y_m[idx_top].mean())
            if wr >= 0.90:
                min_p = float(p_m[idx_top].min())
                print(f"{m_name:16s} | {frac*100:5.1f}% | {k_top:6d} | {k_top/n_days:5.1f} | {min_p*100:6.2f}% | {wr*100:7.2f}% | {1.0/max(wr,1e-4):13.3f}")

    joblib.dump(bundle, "models/v23_tt_master.joblib", compress=3)
    with open("models/v23_tt_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved V23 Apex Super-Engine to models/v23_tt_master.joblib in {(time.time() - t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()