import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from features_tt import load_tt_dataset, build_tt_features, TT_FEATURES

warnings.filterwarnings("ignore")
os.makedirs("models", exist_ok=True)


def tt_markov_probs(p_set: np.ndarray, is_bo7: np.ndarray) -> dict:
    """Exact closed-form Markov probabilities for both Best-of-5 and Best-of-7 Table Tennis."""
    p = np.clip(p_set, 0.05, 0.95)
    q = 1.0 - p
    bo7 = (is_bo7 > 0.5)

    # Best-of-5 (first to 3)
    h_ml_5 = (p ** 3) * (1.0 + 3.0 * q + 6.0 * (q ** 2))
    a_ml_5 = 1.0 - h_ml_5
    h_p15_5 = h_ml_5 + 6.0 * (p ** 2) * (q ** 3)
    a_p15_5 = a_ml_5 + 6.0 * (q ** 2) * (p ** 3)
    h_p25_5 = 1.0 - (q ** 3)
    a_p25_5 = 1.0 - (p ** 3)

    # Best-of-7 (first to 4)
    h_ml_7 = (p ** 4) * (1.0 + 4.0 * q + 10.0 * (q ** 2) + 20.0 * (q ** 3))
    a_ml_7 = 1.0 - h_ml_7
    h_p15_7 = h_ml_7 + 20.0 * (p ** 3) * (q ** 4)
    a_p15_7 = a_ml_7 + 20.0 * (q ** 3) * (p ** 4)
    h_p25_7 = h_p15_7 + 10.0 * (p ** 2) * (q ** 4)
    a_p25_7 = a_p15_7 + 10.0 * (q ** 2) * (p ** 4)

    return {
        "Home ML": np.where(bo7, h_ml_7, h_ml_5),
        "Away ML": np.where(bo7, a_ml_7, a_ml_5),
        "Home +1.5 Sets": np.where(bo7, h_p15_7, h_p15_5),
        "Away +1.5 Sets": np.where(bo7, a_p15_7, a_p15_5),
        "Home +2.5 Sets": np.where(bo7, h_p25_7, h_p25_5),
        "Away +2.5 Sets": np.where(bo7, a_p25_7, a_p25_5),
    }


def train_7_model_set_strength(X_tr, y_tr, X_val, y_val):
    print("   Training 7-model GBDT + Deep Neural Net stack for Home Set-Win %...")
    m_xgb = xgb.XGBRegressor(
        n_estimators=500, learning_rate=0.025, max_depth=5,
        subsample=0.8, colsample_bytree=0.75, min_child_weight=30,
        reg_lambda=10.0, tree_method="hist", random_state=42, n_jobs=-1
    )
    m_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

    m_lgb = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.025, num_leaves=31,
        subsample=0.8, colsample_bytree=0.75, min_child_samples=60,
        reg_lambda=10.0, random_state=42, verbose=-1, n_jobs=-1
    )
    m_lgb.fit(X_tr, y_tr)

    m_cat = CatBoostRegressor(
        iterations=600, learning_rate=0.03, depth=6,
        l2_leaf_reg=10.0, random_seed=42, verbose=0, thread_count=-1
    )
    m_cat.fit(X_tr, y_tr)

    m_hgb = HistGradientBoostingRegressor(
        learning_rate=0.03, max_iter=400, max_leaf_nodes=31,
        min_samples_leaf=60, l2_regularization=10.0, random_state=42
    )
    m_hgb.fit(X_tr, y_tr)

    m_et = ExtraTreesRegressor(
        n_estimators=120, max_depth=12, min_samples_leaf=50,
        max_features=0.7, n_jobs=-1, random_state=42
    )
    m_et.fit(X_tr, y_tr)

    m_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=30.0))])
    m_ridge.fit(X_tr, y_tr)

    m_mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, batch_size=512, max_iter=30, early_stopping=True, random_state=42))
    ])
    m_mlp.fit(X_tr, y_tr)

    models = {"xgb": m_xgb, "lgb": m_lgb, "cat": m_cat, "hgb": m_hgb, "et": m_et, "ridge": m_ridge, "mlp": m_mlp}
    val_preds = np.column_stack([np.clip(m.predict(X_val), 0.05, 0.95) for m in models.values()])
    meta = Ridge(alpha=30.0, positive=True).fit(val_preds, y_val)
    return models, meta


def predict_suite(models, meta, X):
    indiv = np.column_stack([np.clip(m.predict(X), 0.05, 0.95) for m in models.values()])
    blended = np.clip(meta.predict(indiv), 0.05, 0.95)
    return blended, indiv


def main():
    print("1. Loading & building Table Tennis V10 35-Feature Dataset...")
    raw = load_tt_dataset("data")
    df = build_tt_features(raw, min_player_games=5)
    df["h_set_pct"] = df["HomeSets"] / np.maximum(df["HomeSets"] + df["AwaySets"], 1)

    n = len(df)
    c1, c2 = int(n * 0.70), int(n * 0.85)
    train_df = df.iloc[:c1].reset_index(drop=True)
    val_df = df.iloc[c1:c2].reset_index(drop=True)
    test_df = df.iloc[c2:].reset_index(drop=True)

    print(f"   Total: {n:,} | Train: {len(train_df):,} | Val: {len(val_df):,} | Unseen Test: {len(test_df):,}")
    X_tr = train_df[TT_FEATURES].astype(np.float32)
    X_val = val_df[TT_FEATURES].astype(np.float32)
    X_te = test_df[TT_FEATURES].astype(np.float32)

    print("2. Training Stage-1 V10 Set-Strength Ensemble...")
    models, meta = train_7_model_set_strength(X_tr, train_df["h_set_pct"].values, X_val, val_df["h_set_pct"].values)

    sp_val, sp_val_ind = predict_suite(models, meta, X_val)
    mk_val = tt_markov_probs(sp_val, val_df["is_bo7"].values)

    # Fit Isotonic Calibrators
    diff_val = val_df["HomeSets"].values - val_df["AwaySets"].values
    win_p = np.concatenate([mk_val["Home ML"], mk_val["Away ML"]])
    win_y = np.concatenate([(diff_val > 0).astype(float), (diff_val < 0).astype(float)])
    set_p = np.concatenate([mk_val["Home +1.5 Sets"], mk_val["Away +1.5 Sets"], mk_val["Home +2.5 Sets"], mk_val["Away +2.5 Sets"]])
    set_y = np.concatenate([
        (diff_val >= -1).astype(float), (diff_val <= 1).astype(float),
        (diff_val >= -2).astype(float), (diff_val <= 2).astype(float),
    ])

    cal_win = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(win_p, win_y)
    cal_set = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(set_p, set_y)

    # Stage-2 Meta-Labeling AI (vectorized for speed on 75k+ val rows)
    dis_val = np.std(sp_val_ind, axis=1)
    vol_val = 0.5 * (val_df["h_vol10"].values + val_df["a_vol10"].values)
    elo_abs_val = np.abs(val_df["elo_diff"].values)
    meta_X_list, meta_y_list = [], []
    for key, y_vec in [
        ("Home ML", (diff_val > 0).astype(float)),
        ("Away ML", (diff_val < 0).astype(float)),
        ("Home +1.5 Sets", (diff_val >= -1).astype(float)),
        ("Away +1.5 Sets", (diff_val <= 1).astype(float)),
        ("Home +2.5 Sets", (diff_val >= -2).astype(float)),
        ("Away +2.5 Sets", (diff_val <= 2).astype(float)),
    ]:
        p_vec = mk_val[key]
        mask = p_vec >= 0.72
        if mask.any():
            meta_X_list.append(np.column_stack([p_vec[mask], dis_val[mask], vol_val[mask], elo_abs_val[mask]]))
            meta_y_list.append(y_vec[mask])

    meta_clf = lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.03, num_leaves=15,
        min_child_samples=80, reg_lambda=10.0, random_state=42, verbose=-1, n_jobs=-1
    ).fit(np.vstack(meta_X_list), np.concatenate(meta_y_list))

    # Evaluate on Unseen Test Set
    sp_te, sp_te_ind = predict_suite(models, meta, X_te)
    mk_te = tt_markov_probs(sp_te, test_df["is_bo7"].values)
    dis_te = np.std(sp_te_ind, axis=1)
    vol_te = 0.5 * (test_df["h_vol10"].values + test_df["a_vol10"].values)
    elo_abs_te = np.abs(test_df["elo_diff"].values)
    diff_te = test_df["HomeSets"].values - test_df["AwaySets"].values

    tiers = {"Tier 1 (92%+ Ultra-Safe)": [], "Tier 2 (86%-92% Safe)": [], "Tier 3 (80%-86% Solid)": []}
    for key, cal_fn, y_vec in [
        ("Home ML", cal_win, (diff_te > 0)),
        ("Away ML", cal_win, (diff_te < 0)),
        ("Home +1.5 Sets", cal_set, (diff_te >= -1)),
        ("Away +1.5 Sets", cal_set, (diff_te <= 1)),
        ("Home +2.5 Sets", cal_set, (diff_te >= -2)),
        ("Away +2.5 Sets", cal_set, (diff_te <= 2)),
    ]:
        cp = cal_fn.predict(mk_te[key])
        m80 = cp >= 0.80
        if not m80.any():
            continue
        mp = meta_clf.predict_proba(np.column_stack([cp[m80], dis_te[m80], vol_te[m80], elo_abs_te[m80]]))[:, 1]
        ok = mp >= 0.82
        cp_ok, y_ok = cp[m80][ok], y_vec[m80][ok]
        tiers["Tier 1 (92%+ Ultra-Safe)"].extend(y_ok[cp_ok >= 0.92].tolist())
        tiers["Tier 2 (86%-92% Safe)"].extend(y_ok[(cp_ok >= 0.86) & (cp_ok < 0.92)].tolist())
        tiers["Tier 3 (80%-86% Solid)"].extend(y_ok[(cp_ok >= 0.80) & (cp_ok < 0.86)].tolist())

    print(f"\n📊 V10 TABLE TENNIS OUT-OF-SAMPLE RESULTS ({len(test_df):,} unseen matches)")
    for name, res in tiers.items():
        if res:
            print(f"   {name:26s}: {len(res):6d} picks | True Win Rate: {np.mean(res)*100:.2f}%")

    joblib.dump(
        {"models": models, "meta": meta, "cal_win": cal_win, "cal_set": cal_set, "meta_clf": meta_clf},
        "models/v10_tt_ensemble.joblib",
    )
    with open("models/v10_tt_calibration.json", "w") as f:
        json.dump({"features": TT_FEATURES}, f, indent=2)
    print("\n✅ Saved V10 Table Tennis Ensemble to models/v10_tt_ensemble.joblib")


if __name__ == "__main__":
    main()