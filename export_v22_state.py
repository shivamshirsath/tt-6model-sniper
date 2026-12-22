"""
Generates data/v22_state.joblib from data/master_tt_data.csv (+ cloud_recent_results.csv if present).
Run once locally on your PC, then upload data/v22_state.joblib to your private GitHub repo.
"""
from __future__ import annotations

import os
import time
import joblib
import pandas as pd

import engine_tt_v22 as eng22
from features_tt_v18 import load_tt_dataset

OUT_PATH = os.path.join("data", "v22_state.joblib")
RECENT_CSV = os.path.join("data", "cloud_recent_results.csv")


def main():
    t0 = time.time()
    print("1. Loading master dataset...")
    df = load_tt_dataset()

    if os.path.exists(RECENT_CSV):
        rec = pd.read_csv(RECENT_CSV)
        if not rec.empty:
            df = pd.concat([df, rec], ignore_index=True)
            df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce").fillna(0).astype("int64")
            df = df.drop_duplicates(subset=["Timestamp", "HomeTeam", "AwayTeam", "HomeSets", "AwaySets"], keep="last")
            df = df.sort_values(["Timestamp"], kind="mergesort").reset_index(drop=True)
            print(f"   Merged {len(rec):,} recent cloud rows -> Total: {len(df):,} rows.")

    print("2. Replaying UnifiedV22State...")
    st = eng22.UnifiedV22State()
    eng22._feed_dataframe_to_state(st, df)
    max_ts = int(df["Timestamp"].max()) if not df.empty else 0

    os.makedirs("data", exist_ok=True)
    joblib.dump({"state": st, "max_ts": max_ts, "rows": len(df)}, OUT_PATH, compress=3)
    print(f"3. Saved {OUT_PATH} (max_ts={max_ts}) in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()