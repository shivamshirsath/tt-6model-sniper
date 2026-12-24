"""
Exports data/v20_state.joblib using engine_tt_v20's actual state class.
"""
from __future__ import annotations

import inspect
import os
import joblib
import pandas as pd
import engine_tt_v20 as eng20
import features_tt_v20 as feat20

STATE_OUT = os.path.join("data", "v20_state.joblib")
CSV_PATH = os.path.join("data", "master_tt_data.csv")


def _create_v20_state():
    # Find the state class that implements update_batch
    for mod in (eng20, feat20):
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if hasattr(obj, "update_batch"):
                return obj()
    raise RuntimeError("Could not find V20 state class with update_batch in engine_tt_v20 / features_tt_v20.")


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Missing {CSV_PATH}")

    print(f"[V20] Reading {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)
    df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce").fillna(0).astype("int64")
    df = df[df["Timestamp"] > 0].sort_values("Timestamp", kind="mergesort").reset_index(drop=True)

    st = _create_v20_state()
    print(f"[V20] Feeding {len(df):,} rows into {type(st).__name__}...")
    eng20._feed_dataframe_to_state(st, df)

    max_ts = int(df["Timestamp"].max()) if not df.empty else 0
    os.makedirs("data", exist_ok=True)
    joblib.dump({"state": st, "max_ts": max_ts}, STATE_OUT, compress=3)
    st_mb = os.path.getsize(STATE_OUT) / (1024 * 1024)
    print(f"[V20] Saved {STATE_OUT} ({st_mb:.2f} MB | max_ts={max_ts})")


if __name__ == "__main__":
    main()