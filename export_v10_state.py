import os
import joblib
from features_tt import load_tt_dataset
from engine_tt_v10 import UnifiedV10State, _feed_dataframe_to_state

OUT_PATH = os.path.join("data", "v10_state.joblib")


def main():
    df = load_tt_dataset("data")
    st = UnifiedV10State()
    _feed_dataframe_to_state(st, df)
    max_ts = int(df["Timestamp"].max()) if len(df) else 0
    os.makedirs("data", exist_ok=True)
    joblib.dump({"state": st, "max_ts": max_ts, "rows": len(df)}, OUT_PATH, compress=3)
    print(f"Saved {OUT_PATH} ({os.path.getsize(OUT_PATH)/1e6:.2f} MB) | max_ts={max_ts}")


if __name__ == "__main__":
    main()