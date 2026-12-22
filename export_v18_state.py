import os
import joblib
from features_tt_v18 import load_tt_dataset
from engine_tt_v18 import UnifiedV18State, _feed_dataframe_to_state

OUT_PATH = os.path.join("data", "v18_state.joblib")


def main():
    print("1. Loading master_tt_data.csv...")
    df = load_tt_dataset()
    print(f"   Loaded {len(df):,} clean matches. Building V18 player state...")

    st = UnifiedV18State()
    _feed_dataframe_to_state(st, df)
    max_ts = int(df["Timestamp"].max()) if len(df) else 0

    os.makedirs("data", exist_ok=True)
    payload = {
        "state": st,
        "max_ts": max_ts,
        "rows": len(df),
    }
    joblib.dump(payload, OUT_PATH, compress=3)
    size_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f"Saved {OUT_PATH} ({size_mb:.2f} MB) | max_ts={max_ts}")
    if size_mb >= 95.0:
        print("WARNING: File is close to GitHub's 100 MB push limit!")
    else:
        print("OK: File size is safe to push directly to your private GitHub repo.")


if __name__ == "__main__":
    main()