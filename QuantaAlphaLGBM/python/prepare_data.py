"""
Generate pickle data file from futures CSV files.

CLI: python3 prepare_data.py <csv_dir> <output_pkl_path>

Each CSV has columns: Date, Open, High, Low, Close, Volume
Output pickle has MultiIndex (instrument, datetime) with columns:
  $open, $close, $high, $low, $volume, $return
"""

import os
import sys
from pathlib import Path

import pandas as pd


def generate(csv_dir: str, output_path: str, max_instruments: int = 0,
             instruments: str = "") -> None:
    csv_dir = Path(csv_dir)
    assert csv_dir.exists(), f"CSV directory does not exist: {csv_dir}"

    csv_files = sorted(csv_dir.glob("*.csv"))
    assert len(csv_files) > 0, f"No CSV files found in {csv_dir}"

    # Filter to explicit instrument list if provided
    if instruments:
        allowed = set(instruments.split(","))
        csv_files = [f for f in csv_files if f.stem in allowed]
        missing = allowed - {f.stem for f in csv_files}
        if missing:
            print(f"WARNING: instruments not found in {csv_dir}: {sorted(missing)}")
        print(f"Filtered to {len(csv_files)} instruments: {[f.stem for f in csv_files]}")
    elif max_instruments > 0 and len(csv_files) > max_instruments:
        csv_files = csv_files[:max_instruments]
        print(f"Limiting to {max_instruments} instruments (of {len(sorted(csv_dir.glob('*.csv')))} available)")

    print(f"Found {len(csv_files)} CSV files in {csv_dir}")

    CHUNK_SIZE = 50
    data = None
    for chunk_start in range(0, len(csv_files), CHUNK_SIZE):
        chunk_files = csv_files[chunk_start:chunk_start + CHUNK_SIZE]
        frames = []
        for csv_path in chunk_files:
            instrument = csv_path.stem
            df = pd.read_csv(csv_path, parse_dates=["Date"])
            df = df.rename(columns={
                "Date": "datetime",
                "Open": "$open",
                "Close": "$close",
                "High": "$high",
                "Low": "$low",
                "Volume": "$volume",
            })
            df["instrument"] = instrument
            df = df[["datetime", "instrument", "$open", "$close", "$high", "$low", "$volume"]]
            frames.append(df)
        chunk_data = pd.concat(frames, ignore_index=True)
        del frames
        if data is None:
            data = chunk_data
        else:
            data = pd.concat([data, chunk_data], ignore_index=True)
        del chunk_data
        print(f"  Processed {min(chunk_start + CHUNK_SIZE, len(csv_files))}/{len(csv_files)} CSV files")

    data = data.set_index(["instrument", "datetime"]).sort_index()

    # Compute daily return per instrument, cap at +/-15% to filter contract-roll artifacts
    MAX_DAILY_RETURN = 0.15
    raw_return = data.groupby(level="instrument")["$close"].pct_change().fillna(0)
    data["$return"] = raw_return.clip(-MAX_DAILY_RETURN, MAX_DAILY_RETURN)

    print(f"Total rows: {len(data)}, instruments: {data.index.get_level_values('instrument').nunique()}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_pickle(str(output_path))
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare daily price/volume pickle from CSV files")
    parser.add_argument("csv_dir", help="Directory containing per-instrument CSV files")
    parser.add_argument("output_path", help="Output pickle path")
    parser.add_argument("max_instruments", nargs="?", default="0", help="Max instruments (0=all)")
    parser.add_argument("instruments", nargs="?", default="", help="Comma-separated instrument list")
    args = parser.parse_args()
    generate(args.csv_dir, args.output_path,
             max_instruments=int(args.max_instruments),
             instruments=args.instruments)
