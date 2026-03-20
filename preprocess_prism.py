#!/usr/bin/env python3
"""
PRISM preprocessing script extracted and regularized from the uploaded notebook.

Pipeline per CSV:
1. infer/sanitize datetime column
2. sort by time
3. keep non-empty numeric series columns
4. forward-fill/back-fill missing values, then fill remaining with 0
5. split train/test using T_train = T - pred_len
6. fit MinMax scaler on TRAIN only
7. transform full sequence with train-fitted scaler
8. optional light denoising on TRAIN (moving average)
9. save processed arrays and metadata

Outputs per file:
    <output_dir>/<file_stem>/
        processed_arrays.npz
        scaler_stats.npz
        metadata.json
        series_columns.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


DEFAULT_DATE_CANDIDATES = [
    "date", "Date", "DATE",
    "time", "Time",
    "timestamp", "Timestamp",
]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def infer_date_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in df.columns:
        if c in candidates:
            return c
    if len(df.columns) == 0:
        return None
    c0 = df.columns[0]
    try:
        _ = pd.to_datetime(df[c0], errors="raise")
        return c0
    except Exception:
        return None


class MinMaxScalerTS:
    def __init__(self):
        self.min = None
        self.max = None

    def fit(self, data: np.ndarray):
        self.min = np.nanmin(data, axis=0, keepdims=True)
        self.max = np.nanmax(data, axis=0, keepdims=True)
        same = self.max <= self.min
        self.max[same] = self.min[same] + 1.0
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.min) / (self.max - self.min)

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return data * (self.max - self.min) + self.min


def moving_average(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x.copy()
    kernel = np.ones(w, dtype=np.float32) / float(w)
    y = np.convolve(x, kernel, mode="same")
    y[: w // 2] = x[: w // 2]
    y[-(w // 2):] = x[-(w // 2):]
    return y.astype(np.float32)


@dataclass
class PreprocessConfig:
    pred_len: int = 96
    context_len: int = 192
    denoise_method: str = "none"  # one of: none, ma
    denoise_ma_window: int = 5
    date_candidates: List[str] = None

    def __post_init__(self):
        if self.date_candidates is None:
            self.date_candidates = DEFAULT_DATE_CANDIDATES.copy()


def preprocess_one_csv(filepath: str, out_root: str, cfg: PreprocessConfig) -> dict:
    df = pd.read_csv(filepath)
    if df.empty:
        raise ValueError("Input CSV is empty.")

    date_col = infer_date_col(df, cfg.date_candidates)
    if date_col is None:
        raise ValueError(
            "Cannot find a date/time column. Add a recognized column such as "
            "date/time/timestamp, or place the datetime column first."
        )

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(by=date_col).reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid rows remain after datetime parsing.")

    series_cols = [c for c in df.columns if c != date_col]
    series_cols = [c for c in series_cols if df[c].notna().sum() > 0]
    if not series_cols:
        raise ValueError("No non-empty series columns found after removing datetime column.")

    # Force numeric conversion. Non-numeric tokens become NaN and are then imputed.
    X_raw_df = df[series_cols].apply(pd.to_numeric, errors="coerce")
    X_raw = X_raw_df.ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)

    T, N = X_raw.shape
    H = cfg.pred_len
    L = cfg.context_len
    if T <= L + H + 5:
        raise ValueError(
            f"Too few rows ({T}) for context_len={L} and pred_len={H}. "
            f"Need more than {L + H + 5} rows."
        )

    T_train = T - H
    X_train_raw = X_raw[:T_train]

    scaler = MinMaxScalerTS().fit(X_train_raw)
    X_all_norm = scaler.transform(X_raw).astype(np.float32)
    X_train_norm = X_all_norm[:T_train].copy()

    if cfg.denoise_method == "none":
        X_train_norm_deno = X_train_norm.copy()
    elif cfg.denoise_method == "ma":
        w = max(1, int(cfg.denoise_ma_window))
        X_train_norm_deno = np.stack(
            [moving_average(X_train_norm[:, j], w) for j in range(N)], axis=1
        ).astype(np.float32)
    else:
        raise ValueError("Unsupported denoise_method. Use 'none' or 'ma'.")

    X_all_norm_deno = X_all_norm.copy()
    X_all_norm_deno[:T_train] = X_train_norm_deno

    file_stem = os.path.splitext(os.path.basename(filepath))[0]
    out_dir = os.path.join(out_root, file_stem)
    ensure_dir(out_dir)

    np.savez_compressed(
        os.path.join(out_dir, "processed_arrays.npz"),
        X_raw=X_raw,
        X_train_raw=X_train_raw,
        X_all_norm=X_all_norm,
        X_train_norm=X_train_norm,
        X_train_norm_deno=X_train_norm_deno,
        X_all_norm_deno=X_all_norm_deno,
        dates=df[date_col].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(dtype=object),
    )
    np.savez_compressed(
        os.path.join(out_dir, "scaler_stats.npz"),
        scaler_min=scaler.min.astype(np.float32),
        scaler_max=scaler.max.astype(np.float32),
    )

    with open(os.path.join(out_dir, "series_columns.json"), "w", encoding="utf-8") as f:
        json.dump(series_cols, f, ensure_ascii=False, indent=2)

    metadata = {
        "source_file": os.path.abspath(filepath),
        "date_column": date_col,
        "n_rows": int(T),
        "n_series": int(N),
        "pred_len": int(H),
        "context_len": int(L),
        "train_rows": int(T_train),
        "test_rows": int(H),
        "denoise_method": cfg.denoise_method,
        "denoise_ma_window": int(cfg.denoise_ma_window),
        "output_dir": os.path.abspath(out_dir),
    }
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess CSV time-series files for PRISM-style training.")
    p.add_argument("--data_dir", type=str, required=True, help="Directory containing source CSV files.")
    p.add_argument("--file_glob", type=str, default="*.csv", help="Glob for matching files under data_dir.")
    p.add_argument("--output_dir", type=str, required=True, help="Directory to save processed artifacts.")
    p.add_argument("--pred_len", type=int, default=96)
    p.add_argument("--context_len", type=int, default=192)
    p.add_argument("--denoise_method", type=str, default="none", choices=["none", "ma"])
    p.add_argument("--denoise_ma_window", type=int, default=5)
    p.add_argument(
        "--date_candidates",
        type=str,
        nargs="*",
        default=DEFAULT_DATE_CANDIDATES,
        help="Candidate datetime column names.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    cfg = PreprocessConfig(
        pred_len=args.pred_len,
        context_len=args.context_len,
        denoise_method=args.denoise_method,
        denoise_ma_window=args.denoise_ma_window,
        date_candidates=list(args.date_candidates),
    )

    files = sorted(glob.glob(os.path.join(args.data_dir, args.file_glob)))
    if not files:
        raise FileNotFoundError(f"No CSV files found at {args.data_dir} / {args.file_glob}")

    summary = []
    for fp in files:
        try:
            meta = preprocess_one_csv(fp, args.output_dir, cfg)
            summary.append(meta)
            print(f"[OK] {os.path.basename(fp)} -> {meta['output_dir']}")
        except Exception as e:
            print(f"[ERROR] {fp}: {e}")

    with open(os.path.join(args.output_dir, "preprocess_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Saved preprocess summary to {os.path.join(args.output_dir, 'preprocess_summary.json')}")


if __name__ == "__main__":
    main()
