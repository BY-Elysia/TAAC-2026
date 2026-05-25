"""Analyze sequence timestamp coverage before/after truncation.

This script is read-only. It helps decide whether long-history sampling is
worth trying by reporting how many behaviors fall into several recency windows
for the full sequence and for the current max_len crop.
"""

import argparse
import glob
import json
import os
import re
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq


WINDOW_BOUNDS = [0, 3600, 86400, 7 * 86400, 30 * 86400, 10**12]
WINDOW_LABELS = ["<=1h", "1h-1d", "1d-7d", "7d-30d", ">30d"]


def parse_seq_max_lens(value: str) -> Dict[str, int]:
    result: Dict[str, int] = {}
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":", 1)
        result[k.strip()] = int(v.strip())
    return result


def iter_parquet_files(path: str) -> List[str]:
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.parquet")))
    else:
        files = [path]
    if not files:
        raise FileNotFoundError(f"No parquet files found at {path}")
    return files


def load_ts_cols_from_schema(schema_path: str) -> Dict[str, str]:
    with open(schema_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    result: Dict[str, str] = {}
    for domain, cfg in raw["seq"].items():
        prefix = cfg["prefix"]
        ts_fid = cfg["ts_fid"]
        if ts_fid is not None:
            result[domain] = f"{prefix}_{ts_fid}"
    return result


def infer_ts_cols_from_file(parquet_file: str) -> Dict[str, str]:
    """Infer per-domain timestamp columns from epoch-second-like seq columns."""
    pf = pq.ParquetFile(parquet_file)
    names = pf.schema_arrow.names
    seq_groups: Dict[str, List[str]] = {}
    for name in names:
        m = re.match(r"(domain_([abcd])_seq)_\d+$", name)
        if m:
            seq_groups.setdefault(f"seq_{m.group(2)}", []).append(name)

    result: Dict[str, str] = {}
    probe = pf.read_row_group(0, columns=[c for cols in seq_groups.values() for c in cols]).combine_chunks()
    for domain, cols in seq_groups.items():
        best_col: Optional[str] = None
        best_score = -1
        for col_name in cols:
            col = probe[col_name]
            vals = col.combine_chunks().values.to_numpy(zero_copy_only=False)
            vals = vals[vals > 0]
            if vals.size == 0:
                continue
            epoch_like = (vals >= 1_600_000_000) & (vals <= 1_900_000_000)
            score = int(epoch_like.sum())
            if score > best_score:
                best_score = score
                best_col = col_name
        if best_col is not None and best_score > 0:
            result[domain] = best_col
    return result


def summarize_matrix(counts: List[np.ndarray]) -> Dict[str, np.ndarray]:
    arr = np.asarray(counts, dtype=np.float64)
    if arr.size == 0:
        z = np.zeros(len(WINDOW_LABELS), dtype=np.float64)
        return {"mean": z, "p50": z, "p75": z, "p90": z}
    return {
        "mean": arr.mean(axis=0),
        "p50": np.percentile(arr, 50, axis=0),
        "p75": np.percentile(arr, 75, axis=0),
        "p90": np.percentile(arr, 90, axis=0),
    }


def fmt_windows(values: np.ndarray, decimals: int = 1) -> str:
    return ", ".join(
        f"{label}={value:.{decimals}f}"
        for label, value in zip(WINDOW_LABELS, values)
    )


def list_to_np(list_scalar) -> np.ndarray:
    values = list_scalar.as_py() or []
    return np.asarray(values, dtype=np.int64)


def analyze(
    files: Iterable[str],
    ts_cols: Dict[str, str],
    seq_max_lens: Dict[str, int],
    max_rows: int,
    max_row_groups: int,
) -> Dict[str, Dict[str, List[np.ndarray]]]:
    stats = {
        domain: {"lens": [], "full": [], "crop": []}
        for domain in sorted(ts_cols)
    }
    rows_seen = 0
    rgs_seen = 0
    columns = ["timestamp"] + [ts_cols[d] for d in sorted(ts_cols)]

    for file_path in files:
        pf = pq.ParquetFile(file_path)
        for rg in range(pf.metadata.num_row_groups):
            if max_row_groups > 0 and rgs_seen >= max_row_groups:
                return stats
            table = pf.read_row_group(rg, columns=columns).combine_chunks()
            now = table["timestamp"].to_numpy(zero_copy_only=False).astype(np.int64)
            n_rows = table.num_rows
            for i in range(n_rows):
                if max_rows > 0 and rows_seen >= max_rows:
                    return stats
                for domain, col_name in sorted(ts_cols.items()):
                    ts = list_to_np(table[col_name][i])
                    ts = ts[ts > 0]
                    max_len = seq_max_lens.get(domain, 256)
                    diff = np.maximum(now[i] - ts, 0)
                    crop_diff = diff[:max_len]
                    stats[domain]["lens"].append(len(ts))
                    stats[domain]["full"].append(np.histogram(diff, bins=WINDOW_BOUNDS)[0])
                    stats[domain]["crop"].append(np.histogram(crop_diff, bins=WINDOW_BOUNDS)[0])
                rows_seen += 1
            rgs_seen += 1
    return stats


def print_report(stats: Dict[str, Dict[str, List[np.ndarray]]], seq_max_lens: Dict[str, int]) -> None:
    for domain in sorted(stats):
        lens = np.asarray(stats[domain]["lens"], dtype=np.float64)
        if lens.size == 0:
            continue
        max_len = seq_max_lens.get(domain, 256)
        full = np.asarray(stats[domain]["full"], dtype=np.float64)
        crop = np.asarray(stats[domain]["crop"], dtype=np.float64)
        lost = full - crop

        print(f"\n{domain}  max_len={max_len}")
        print(
            "len mean %.1f p50 %.0f p75 %.0f p90 %.0f max %.0f >max %.1f%%"
            % (
                lens.mean(),
                np.percentile(lens, 50),
                np.percentile(lens, 75),
                np.percentile(lens, 90),
                lens.max(),
                100.0 * np.mean(lens > max_len),
            )
        )
        for name, counts in [("full", full), ("current_crop", crop), ("lost_by_crop", lost)]:
            summary = summarize_matrix([row for row in counts])
            print(name)
            print("  mean:", fmt_windows(summary["mean"], decimals=1))
            print("  p50 :", fmt_windows(summary["p50"], decimals=0))
            print("  p75 :", fmt_windows(summary["p75"], decimals=0))
            print("  p90 :", fmt_windows(summary["p90"], decimals=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="demo_1000.parquet")
    parser.add_argument("--schema_path", default="")
    parser.add_argument(
        "--seq_max_lens",
        default="seq_a:256,seq_b:256,seq_c:512,seq_d:512",
    )
    parser.add_argument("--max_rows", type=int, default=0, help="0 means all rows")
    parser.add_argument("--max_row_groups", type=int, default=0, help="0 means all row groups")
    args = parser.parse_args()

    files = iter_parquet_files(args.data_path)
    seq_max_lens = parse_seq_max_lens(args.seq_max_lens)

    schema_path = args.schema_path
    if not schema_path:
        candidate = os.path.join(args.data_path, "schema.json") if os.path.isdir(args.data_path) else ""
        if candidate and os.path.exists(candidate):
            schema_path = candidate

    if schema_path:
        ts_cols = load_ts_cols_from_schema(schema_path)
        print(f"Using timestamp columns from schema: {ts_cols}")
    else:
        ts_cols = infer_ts_cols_from_file(files[0])
        print(f"Inferred timestamp columns from {os.path.basename(files[0])}: {ts_cols}")

    stats = analyze(
        files=files,
        ts_cols=ts_cols,
        seq_max_lens=seq_max_lens,
        max_rows=args.max_rows,
        max_row_groups=args.max_row_groups,
    )
    print_report(stats, seq_max_lens)


if __name__ == "__main__":
    main()
