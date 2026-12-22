#!/usr/bin/env python3
"""
plot_e2e.py
-----------
Generates End-to-End query latency breakdowns (in-memory Bloom filter selection
vs. Apache Arrow Row Group read, decompression, and verification) from e2e_results.csv.
Outputs charts/fig4_e2e_io_breakdown.png and charts/fig4_e2e_io_breakdown.svg.
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def detect_layout(filename: str) -> str:
    return "CLUSTERED" if "CLUSTERED" in filename.upper() else "DISPERSED"


def detect_fpp(filename: str) -> str:
    low = filename.lower()
    if "0p0001" in low or "0.0001" in low:
        return "0.0001"
    if "0p005" in low or "0.005" in low:
        return "0.005"
    return "default"


def load_csv(path: str):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return [], []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return (reader.fieldnames or []), list(reader)


def pick_col(fieldnames, candidates):
    for c in candidates:
        if c in fieldnames:
            return c
    for f in fieldnames:
        fl = f.lower()
        for c in candidates:
            if c in fl:
                return f
    return None


def main():
    fieldnames, rows = load_csv("e2e_results.csv")
    if not rows:
        print("No data found in e2e_results.csv.")
        return

    col_file = pick_col(fieldnames, ["file"])
    col_rg = pick_col(fieldnames, ["row_groups"])
    col_bf = pick_col(fieldnames, ["branching_factor"])
    col_cat = pick_col(fieldnames, ["category"])
    col_var = pick_col(fieldnames, ["variant"])
    col_q = pick_col(fieldnames, ["queries"])

    col_total = pick_col(fieldnames, ["total_median_us", "median_us", "total_us"])
    col_sel = pick_col(fieldnames, ["selection_us", "select_us", "filter_us"])
    col_read = pick_col(fieldnames, ["read_rg_us", "read_us", "io_us", "parquet_read_us"])
    col_ver = pick_col(fieldnames, ["verify_us", "scan_us", "decode_us"])

    filtered = [
        r for r in rows
        if (not col_bf or not r.get(col_bf) or int(r[col_bf]) == 16)
        and (not col_var or r[col_var] in ("Flat", "Tree Recursive"))
    ] or rows

    max_rg = max(int(r[col_rg]) for r in filtered if col_rg and r.get(col_rg))
    sub = [r for r in filtered if col_rg and int(r[col_rg]) == max_rg]
    if not sub:
        return

    labels, sel_vals, io_vals = [], [], []
    for r in sub:
        fname = r[col_file]
        layout = detect_layout(fname)
        fpp = detect_fpp(fname)
        cat = r[col_cat]
        var = "BloomTree (BF=16)" if "Tree" in r[col_var] else r[col_var]
        q = max(1, int(r[col_q])) if (col_q and r.get(col_q)) else 1

        tot = float(r[col_total]) / q if (col_total and r.get(col_total)) else 0.0
        sel = float(r[col_sel]) / q if (col_sel and r.get(col_sel)) else 0.0
        rd = float(r[col_read]) / q if (col_read and r.get(col_read)) else 0.0
        vr = float(r[col_ver]) / q if (col_ver and r.get(col_ver)) else 0.0
        io_sum = (rd + vr) if (rd + vr) > 0 else max(0.0, tot - sel)

        labels.append(f"{layout}\n{cat} (FPP={fpp})\n[{var}]")
        sel_vals.append(sel)
        io_vals.append(io_sum)

    os.makedirs("charts", exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.0, 5.2))
    x = np.arange(len(labels))
    w = 0.55

    ax.bar(x, sel_vals, w, label="Filter Selection (RAM)", color="#009E73")
    ax.bar(x, io_vals, w, bottom=sel_vals, label="Parquet Read + Decompress + Verify", color="#56B4E9")

    for i, (s, io) in enumerate(zip(sel_vals, io_vals)):
        tot = s + io
        if tot > 0:
            pct = (s / tot) * 100.0
            ax.text(i, tot + max(tot * 0.02, 2.0), f"{tot:.0f} µs\n(sel: {pct:.0f}%)",
                    ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("End-to-End Median Latency per Query (µs)")
    ax.set_title(f"End-to-End Query Breakdown at {max_rg:,} Row Groups: Filter Selection vs. Arrow I/O")
    ax.legend(loc="upper right")
    fig.tight_layout()

    fig.savefig("charts/fig4_e2e_io_breakdown.png")
    fig.savefig("charts/fig4_e2e_io_breakdown.svg")
    plt.close(fig)
    print("Saved: charts/fig4_e2e_io_breakdown.png and charts/fig4_e2e_io_breakdown.svg")


if __name__ == "__main__":
    main()
