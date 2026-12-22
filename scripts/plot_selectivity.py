#!/usr/bin/env python3
"""
plot_selectivity.py
-------------------
Evaluates Flat vs. BloomTree (BF=16) across query selectivities from a single
Row Group needle (1 RG = 0.01%) up to a 500-RG scan (5.00%) at 10,000 Row Groups.
Outputs charts/fig5_selectivity_needle_to_scan.png and .svg.
"""

import csv
import os
import re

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


def parse_meta(filename: str):
    low = filename.lower()
    layout = "CLUSTERED" if "clustered" in low else "DISPERSED"
    fpp = "0.0001" if ("0p0001" in low or "0.0001" in low) else "0.005"
    m_trg = re.search(r"trg(\d+)", low)
    if m_trg:
        trg = int(m_trg.group(1))
    else:
        m_rg = re.search(r"rg(\d+)", low)
        rg = int(m_rg.group(1)) if m_rg else 10000
        trg = max(1, (rg * 5) // 100)
    return layout, fpp, trg


def load_csv(path: str):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    sel_rows = load_csv("selection_results.csv")
    if not sel_rows:
        print("No data found in selection_results.csv.")
        return

    records = {}
    trgs_set = set()
    for r in sel_rows:
        if int(r["row_groups"]) != 10000 or r["category"] == "ABSENT":
            continue
        var = r["variant"]
        bf = int(r["branching_factor"])
        if var not in ("Flat", "Tree Recursive"):
            continue
        if var == "Tree Recursive" and bf != 16:
            continue

        layout, fpp, trg = parse_meta(r["file"])
        if "trg" not in r["file"].lower() and trg != 500:
            continue
        trgs_set.add(trg)
        q = max(1, int(r["queries"]))
        records[(layout, fpp, trg, var)] = float(r["median_us"]) / q

    trgs = sorted(trgs_set)
    if not trgs:
        print("No matching rows for row_groups=10000 in selection_results.csv.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.9))
    x_labels = [f"{t} RG\n({t/100:.2f}%)" for t in trgs]
    x = np.arange(len(trgs))

    series_cfg = [
        ("Flat Baseline (DISPERSED, FPP=0.0001)", "DISPERSED", "0.0001", "Flat", "--", "s", "#333333"),
        ("BloomTree BF=16 (DISPERSED, FPP=0.005)", "DISPERSED", "0.005", "Tree Recursive", "-", "^", "#E69F00"),
        ("BloomTree BF=16 (DISPERSED, FPP=0.0001)", "DISPERSED", "0.0001", "Tree Recursive", "-", "o", "#0072B2"),
        ("BloomTree BF=16 (CLUSTERED, FPP=0.0001)", "CLUSTERED", "0.0001", "Tree Recursive", "-", "D", "#009E73"),
    ]
    for label, layout, fpp, var, ls, mk, col in series_cfg:
        xs_valid, ys_valid = [], []
        for idx, trg in enumerate(trgs):
            val = records.get((layout, fpp, trg, var))
            if val is not None:
                xs_valid.append(idx)
                ys_valid.append(val)
        if xs_valid:
            ax1.plot(xs_valid, ys_valid, linestyle=ls, marker=mk, linewidth=2.2,
                     markersize=6, color=col, label=label)

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Matching Row Groups per Key (out of 10,000 RGs)")
    ax1.set_ylabel("Median Filter Selection Latency (µs)")
    ax1.set_title("A. Selection Latency from Needle (1 RG) to 5% Scan")
    ax1.legend(loc="upper left", fontsize=8.0)

    sp_cfg = [
        ("DISPERSED (FPP=0.005)", "DISPERSED", "0.005", "^", "#E69F00"),
        ("DISPERSED (FPP=0.0001)", "DISPERSED", "0.0001", "o", "#0072B2"),
        ("CLUSTERED (FPP=0.0001)", "CLUSTERED", "0.0001", "D", "#009E73"),
    ]
    for label, layout, fpp, mk, col in sp_cfg:
        xs_valid, ys_valid = [], []
        for idx, trg in enumerate(trgs):
            f_v = records.get((layout, fpp, trg, "Flat"))
            t_v = records.get((layout, fpp, trg, "Tree Recursive"))
            if f_v is not None and t_v is not None and t_v > 0:
                xs_valid.append(idx)
                ys_valid.append(f_v / t_v)
        if xs_valid:
            ax2.plot(xs_valid, ys_valid, marker=mk, linewidth=2.2,
                     markersize=6, color=col, label=label)

    ax2.axhline(1.0, color="#B22222", linestyle="--", linewidth=1.2, label="Break-even (1.0×)")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlabel("Matching Row Groups per Key (out of 10,000 RGs)")
    ax2.set_ylabel("Selection Speedup vs. Flat (×)")
    ax2.set_title("B. BloomTree Speedup Factor vs. Query Selectivity")
    ax2.legend(loc="upper right", fontsize=8.2)

    os.makedirs("charts", exist_ok=True)
    fig.tight_layout()
    fig.savefig("charts/fig5_selectivity_needle_to_scan.png")
    fig.savefig("charts/fig5_selectivity_needle_to_scan.svg")
    plt.close(fig)
    print("Saved: charts/fig5_selectivity_needle_to_scan.png and charts/fig5_selectivity_needle_to_scan.svg")


if __name__ == "__main__":
    main()
