import matplotlib.pyplot as plt
import numpy as np

# Publikacyjna konfiguracja czcionek i stylu (kompatybilna z LaTeX / IEEE / ACM)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BACKENDS = ["FullScan", "PyArrow\nBloom", "BloomTree\nBatched"]
COLORS = ["#8C969E", "#4A7BB7", "#D95F02"]  # Szary, Niebieski, Pomaranczowy (colorblind-safe)

# Dane zmierzone w eksperymentach PyTorch (Workload W2, FPP=1e-4)
# 1. Contrastive Fine-Tuning (3 epoki, M ~ 128)
ft_io = np.array([38.77, 32.11, 3.25])
ft_comp = np.array([0.17, 0.07, 0.07])
ft_tot = ft_io + ft_comp

# 2. RAG Batch Context Hydration (B=16, k=8, M <= 128)
rag_p50 = np.array([1478.2, 1272.3, 172.3])
rag_p95 = np.array([1607.2, 1362.0, 225.6])
rag_qps = np.array([10.6, 12.6, 90.2])

# 3. GNN 2-Hop Neighborhood Sampling (25 krokow, M ~ 194.8)
gnn_io = np.array([40.20, 31.64, 6.75])
gnn_comp = np.array([0.69, 0.31, 0.58])
gnn_tot = gnn_io + gnn_comp


def annotate_speedups(ax, totals, y_offset=1.0):
    base = totals[0]
    for i, val in enumerate(totals):
        sp = base / val
        label = f"{val:.2f}s\n(1.0x)" if i == 0 else f"{val:.2f}s\n({sp:.2f}x)"
        weight = "bold" if i == 2 else "normal"
        color = "#B24A00" if i == 2 else "#222222"
        ax.text(
            i, val + y_offset, label,
            ha="center", va="bottom", fontsize=8, fontweight=weight, color=color
        )


def main():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), dpi=300)
    x = np.arange(len(BACKENDS))
    width = 0.52

    # --- PANEL A: Contrastive Fine-Tuning (Stacked I/O vs NN Compute) ---
    ax = axes[0]
    b1 = ax.bar(x, ft_io, width, color=COLORS, edgecolor="black", linewidth=0.6, label="Data I/O")
    b2 = ax.bar(
        x, ft_comp, width, bottom=ft_io,
        color="#2B2D42", edgecolor="black", linewidth=0.6, hatch="//", label="NN Compute"
    )
    ax.set_title("(a) Contrastive Fine-Tuning (M ~ 128)")
    ax.set_ylabel("Wall-Clock Time (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(BACKENDS)
    ax.set_ylim(0, 48)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    annotate_speedups(ax, ft_tot, y_offset=0.9)

    # Legenda dla slupkow skumulowanych
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor="#8C969E", edgecolor="black", linewidth=0.6, label="Data I/O"),
        Patch(facecolor="#2B2D42", edgecolor="black", linewidth=0.6, hatch="//", label="Model Compute"),
    ]
    ax.legend(handles=legend_elems, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

    # --- PANEL B: RAG Batch Hydration (p50 & p95 Latency) ---
    ax = axes[1]
    w2 = 0.34
    rects_p50 = ax.bar(
        x - w2 / 2, rag_p50, w2,
        color=COLORS, edgecolor="black", linewidth=0.6, label="p50 Latency"
    )
    rects_p95 = ax.bar(
        x + w2 / 2, rag_p95, w2,
        color=COLORS, edgecolor="black", linewidth=0.6, alpha=0.55, hatch="..", label="p95 Latency"
    )
    ax.set_title("(b) RAG Batch Hydration (B=16, k=8)")
    ax.set_ylabel("Batch Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(BACKENDS)
    ax.set_ylim(0, 1950)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for i in range(len(BACKENDS)):
        sp_p50 = rag_p50[0] / rag_p50[i]
        lbl = f"{rag_p50[i]:.0f}ms" if i == 0 else f"{rag_p50[i]:.0f}ms\n({sp_p50:.1f}x)"
        weight = "bold" if i == 2 else "normal"
        color = "#B24A00" if i == 2 else "#222222"
        ax.text(
            x[i] - w2 / 2, rag_p50[i] + 35, lbl,
            ha="center", va="bottom", fontsize=7.8, fontweight=weight, color=color
        )
        ax.text(
            x[i] + w2 / 2, rag_p95[i] + 35, f"{rag_p95[i]:.0f}",
            ha="center", va="bottom", fontsize=7.5, color="#444444"
        )

    rag_legend = [
        Patch(facecolor="#8C969E", edgecolor="black", linewidth=0.6, label="p50 Latency"),
        Patch(facecolor="#8C969E", edgecolor="black", linewidth=0.6, alpha=0.55, hatch="..", label="p95 Latency"),
    ]
    ax.legend(handles=rag_legend, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

    # --- PANEL C: GNN 2-Hop Neighborhood Sampling ---
    ax = axes[2]
    ax.bar(x, gnn_io, width, color=COLORS, edgecolor="black", linewidth=0.6)
    ax.bar(
        x, gnn_comp, width, bottom=gnn_io,
        color="#2B2D42", edgecolor="black", linewidth=0.6, hatch="//"
    )
    ax.set_title("(c) GNN 2-Hop Sampling (M ~ 195)")
    ax.set_ylabel("Wall-Clock Time (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(BACKENDS)
    ax.set_ylim(0, 50)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    annotate_speedups(ax, gnn_tot, y_offset=0.9)
    ax.legend(handles=legend_elems, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

    plt.tight_layout(pad=1.1, w_pad=1.6)
    plt.savefig("ml_case_studies_e2e.pdf", bbox_inches="tight")
    plt.savefig("ml_case_studies_e2e.png", dpi=300, bbox_inches="tight")
    print("Zapisano wykresy: ml_case_studies_e2e.pdf oraz ml_case_studies_e2e.png")


if __name__ == "__main__":
    main()