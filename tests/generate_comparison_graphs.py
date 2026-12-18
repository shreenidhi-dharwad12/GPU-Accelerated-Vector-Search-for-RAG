import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "Screenshots"
OUTPUT.mkdir(exist_ok=True)

# Chart appearance
CPU = "#64748b"
V1 = "#2563eb"
V2 = "#76b900"
GOLD = "#d97706"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "figure.facecolor": "white"
})


def save(fig, filename):
    fig.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)
    print("Saved:", filename)


# ==========================================================
# GRAPH 1: CPU VS CUDA RETRIEVAL LATENCY
# ==========================================================

fig, ax = plt.subplots(figsize=(10, 6))

engines = [
    "Sequential CPU",
    "Hybrid CUDA V1",
    "GPU-resident V2"
]

latencies = [154.5182, 5.9930, 4.1192]

bars = ax.bar(
    engines,
    latencies,
    color=[CPU, V1, V2],
    width=0.55
)

ax.bar_label(bars, fmt="%.4f ms", padding=7)

ax.set_title("CPU vs GPU Retrieval Latency")
ax.set_ylabel("Warm-index retrieval latency (ms)")
ax.set_ylim(0, 185)
ax.grid(axis="y", alpha=0.2)

fig.text(
    0.5, 0.01,
    "1,000,000 vectors | 384 dimensions | K=5 | "
    "RTX 4500 Ada | Lower is better",
    ha="center",
    fontsize=10,
    color=CPU
)

fig.tight_layout(rect=[0, 0.04, 1, 1])

save(fig, "13_CPU_vs_CUDA_Retrieval_Latency.png")


# ==========================================================
# GRAPH 2: GPU SCALABILITY
# ==========================================================

fig, ax = plt.subplots(figsize=(10, 6))

datasets = ["1K", "10K", "100K", "1M"]
speedups = [4.00, 17.40, 41.78, 37.51]

ax.plot(
    datasets,
    speedups,
    color=V2,
    linewidth=3,
    marker="o",
    markersize=10
)

ax.fill_between(
    datasets,
    speedups,
    alpha=0.10,
    color=V2
)

for x, y in zip(datasets, speedups):
    ax.annotate(
        f"{y:.2f}x",
        (x, y),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontweight="bold"
    )

ax.axhline(
    1,
    color=CPU,
    linestyle="--",
    label="Sequential CPU baseline"
)

ax.set_title("CUDA V2 Retrieval Scalability")
ax.set_xlabel("Number of vectors")
ax.set_ylabel("Retrieval speedup (x)")
ax.set_ylim(0, 50)
ax.grid(axis="y", alpha=0.2)
ax.legend(loc="upper left")

fig.text(
    0.5, 0.01,
    "Measured warm-index retrieval against sequential CPU | K=5",
    ha="center",
    fontsize=10,
    color=CPU
)

fig.tight_layout(rect=[0, 0.04, 1, 1])

save(fig, "14_CUDA_Scalability_Comparison.png")


# ==========================================================
# GRAPH 3: GPU RESULT TRANSFER EFFICIENCY
# ==========================================================

fig, ax = plt.subplots(figsize=(10, 6))

engines = ["Hybrid CUDA V1", "GPU-resident V2"]
payloads = [4000000, 40]

bars = ax.bar(
    engines,
    payloads,
    color=[V1, V2],
    width=0.5
)

ax.set_yscale("log")
ax.set_ylim(1, 30000000)

ax.bar_label(
    bars,
    labels=["4,000,000 bytes", "40 bytes"],
    padding=8
)

ax.set_title("GPU-to-CPU Result Transfer Efficiency")
ax.set_ylabel("Result payload (bytes, log scale)")
ax.grid(axis="y", alpha=0.2)

ax.text(
    0.5, 0.84,
    "100,000x payload reduction",
    transform=ax.transAxes,
    ha="center",
    fontsize=15,
    color="#4d7c0f",
    fontweight="bold"
)

fig.text(
    0.5, 0.01,
    "1M vectors | K=5 | Result payload reduction, not latency speedup",
    ha="center",
    fontsize=10,
    color=CPU
)

fig.tight_layout(rect=[0, 0.04, 1, 1])

save(fig, "15_GPU_Result_Transfer_Comparison.png")


# ==========================================================
# GRAPH 4: FORMAL RETRIEVAL QUALITY
# ==========================================================

report_path = (
    ROOT / "frontend" / "src" / "retrieval_evaluation.json"
)

with open(report_path, encoding="utf-8") as file:
    report = json.load(file)

k5 = report["summary"]["5"]
k10 = report["summary"]["10"]

labels = [
    "Page Recall",
    "Page Precision",
    "Hit Rate",
    "CPU-GPU\nAgreement"
]

keys = [
    "recall",
    "precision",
    "hit_rate",
    "ranking_agreement"
]

values5 = [k5[key] * 100 for key in keys]
values10 = [k10[key] * 100 for key in keys]

fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(labels))
width = 0.33

bars5 = ax.bar(
    x - width / 2,
    values5,
    width,
    label="Top-5",
    color=V1
)

bars10 = ax.bar(
    x + width / 2,
    values10,
    width,
    label="Top-10",
    color=V2
)

ax.bar_label(bars5, fmt="%.2f%%", padding=5, fontsize=9)
ax.bar_label(bars10, fmt="%.2f%%", padding=5, fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(labels)

ax.set_title("Formal Retrieval Quality Evaluation")
ax.set_ylabel("Measured result (%)")
ax.set_ylim(0, 120)
ax.grid(axis="y", alpha=0.2)

ax.legend(loc="upper center", ncol=2)

fig.text(
    0.5, 0.01,
    "2 PDF documents | 12 questions | 24 retrieval tests | "
    "Reference-page evaluation",
    ha="center",
    fontsize=10,
    color=CPU
)

fig.tight_layout(rect=[0, 0.04, 1, 1])

save(fig, "16_Retrieval_Quality_Comparison.png")


print("\n" + "=" * 55)
print("ALL FOUR COMPARISON GRAPHS GENERATED")
print("=" * 55)
print("Output folder:", OUTPUT)
print("Image resolution: 300 DPI")