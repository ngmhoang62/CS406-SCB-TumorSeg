"""Generate error-analysis figures (fig7 & fig8) at 300 DPI from test metrics."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_paired_test(model_name: str) -> pd.DataFrame:
    raw = pd.read_csv(PROJECT_ROOT / f"outputs/baseline/{model_name}_IP3/test/metrics.csv")
    pp = pd.read_csv(PROJECT_ROOT / f"outputs/baseline/{model_name}_IP3/test_postprocessed/metrics.csv")
    df = raw.merge(pp, on=["patient_id", "dataset", "gt_volume_mm3", "size_group"], suffixes=("_raw", "_pp"))
    df["delta_dice"] = df["dice_pp"] - df["dice_raw"]
    return df


def plot_fig7_scatter(out_path: Path):
    m2 = load_paired_test("M2")
    m1 = load_paired_test("M1")

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), dpi=300, sharex=True, sharey=True)

    panels = [
        ("A. M2 (Attention U-Net 3D) — Test (n = 300)", m2, {
            "DUKE_470": (-0.16, -0.18, "DUKE_470\n(0.37→0.80)"),
            "DUKE_055": (0.04, -0.16, "DUKE_055\n(0.47→0.87)"),
            "ISPY2_427321": (-0.36, 0.02, "ISPY2_427321\n(0.96)"),
            "DUKE_718": (0.05, 0.08, "DUKE_718\n(0.53→0.00)"),
            "ISPY2_877463": (-0.22, 0.14, "ISPY2_877463\n(0.49→0.00)"),
            "DUKE_615": (0.04, 0.22, "DUKE_615 (small)\n(0.49→0.00)"),
        }),
        ("B. M1 (nnU-Net v2 3D) — Test (n = 300)", m1, {
            "DUKE_470": (-0.22, -0.16, "DUKE_470\n(0.49→0.76)"),
            "ISPY2_427321": (-0.36, 0.02, "ISPY2_427321\n(0.96)"),
            "DUKE_116": (0.05, 0.09, "DUKE_116\n(0.56→0.00)"),
            "DUKE_687": (-0.20, 0.18, "DUKE_687 (small)\n(0.54→0.00)"),
        }),
    ]

    for ax, (title, df, annots) in zip(axes, panels):
        ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1.2, zorder=1, label="y = x (Không đổi)")
        ax.axhspan(-0.03, 0.03, color="#fde8e8", alpha=0.45, zorder=0)

        groups = [
            ("DUKE", "small", "#d62728", "^", "DUKE — Small (≤ Q25)"),
            ("DUKE", "other", "#ff7f0e", "o", "DUKE — Other (> Q25)"),
            ("OTHER", "small", "#1f77b4", "^", "ISPY1/2/NACT — Small"),
            ("OTHER", "other", "#2ca02c", "o", "ISPY1/2/NACT — Other"),
        ]
        for coh, sz, color, marker, label in groups:
            sub = df[(df["dataset"] == "DUKE") & (df["size_group"] == sz)] if coh == "DUKE" else df[(df["dataset"] != "DUKE") & (df["size_group"] == sz)]
            ax.scatter(
                sub["dice_raw"], sub["dice_pp"],
                c=color, marker=marker, s=38, alpha=0.78, edgecolors="white", linewidths=0.4,
                label=f"{label} (n={len(sub)})", zorder=3,
            )

        n_improved = int((df["delta_dice"] > 0.01).sum())
        n_killed = int(((df["dice_pp"] == 0) & (df["dice_raw"] > 0)).sum())
        ax.text(
            0.03, 0.96,
            f"Cải thiện (Δ > +0.01): {n_improved} ca\nTụt về Dice = 0: {n_killed} ca",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=9, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )

        for pid, (dx, dy, text) in annots.items():
            row = df[df["patient_id"] == pid]
            if row.empty:
                continue
            x0, y0 = float(row["dice_raw"].iloc[0]), float(row["dice_pp"].iloc[0])
            ax.annotate(
                text, xy=(x0, y0), xytext=(np.clip(x0 + dx, 0.02, 0.78), np.clip(y0 + dy, 0.03, 0.92)),
                fontsize=8, fontweight="bold", color="#222222",
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
                zorder=5,
            )

        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Raw (PP0) Dice")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.04, 1.03)
        ax.grid(True, linestyle=":", alpha=0.45)

    axes[0].set_ylabel("+PP3 Post-processed Dice")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Tác động Hai mặt của Hậu xử lý PP3 trên Tập Test (300 ca): Cứu điểm Nhiễu xa vs Mất u nhỏ", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig8_dice0(out_path: Path):
    models = ["M1", "M2", "M3"]
    names = ["M1\n(nnU-Net)", "M2\n(Attn U-Net)", "M3\n(Swin UNETR)"]
    raw_zero, pp_zero = [], []
    m2_zero_df = None
    clinical = pd.read_excel(PROJECT_ROOT / "data/raw/clinical_and_imaging_info.xlsx")[["patient_id", "bilateral_mri"]]

    for m in models:
        df = load_paired_test(m)
        raw_zero.append(int((df["dice_raw"] == 0).sum()))
        pp_zero.append(int((df["dice_pp"] == 0).sum()))
        if m == "M2":
            m2_zero_df = df[df["dice_pp"] == 0].merge(clinical, on="patient_id", how="left")

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Panel A: Raw vs +PP3 Dice==0 counts across M1, M2, M3
    x = np.arange(len(models))
    w = 0.35
    b1 = ax1.bar(x - w / 2, raw_zero, w, label="Raw (PP0)", color="#4c72b0")
    b2 = ax1.bar(x + w / 2, pp_zero, w, label="+PP3 (id=8)", color="#dd5143")
    for bars in (b1, b2):
        for bar in bars:
            h = int(bar.get_height())
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h}", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylabel("Số ca có Dice = 0 (trên 300 ca Test)")
    ax1.set_ylim(0, max(pp_zero) + 8)
    ax1.set_title("A. Gia tăng số ca Dice = 0 sau PP3 ở cả 3 Backbone", fontweight="bold", pad=8)
    ax1.legend(frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: Breakdown of M2+PP3's 27 Dice==0 cases
    n_tot = len(m2_zero_df)
    duke_small = int(((m2_zero_df["dataset"] == "DUKE") & (m2_zero_df["size_group"] == "small")).sum())
    duke_other = int(((m2_zero_df["dataset"] == "DUKE") & (m2_zero_df["size_group"] == "other")).sum())
    ispy2_small = int(((m2_zero_df["dataset"] == "ISPY2") & (m2_zero_df["size_group"] == "small")).sum())
    ispy2_other = int(((m2_zero_df["dataset"] == "ISPY2") & (m2_zero_df["size_group"] == "other")).sum())
    ispy1_n = int((m2_zero_df["dataset"] == "ISPY1").sum())
    nact_n = int((m2_zero_df["dataset"] == "NACT").sum())
    bilat_n = int((m2_zero_df["bilateral_mri"] == 1).sum())
    small_tot = int((m2_zero_df["size_group"] == "small").sum())
    duke_tot = int((m2_zero_df["dataset"] == "DUKE").sum())

    categories = [
        "DUKE (Toàn bộ 2 vú)",
        "ISPY2",
        "ISPY1",
        "NACT",
    ]
    small_vals = np.array([duke_small, ispy2_small, int(((m2_zero_df["dataset"] == "ISPY1") & (m2_zero_df["size_group"] == "small")).sum()), int(((m2_zero_df["dataset"] == "NACT") & (m2_zero_df["size_group"] == "small")).sum())])
    other_vals = np.array([duke_other, ispy2_other, int(((m2_zero_df["dataset"] == "ISPY1") & (m2_zero_df["size_group"] == "other")).sum()), int(((m2_zero_df["dataset"] == "NACT") & (m2_zero_df["size_group"] == "other")).sum())])

    y_pos = np.arange(len(categories))
    ax2.barh(y_pos, small_vals, color="#d62728", label=f"U nhỏ (Small ≤ Q25: {small_tot}/{n_tot} = {100*small_tot/n_tot:.1f}%)")
    ax2.barh(y_pos, other_vals, left=small_vals, color="#ff9896", label=f"U vừa/lớn (Other: {n_tot - small_tot}/{n_tot} = {100*(n_tot-small_tot)/n_tot:.1f}%)")
    for idx in range(len(categories)):
        tot = int(small_vals[idx] + other_vals[idx])
        ax2.text(tot + 0.4, y_pos[idx], f"{tot} ({100*tot/n_tot:.1f}%)", va="center", fontweight="bold", fontsize=9.5)
        if small_vals[idx] >= 3:
            ax2.text(small_vals[idx] / 2, y_pos[idx], f"{small_vals[idx]}", va="center", ha="center", color="white", fontweight="bold", fontsize=9)
        if other_vals[idx] >= 3:
            ax2.text(small_vals[idx] + other_vals[idx] / 2, y_pos[idx], f"{other_vals[idx]}", va="center", ha="center", color="#333333", fontweight="bold", fontsize=9)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(categories)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(small_vals + other_vals) + 6)
    ax2.set_xlabel("Số ca thất bại (Dice = 0)")
    ax2.set_title(f"B. Phân rã {n_tot} ca Dice = 0 của M2 + PP3 theo Cohort & Kích thước", fontweight="bold", pad=8)
    ax2.legend(loc="lower right", frameon=True, fontsize=9)
    ax2.text(
        0.97, 0.48,
        f"Tập trung cực độ vào:\n• Ảnh 2 vú (Bilateral): {bilat_n}/{n_tot} ({100*bilat_n/n_tot:.1f}%)\n• Cohort DUKE: {duke_tot}/{n_tot} ({100*duke_tot/n_tot:.1f}%)\n• U nhỏ (Small): {small_tot}/{n_tot} ({100*small_tot/n_tot:.1f}%)",
        transform=ax2.transAxes, ha="right", va="center", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff8e1", edgecolor="#e0b86b"),
    )
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    fig.suptitle("Phân tích Lỗi Thất bại (Failure Mode): Khi PP3 Loại nhầm U thật ở Ảnh 2 vú & U nhỏ", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig7_scatter(PROJECT_ROOT / "outputs/figures/fig7_pp3_scatter_raw_vs_pp3.png")
    plot_fig8_dice0(PROJECT_ROOT / "outputs/figures/fig8_dice0_failure_breakdown.png")
    print("Generated fig7 and fig8 successfully.")
