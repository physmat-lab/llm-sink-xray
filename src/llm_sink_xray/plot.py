"""Dark-mode two-panel visual diagnostic card for Attention Sink dual towers."""

from __future__ import annotations

from pathlib import Path

from llm_sink_xray.probe import XRayReport


def render_xray_chart(report: XRayReport, out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg = "#0b0f17"
    panel = "#111827"
    grid_col = "#1f2937"
    text_col = "#e5e7eb"
    muted = "#9ca3af"
    cyan = "#22d3ee"
    rose = "#fb7185"
    amber = "#f59e0b"

    xs = [s.layer for s in report.layers]
    t0_ffn = [s.tok0_ffn_norm for s in report.layers]
    t1_ffn = [s.tok1_ffn_norm for s in report.layers]
    t0_rel = [s.tok0_rel_ratio for s in report.layers]
    t1_rel = [s.tok1_rel_ratio for s in report.layers]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), dpi=160, sharex=True)
    fig.patch.set_facecolor(bg)

    for ax in (ax1, ax2):
        ax.set_facecolor(panel)
        ax.grid(True, axis="y", color=grid_col, lw=0.8, alpha=0.85)
        ax.tick_params(colors=muted, labelsize=9.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    bar_colors = [
        rose if (i == report.spike_layer or i == report.cancel_layer) else cyan
        for i in xs
    ]
    ax1.bar(xs, t0_ffn, color=bar_colors, width=0.68, alpha=0.92, label="Token #0 FFN Output Norm")
    ax1.plot(xs, t1_ffn, color=amber, lw=2.0, marker="o", ms=3.5, label="Token #1 FFN Output Norm (Cliff Drop)")
    ax1.set_ylabel("Raw ||FFN||", color=text_col, fontsize=10.5)
    ax1.set_title(
        f"LLM Attention Sink Dual-Tower X-Ray · {report.model_name}",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax1.annotate(
        f"L{report.spike_layer} Build-Sink\n||{report.spike_ffn_norm:.0f}||",
        xy=(report.spike_layer, report.spike_ffn_norm),
        xytext=(report.spike_layer + 2.2, report.spike_ffn_norm * 0.88),
        color=rose,
        fontsize=9.2,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": rose, "lw": 1.2},
    )
    ax1.annotate(
        f"L{report.cancel_layer} Cancel-Spike\n||{report.cancel_ffn_norm:.0f}||",
        xy=(report.cancel_layer, report.cancel_ffn_norm),
        xytext=(max(0, report.cancel_layer - 6.8), report.cancel_ffn_norm * 0.68),
        color=rose,
        fontsize=9.2,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": rose, "lw": 1.2},
    )
    leg1 = ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.46, 0.98),
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor=text_col,
        fontsize=8.8,
    )
    leg1.get_frame().set_alpha(0.92)

    rel_colors = [rose if i == report.cancel_layer else "#38bdf8" for i in xs]
    ax2.bar(xs, t0_rel, color=rel_colors, width=0.68, alpha=0.92, label="Token #0 Relative Ratio (||FFN|| / ||Residual||)")
    ax2.plot(xs, t1_rel, color=amber, lw=1.8, ls="--", label="Token #1 Relative Ratio")
    ax2.set_ylabel("||FFN|| / ||Resid||", color=text_col, fontsize=10.5)
    ax2.set_xlabel("Transformer Layer Index", color=text_col, fontsize=10.5, labelpad=6)
    ax2.annotate(
        f"Proof of Exact Cancellation:\nL{report.spike_layer} ~ 1.0x vs L{report.cancel_layer} = {report.cancel_rel_ratio:.1f}x",
        xy=(report.cancel_layer, report.cancel_rel_ratio),
        xytext=(max(0, report.cancel_layer - 15.5), report.cancel_rel_ratio * 0.72),
        color="#fde68a",
        fontsize=9.2,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#fde68a", "lw": 1.2},
    )
    leg2 = ax2.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor=text_col, fontsize=8.8)
    leg2.get_frame().set_alpha(0.92)

    fig.text(
        0.985,
        0.012,
        "SiliconProbe Lab · llm-sink-xray (MIT)",
        ha="right",
        color="#64748b",
        fontsize=8.5,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(out_path, facecolor=bg, dpi=160)
    plt.close(fig)
    return out_path
