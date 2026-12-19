"""CLI entry point for llm-sink-xray."""

from __future__ import annotations

import argparse
from pathlib import Path

from llm_sink_xray.plot import render_xray_chart
from llm_sink_xray.probe import build_demo_report, run_hf_probe, save_xray_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-sink-xray",
        description="Profile Transformer attention-sink massive activations and residual cancellation.",
    )
    parser.add_argument("--model", help="HuggingFace model ID or local path.")
    parser.add_argument(
        "--prompt",
        default="The capital of France is",
        help="Prompt with at least 2 tokens.",
    )
    parser.add_argument("--demo", action="store_true", help="Use empirical 36-layer reference profile.")
    parser.add_argument("--out", default="out", help="Output directory (default: out).")
    args = parser.parse_args(argv)

    if args.demo or not args.model:
        report = build_demo_report()
    else:
        report = run_hf_probe(args.model, args.prompt)

    out_dir = Path(args.out)
    jp = save_xray_report(report, out_dir)
    cp = render_xray_chart(report, out_dir / "sink_xray_chart.png")
    print(f"[llm-sink-xray] Model: {report.model_name}")
    print(f"[llm-sink-xray] Spike L{report.spike_layer} ({report.spike_ffn_norm}) -> Cancel L{report.cancel_layer} ({report.cancel_rel_ratio}x rel)")
    print(f"[llm-sink-xray] Saved {jp} and {cp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
