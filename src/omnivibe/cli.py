"""Command-line interface for offline OmniVibe vibration diagnostics.

Entry point: ``omnivibe-diag``

Example:
    omnivibe-diag --demo fault
    omnivibe-diag --demo normal --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from omnivibe.analyzer import AnalysisReport, VibrationAnalyzer
from omnivibe.iso20816 import FoundationType, MachineGroup
from omnivibe.simulator import VibrationSimulator


def _format_console_report(report: AnalysisReport, scenario_desc: str | None = None) -> str:
    sep = "=" * 72
    sub = "-" * 72
    lines = [
        sep,
        f"  OmniVibe Core Diagnostics | Asset: {report.asset_id}",
        sep,
    ]
    if scenario_desc:
        lines.append(f"  Input Source  : {scenario_desc}")

    q = report.quality
    lines.extend(
        [
            f"  [1] Quality Gate : {q.status.value} (passed={q.passed}, SNR={q.snr_db:.2f} dB)",
            f"      Detail       : {q.reason}",
        ]
    )

    if report.dsp is not None and report.iso is not None and report.anomaly is not None:
        d = report.dsp
        iso = report.iso
        ai = report.anomaly
        lines.extend(
            [
                sub,
                f"  [2] DSP Engine   : Fs={d.fs:.1f} Hz | RPM={d.rpm:.1f} | N={d.n_samples}",
                f"      Peak Freq    : {d.dominant_freq_hz:.2f} Hz (Amp={d.dominant_amplitude_g:.4f} g)",
                f"      Time KPIs    : RMS={d.rms_g:.4f} g | Crest={d.crest_factor:.2f} | Kurtosis={d.kurtosis:.2f}",
                f"      Velocity RMS : {d.velocity_rms_mm_s:.3f} mm/s",
                f"      Fault Freqs  : BPFO={d.fault_frequencies_hz['BPFO']:.1f} Hz | "
                f"BPFI={d.fault_frequencies_hz['BPFI']:.1f} Hz | BSF={d.fault_frequencies_hz['BSF']:.1f} Hz",
                sub,
                f"  [3] ISO 20816-3  : Zone {iso.zone.value} ({iso.severity}) [{iso.group.value}/{iso.foundation.value}]",
                f"      Reference    : {iso.standard_ref}",
                sub,
                f"  [4] AI & XAI     : Anomaly={ai.is_anomaly} | Score={ai.anomaly_score:.3f} "
                f"(Conformal Thr={ai.conformal_threshold:.3f}, alpha={ai.conformal_alpha:.2f}, p={ai.conformal_p_value:.4f})",
                "      XAI Top-3    :",
            ]
        )
        for rank, c in enumerate(ai.top_contributors, start=1):
            lines.append(
                f"        {rank}. {c.name:<20s} val={c.value:>8.4f} (base={c.baseline_mean:>8.4f}, "
                f"z={c.z_score:>+6.2f}, share={c.share_pct:>5.1f}%)"
            )

    wo = report.work_order
    lines.extend(
        [
            sub,
            f"  [5] Offline BOM  : {report.fault_type.value} | Priority: {wo.priority}",
            f"      Work Order   : {wo.work_order_id} (Est. {wo.estimated_minutes} min)",
            f"      Summary      : {wo.summary}",
            f"      Lubrication  : {wo.grease_spec} ({wo.grease_qty_grams:.1f} g)",
        ]
    )
    if wo.items:
        lines.append("      Parts BOM    :")
        for item in wo.items:
            lines.append(
                f"        - [{item.erp_code}] {item.part_number} ({item.quantity}) - {item.description}"
            )
    lines.append("      LOTO Safety  :")
    for step in wo.loto_checklist:
        lines.append(f"        [ ] {step}")
    lines.append(sep)
    return "\n".join(lines)


def _load_signal_file(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.asarray(np.load(path), dtype=np.float64).ravel()
    if suffix in (".csv", ".txt"):
        data = np.loadtxt(path, delimiter="," if suffix == ".csv" else None, ndmin=1)
        if data.ndim > 1:
            data = data[:, -1]
        return np.asarray(data, dtype=np.float64).ravel()
    raise ValueError(f"Unsupported input format {suffix!r}. Use .npy, .csv, or .txt.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnivibe-diag",
        description="OmniVibe Core — Deterministic Offline Vibration PHM & ISO 20816-3 CLI",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--demo",
        choices=("normal", "fault", "inner_race", "noise", "flatline", "clipped"),
        default="fault",
        help="Run built-in synthetic waveform scenario (default: fault).",
    )
    source.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to local 1D acceleration waveform (.npy, .csv, .txt).",
    )
    parser.add_argument("--fs", type=float, default=500.0, help="Sampling rate in Hz (default: 500.0).")
    parser.add_argument("--rpm", type=float, default=1800.0, help="Shaft speed in RPM (default: 1800.0).")
    parser.add_argument(
        "--group",
        choices=("GROUP_1", "GROUP_2"),
        default="GROUP_2",
        help="ISO 20816-3 machine group (default: GROUP_2).",
    )
    parser.add_argument(
        "--foundation",
        choices=("RIGID", "FLEXIBLE"),
        default="RIGID",
        help="ISO 20816-3 foundation stiffness (default: RIGID).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Conformal Prediction false-alarm upper bound (default: 0.05).",
    )
    parser.add_argument(
        "--asset",
        type=str,
        default="MOTOR-DE-01",
        help="Asset identifier for work order (default: MOTOR-DE-01).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print structured JSON report to stdout.",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Optional output path to export Work Order PDF (requires reportlab).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.input is not None:
        signal = _load_signal_file(args.input)
        scenario_desc = f"File: {args.input}"
    else:
        sim = VibrationSimulator(fs=args.fs, duration_s=2.0, rpm=args.rpm, seed=42)
        sim_sig = sim.generate(args.demo)
        signal = sim_sig.signal_g
        scenario_desc = f"Synthetic [{sim_sig.scenario}] — {sim_sig.description}"

    analyzer = VibrationAnalyzer(
        fs=args.fs,
        rpm=args.rpm,
        group=MachineGroup(args.group),
        foundation=FoundationType(args.foundation),
        conformal_alpha=args.alpha,
        asset_id=args.asset,
    )
    report = analyzer.analyze(signal)

    if args.pdf is not None:
        out_pdf = report.work_order.export_pdf(args.pdf)
        if not args.as_json:
            print(f"[PDF] Work order written to: {out_pdf}")

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(_format_console_report(report, scenario_desc=scenario_desc))

    return 0


if __name__ == "__main__":
    sys.exit(main())
