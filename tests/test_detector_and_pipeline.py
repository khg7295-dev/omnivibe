"""Integration tests for 26D AnomalyDetector, VibrationAnalyzer, CLI, and Zero-API isolation."""

from __future__ import annotations

import json
import sys

import numpy as np

from omnivibe import (
    AnomalyDetector,
    FaultType,
    ISOZone,
    QualityStatus,
    VibrationAnalyzer,
    VibrationSimulator,
    extract_features_26d,
)
from omnivibe.cli import main as cli_main

FORBIDDEN_MODULES = {
    "streamlit",
    "plotly",
    "telegram",
    "langchain",
    "langgraph",
    "openai",
    "google.generativeai",
    "google.genai",
    "dotenv",
    "chromadb",
}


def test_conformal_detector_normal_vs_fault_and_xai_top3() -> None:
    sim = VibrationSimulator(fs=500.0, duration_s=2.0, rpm=1800.0, seed=10)
    X_normal = np.vstack(
        [extract_features_26d(sim.generate_normal(seed=100 + i).signal_g, fs=500.0) for i in range(60)]
    )
    detector = AnomalyDetector(alpha=0.05, random_state=42).fit(X_normal)

    # Check empirical false-alarm rate on 40 unseen normal signals
    X_test_norm = np.vstack(
        [extract_features_26d(sim.generate_normal(seed=500 + i).signal_g, fs=500.0) for i in range(40)]
    )
    false_alarm_rate = float(np.mean(detector.predict(X_test_norm)))
    assert false_alarm_rate <= 0.15  # Finite-sample conformal guarantee around alpha=0.05

    # Fault must be clearly flagged with valid Top-3 XAI contributors
    x_fault = extract_features_26d(sim.generate_outer_race_fault(seed=77).signal_g, fs=500.0)
    res = detector.explain(x_fault, top_k=3)
    assert res.is_anomaly is True
    assert res.anomaly_score > res.conformal_threshold
    assert len(res.top_contributors) == 3
    assert all(c.share_pct > 0.0 for c in res.top_contributors)


def test_end_to_end_analyzer_scenarios() -> None:
    sim = VibrationSimulator(fs=500.0, duration_s=2.0, rpm=1800.0, seed=42)
    analyzer = VibrationAnalyzer(fs=500.0, rpm=1800.0)

    # 1) Normal -> Zone A, NORMAL
    r_norm = analyzer.analyze(sim.generate_normal(seed=999).signal_g)
    assert r_norm.quality.passed is True
    assert r_norm.iso is not None and r_norm.iso.zone == ISOZone.A
    assert r_norm.fault_type == FaultType.NORMAL

    # 2) Outer race fault -> Zone C/D, OUTER_RACE, SKF BOM populated
    r_fault = analyzer.analyze(sim.generate_outer_race_fault(seed=42).signal_g)
    assert r_fault.quality.passed is True
    assert r_fault.iso is not None and r_fault.iso.zone in (ISOZone.C, ISOZone.D)
    assert r_fault.anomaly is not None and r_fault.anomaly.is_anomaly is True
    assert r_fault.fault_type == FaultType.OUTER_RACE
    assert len(r_fault.work_order.items) >= 2
    assert r_fault.work_order.grease_qty_grams > 0.0
    assert len(r_fault.work_order.loto_checklist) >= 2

    # 3) Low SNR noise -> Blocked by gate, NOISE_REJECTED
    r_noise = analyzer.analyze(sim.generate_low_snr_noise(seed=42).signal_g)
    assert r_noise.quality.passed is False
    assert r_noise.quality.status == QualityStatus.LOW_SNR
    assert r_noise.dsp is None
    assert r_noise.fault_type == FaultType.NOISE_REJECTED


def test_cli_demo_fault_and_json_output(capsys) -> None:
    rc = cli_main(["--demo", "fault"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "OmniVibe Core Diagnostics" in out
    assert "OUTER_RACE" in out
    assert "SKF 6205-2RSH" in out

    rc_json = cli_main(["--demo", "normal", "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["fault_type"] == "NORMAL"
    assert payload["iso20816"]["zone"] == "A"


def test_zero_api_zero_web_offline_isolation() -> None:
    """Verify no web dashboard, LLM API, Telegram, or dotenv modules are imported."""
    loaded = set(sys.modules.keys())
    violations = {
        mod for mod in FORBIDDEN_MODULES if any(m == mod or m.startswith(f"{mod}.") for m in loaded)
    }
    assert not violations, f"Forbidden external/web/API modules loaded: {violations}"
