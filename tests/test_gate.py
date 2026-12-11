"""Unit tests for the pre-diagnostic SignalQualityGate (SNR >= 12 dB)."""

from __future__ import annotations

import numpy as np
import pytest

from omnivibe import QualityStatus, SignalQualityGate, VibrationSimulator


def test_gate_passes_clean_normal_and_fault_signals() -> None:
    sim = VibrationSimulator(fs=500.0, duration_s=2.0, rpm=1800.0, seed=42)
    gate = SignalQualityGate(snr_threshold_db=12.0)

    res_norm = gate.evaluate(sim.generate_normal().signal_g, fs=500.0)
    assert res_norm.passed is True
    assert res_norm.status == QualityStatus.PASS
    assert res_norm.snr_db >= 12.0

    res_fault = gate.evaluate(sim.generate_outer_race_fault().signal_g, fs=500.0)
    assert res_fault.passed is True
    assert res_fault.status == QualityStatus.PASS
    assert res_fault.snr_db >= 12.0


def test_gate_blocks_low_snr_noise() -> None:
    sim = VibrationSimulator(fs=500.0, duration_s=2.0, rpm=1800.0, seed=42)
    gate = SignalQualityGate(snr_threshold_db=12.0)

    res = gate.evaluate(sim.generate_low_snr_noise().signal_g, fs=500.0)
    assert res.passed is False
    assert res.status == QualityStatus.LOW_SNR
    assert res.snr_db < 12.0


def test_gate_blocks_flatline_nan_inf_and_clipping() -> None:
    sim = VibrationSimulator(fs=500.0, duration_s=2.0, rpm=1800.0, seed=42)
    gate = SignalQualityGate(snr_threshold_db=12.0, clip_limit=3.95)

    # Flatline
    res_flat = gate.evaluate(sim.generate_flatline().signal_g, fs=500.0)
    assert res_flat.passed is False
    assert res_flat.status == QualityStatus.FLATLINE

    # NaN / Inf
    bad = sim.generate_normal().signal_g.copy()
    bad[10] = np.nan
    bad[20] = np.inf
    res_nan = gate.evaluate(bad, fs=500.0)
    assert res_nan.passed is False
    assert res_nan.status == QualityStatus.SENSOR_FAULT

    # ADC Clipping
    res_clip = gate.evaluate(sim.generate_clipped(clip_limit=4.0).signal_g, fs=500.0)
    assert res_clip.passed is False
    assert res_clip.status == QualityStatus.CLIPPING


def test_gate_rejects_short_signal_and_invalid_fs() -> None:
    gate = SignalQualityGate()
    res_short = gate.evaluate(np.zeros(10), fs=500.0)
    assert res_short.passed is False
    assert res_short.status == QualityStatus.SENSOR_FAULT

    with pytest.raises(ValueError, match="fs"):
        gate.evaluate(np.ones(128), fs=0.0)
