"""Unit tests for deterministic DSP engine and ISO 20816-3 evaluator."""

from __future__ import annotations

import numpy as np
import pytest

from omnivibe import (
    FEATURE_NAMES_26D,
    SKF_6205,
    FoundationType,
    ISO20816Evaluator,
    ISOZone,
    MachineGroup,
    VibrationSimulator,
    analyze_signal,
    compute_bearing_fault_frequencies,
    compute_fft_spectrum,
    extract_features_26d,
)


def test_fft_detects_exact_normal_and_fault_peaks() -> None:
    sim = VibrationSimulator(fs=500.0, duration_s=2.0, rpm=1800.0, seed=42)

    norm_spec = compute_fft_spectrum(sim.generate_normal().signal_g, fs=500.0)
    assert abs(norm_spec.peak_freq_hz - 30.0) <= 1.0

    fault_spec = compute_fft_spectrum(sim.generate_outer_race_fault(fault_freq_hz=120.0).signal_g, fs=500.0)
    assert abs(fault_spec.peak_freq_hz - 120.0) <= 1.5


def test_26d_features_and_physical_invariants() -> None:
    sim = VibrationSimulator(fs=500.0, duration_s=2.0, rpm=1800.0, seed=42)
    norm_res = analyze_signal(sim.generate_normal().signal_g, fs=500.0, rpm=1800.0)
    fault_res = analyze_signal(sim.generate_outer_race_fault().signal_g, fs=500.0, rpm=1800.0)

    assert len(FEATURE_NAMES_26D) == 26
    assert norm_res.features_26d.shape == (26,)
    assert np.all(np.isfinite(norm_res.features_26d))
    assert norm_res.rms_g > 0.0
    assert norm_res.crest_factor >= 1.0
    assert norm_res.velocity_rms_mm_s >= 0.0

    # Fault waveform must exhibit higher RMS, velocity, and impulsiveness than normal
    assert fault_res.rms_g > norm_res.rms_g * 3.0
    assert fault_res.velocity_rms_mm_s > norm_res.velocity_rms_mm_s * 2.0
    assert fault_res.kurtosis > norm_res.kurtosis

    # Characteristic SKF 6205 bearing fault frequencies at 1800 RPM (30 Hz)
    ff = compute_bearing_fault_frequencies(1800.0, SKF_6205)
    assert 105.0 <= ff["BPFO"] <= 110.0
    assert 160.0 <= ff["BPFI"] <= 165.0
    assert extract_features_26d(sim.generate_normal().signal_g, fs=500.0).shape == (26,)


@pytest.mark.parametrize(
    ("group", "foundation", "vel", "expected_zone"),
    [
        (MachineGroup.GROUP_2, FoundationType.RIGID, 0.8, ISOZone.A),
        (MachineGroup.GROUP_2, FoundationType.RIGID, 2.0, ISOZone.B),
        (MachineGroup.GROUP_2, FoundationType.RIGID, 3.5, ISOZone.C),
        (MachineGroup.GROUP_2, FoundationType.RIGID, 5.2, ISOZone.D),
        (MachineGroup.GROUP_2, FoundationType.FLEXIBLE, 2.0, ISOZone.A),
        (MachineGroup.GROUP_1, FoundationType.FLEXIBLE, 3.0, ISOZone.A),
        (MachineGroup.GROUP_1, FoundationType.FLEXIBLE, 12.0, ISOZone.D),
    ],
)
def test_iso20816_zone_boundaries(
    group: MachineGroup,
    foundation: FoundationType,
    vel: float,
    expected_zone: ISOZone,
) -> None:
    evaluator = ISO20816Evaluator(group=group, foundation=foundation)
    ev = evaluator.evaluate(vel)
    assert ev.zone == expected_zone
    assert f"Zone {expected_zone.value}" in ev.standard_ref


def test_iso20816_rejects_negative_velocity() -> None:
    evaluator = ISO20816Evaluator()
    with pytest.raises(ValueError, match="non-negative"):
        evaluator.evaluate(-0.1)
