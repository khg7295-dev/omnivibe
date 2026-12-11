"""Deterministic synthetic vibration signal generator for offline verification.

Enables immediate out-of-the-box validation after ``pip install -e .`` without
external DAQ hardware (Arduino/IEPE) or proprietary ``.mat`` files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SimulatedSignal:
    """Generated synthetic accelerometer waveform with ground-truth provenance."""

    scenario: str
    fs: float
    rpm: float
    duration_s: float
    time_s: NDArray[np.float64]
    signal_g: NDArray[np.float64]
    description: str


class VibrationSimulator:
    """Seeded physics-based vibration waveform synthesizer.

    Args:
        fs: Sampling frequency in Hz (default ``500.0``).
        duration_s: Acquisition window length in seconds (default ``2.0``).
        rpm: Shaft rotational speed in RPM (default ``1800.0``, i.e. 30.0 Hz).
        seed: Deterministic RNG seed (default ``42``).
    """

    def __init__(
        self,
        fs: float = 500.0,
        duration_s: float = 2.0,
        rpm: float = 1800.0,
        seed: int = 42,
    ) -> None:
        if fs <= 0.0 or duration_s <= 0.0 or rpm <= 0.0:
            raise ValueError("fs, duration_s, and rpm must all be strictly positive.")
        self.fs = float(fs)
        self.duration_s = float(duration_s)
        self.rpm = float(rpm)
        self.seed = int(seed)

    def _time_axis(self) -> NDArray[np.float64]:
        n = int(round(self.fs * self.duration_s))
        return np.arange(n, dtype=np.float64) / self.fs

    def generate_normal(self, seed: int | None = None) -> SimulatedSignal:
        """Healthy 30 Hz (1X) operation in ISO 20816-3 Zone A with high SNR (>20 dB)."""
        rng = np.random.default_rng(self.seed if seed is None else seed)
        t = self._time_axis()
        f_1x = self.rpm / 60.0
        phase = rng.uniform(0.0, 2.0 * math.pi)
        sig = (
            0.020 * np.sin(2.0 * math.pi * f_1x * t + phase)
            + 0.004 * np.sin(2.0 * math.pi * (2.0 * f_1x) * t + 0.3)
            + rng.normal(0.0, 0.0008, size=t.size)
        )
        return SimulatedSignal(
            scenario="normal",
            fs=self.fs,
            rpm=self.rpm,
            duration_s=self.duration_s,
            time_s=t,
            signal_g=sig.astype(np.float64),
            description=f"Healthy {f_1x:.1f} Hz (1X) shaft rotation, ISO Zone A (<1.4 mm/s RMS).",
        )

    def generate_outer_race_fault(
        self,
        fault_freq_hz: float = 120.0,
        seed: int | None = None,
    ) -> SimulatedSignal:
        """Outer race bearing fault with periodic impact modulation (ISO Zone C-D).

        Combines 1X shaft rotation with impulsive periodic bursts at ``fault_freq_hz``
        (default ``120.0 Hz``, representing BPFO impact modulation) and elevated kurtosis.
        """
        rng = np.random.default_rng(self.seed if seed is None else seed)
        t = self._time_axis()
        f_1x = self.rpm / 60.0

        # Smooth band-limited bearing spall impact modulation (high kurtosis & clean SNR)
        impact_mod = (0.5 * (1.0 + np.cos(2.0 * math.pi * f_1x * t))) ** 6
        sig = (
            0.030 * np.sin(2.0 * math.pi * f_1x * t)
            + (0.36 + 0.95 * impact_mod) * np.sin(2.0 * math.pi * fault_freq_hz * t)
            + rng.normal(0.0, 0.008, size=t.size)
        )
        return SimulatedSignal(
            scenario="fault",
            fs=self.fs,
            rpm=self.rpm,
            duration_s=self.duration_s,
            time_s=t,
            signal_g=sig.astype(np.float64),
            description=(
                f"Outer-race bearing fault ({fault_freq_hz:.1f} Hz impact modulation, "
                "ISO Zone C-D, elevated kurtosis & crest factor)."
            ),
        )

    def generate_inner_race_fault(
        self,
        bpfi_hz: float = 162.8,
        seed: int | None = None,
    ) -> SimulatedSignal:
        """Inner race bearing fault (BPFI modulated by 1X load-zone sidebands)."""
        rng = np.random.default_rng(self.seed if seed is None else seed)
        t = self._time_axis()
        f_1x = self.rpm / 60.0
        load_zone_mod = 1.0 + 0.65 * np.cos(2.0 * math.pi * f_1x * t)
        period = 1.0 / bpfi_hz
        tau = np.mod(t, period)
        impact_env = np.exp(-tau / (0.12 * period))
        sig = (
            0.030 * np.sin(2.0 * math.pi * f_1x * t)
            + 0.48 * load_zone_mod * np.sin(2.0 * math.pi * bpfi_hz * t)
            + 0.35 * load_zone_mod * impact_env * np.sin(2.0 * math.pi * bpfi_hz * t)
            + rng.normal(0.0, 0.008, size=t.size)
        )
        return SimulatedSignal(
            scenario="inner_race",
            fs=self.fs,
            rpm=self.rpm,
            duration_s=self.duration_s,
            time_s=t,
            signal_g=sig.astype(np.float64),
            description=f"Inner-race bearing fault ({bpfi_hz:.1f} Hz BPFI with {f_1x:.1f} Hz sidebands).",
        )

    def generate_low_snr_noise(self, seed: int | None = None) -> SimulatedSignal:
        """Loose magnetic mount / heavy ambient interference (SNR < 12 dB)."""
        rng = np.random.default_rng(self.seed if seed is None else seed)
        t = self._time_axis()
        f_1x = self.rpm / 60.0
        sig = 0.015 * np.sin(2.0 * math.pi * f_1x * t) + rng.normal(0.0, 0.06, size=t.size)
        return SimulatedSignal(
            scenario="noise",
            fs=self.fs,
            rpm=self.rpm,
            duration_s=self.duration_s,
            time_s=t,
            signal_g=sig.astype(np.float64),
            description="Poor sensor attachment / heavy ambient noise (SNR < 12 dB).",
        )

    def generate_flatline(self) -> SimulatedSignal:
        """Disconnected sensor / flatline zero waveform."""
        t = self._time_axis()
        sig = np.zeros_like(t)
        return SimulatedSignal(
            scenario="flatline",
            fs=self.fs,
            rpm=self.rpm,
            duration_s=self.duration_s,
            time_s=t,
            signal_g=sig,
            description="Sensor disconnect / flatline zero signal.",
        )

    def generate_clipped(self, clip_limit: float = 4.0) -> SimulatedSignal:
        """ADC saturation / clipped impact waveform."""
        t = self._time_axis()
        f_1x = self.rpm / 60.0
        raw = 6.0 * np.sin(2.0 * math.pi * f_1x * t)
        sig = np.clip(raw, -clip_limit, clip_limit)
        return SimulatedSignal(
            scenario="clipped",
            fs=self.fs,
            rpm=self.rpm,
            duration_s=self.duration_s,
            time_s=t,
            signal_g=sig,
            description=f"ADC saturation / clipped signal at +/-{clip_limit:.1f} g.",
        )

    def generate(self, scenario: str = "normal", seed: int | None = None) -> SimulatedSignal:
        """Dispatch generator by scenario name."""
        key = scenario.strip().lower()
        if key == "normal":
            return self.generate_normal(seed=seed)
        if key in ("fault", "outer_race", "bpfo"):
            return self.generate_outer_race_fault(seed=seed)
        if key in ("inner_race", "bpfi"):
            return self.generate_inner_race_fault(seed=seed)
        if key in ("noise", "low_snr"):
            return self.generate_low_snr_noise(seed=seed)
        if key == "flatline":
            return self.generate_flatline()
        if key == "clipped":
            return self.generate_clipped()
        raise ValueError(
            f"Unknown scenario {scenario!r}. Choose from: "
            "'normal', 'fault', 'inner_race', 'noise', 'flatline', 'clipped'."
        )
