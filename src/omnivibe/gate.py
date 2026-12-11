"""Pre-diagnostic signal quality gate (SNR >= 12 dB, flatline, NaN/Inf, clipping).

Implements deterministic execution-boundary verification for raw accelerometer
waveforms prior to DSP feature extraction and machine learning inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class QualityStatus(str, Enum):
    """Categorical outcome of the signal quality gate."""

    PASS = "PASS"
    SENSOR_FAULT = "SENSOR_FAULT"
    FLATLINE = "FLATLINE"
    CLIPPING = "CLIPPING"
    LOW_SNR = "LOW_SNR"


@dataclass(frozen=True)
class QualityResult:
    """Immutable result returned by :class:`SignalQualityGate`.

    Attributes:
        passed: ``True`` when the waveform satisfies all integrity and SNR checks.
        status: Categorical quality status (:class:`QualityStatus`).
        snr_db: Estimated signal-to-noise ratio in decibels (dB).
        reason: Human-readable explanation of pass/rejection decision.
        recommendation: Actionable field check when rejected (or nominal note).
        metrics: Deterministic boundary telemetry (std, peak, non_finite_ratio, clip_ratio).
    """

    passed: bool
    status: QualityStatus
    snr_db: float
    reason: str
    recommendation: str
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "status": self.status.value,
            "snr_db": round(self.snr_db, 2),
            "reason": self.reason,
            "recommendation": self.recommendation,
            "metrics": {k: round(float(v), 6) for k, v in self.metrics.items()},
        }


def estimate_spectral_snr_db(signal: NDArray[np.float64], fs: float) -> float:
    """Estimate waveform SNR (dB) using robust exponential median noise-floor estimation.

    For a Hann-windowed one-sided power spectrum of white Gaussian noise, bin
    powers follow an exponential distribution whose median equals ``mean * ln(2)``.
    Dividing the median non-DC bin power by ``ln(2)`` yields an unbiased broadband
    noise floor estimate even when narrowband rotational/bearing tones are present.

    Args:
        signal: 1D finite acceleration array (in g).
        fs: Sampling frequency in Hz (must be > 0).

    Returns:
        Estimated SNR in dB, clamped to ``[-10.0, 60.0]``.
    """
    if fs <= 0.0 or not math.isfinite(fs):
        raise ValueError(f"Sampling frequency fs must be positive and finite, got {fs!r}.")

    arr = np.asarray(signal, dtype=np.float64).ravel()
    n = arr.size
    if n < 16:
        return -10.0

    ac = arr - float(np.mean(arr))
    if float(np.std(ac)) < 1e-12:
        return -10.0

    window = np.hanning(n)
    spectrum = np.fft.rfft(ac * window)
    power = np.abs(spectrum[1:]) ** 2  # exclude DC bin
    if power.size < 4:
        return -10.0

    total_power = float(np.sum(power))
    if total_power <= 1e-24 or not math.isfinite(total_power):
        return -10.0

    median_power = float(np.median(power))
    noise_power_per_bin = median_power / math.log(2.0)
    est_noise_power = noise_power_per_bin * power.size

    if est_noise_power <= 1e-24:
        return 60.0

    signal_power = max(total_power - est_noise_power, 0.0)
    if signal_power <= 1e-24:
        return -10.0

    snr_db = 10.0 * math.log10(signal_power / est_noise_power)
    return float(np.clip(snr_db, -10.0, 60.0))


class SignalQualityGate:
    """Deterministic pre-diagnostic quality gate for vibration waveforms.

    Blocks corrupted or unreliably noisy acquisitions before DSP/ML analysis:
    1. Length & non-finite (NaN / Inf) integrity check.
    2. Flatline / sensor disconnect check (``std < flatline_std_threshold``).
    3. ADC clipping / saturation check (``|x| >= clip_limit``).
    4. Spectral SNR threshold check (default ``snr_threshold_db = 12.0`` dB).

    Args:
        snr_threshold_db: Minimum required SNR in dB (default ``12.0``).
        min_samples: Minimum waveform length required for FFT analysis (default ``64``).
        flatline_std_threshold: Minimum AC standard deviation in g (default ``1e-5``).
        clip_limit: Full-scale ADC saturation threshold in g (default ``3.95`` for +/-4g).
        max_clip_ratio: Maximum allowable fraction of clipped samples (default ``0.02``).
        max_non_finite_ratio: Maximum allowable fraction of NaN/Inf samples (default ``0.0``).
    """

    def __init__(
        self,
        snr_threshold_db: float = 12.0,
        min_samples: int = 64,
        flatline_std_threshold: float = 1e-5,
        clip_limit: float | None = 3.95,
        max_clip_ratio: float = 0.02,
        max_non_finite_ratio: float = 0.0,
    ) -> None:
        if not math.isfinite(snr_threshold_db):
            raise ValueError("snr_threshold_db must be finite.")
        if min_samples < 16:
            raise ValueError("min_samples must be at least 16.")
        if flatline_std_threshold <= 0.0:
            raise ValueError("flatline_std_threshold must be positive.")
        if clip_limit is not None and clip_limit <= 0.0:
            raise ValueError("clip_limit must be positive when specified.")
        if not (0.0 <= max_clip_ratio <= 1.0):
            raise ValueError("max_clip_ratio must be in [0.0, 1.0].")
        if not (0.0 <= max_non_finite_ratio <= 1.0):
            raise ValueError("max_non_finite_ratio must be in [0.0, 1.0].")

        self.snr_threshold_db = float(snr_threshold_db)
        self.min_samples = int(min_samples)
        self.flatline_std_threshold = float(flatline_std_threshold)
        self.clip_limit = float(clip_limit) if clip_limit is not None else None
        self.max_clip_ratio = float(max_clip_ratio)
        self.max_non_finite_ratio = float(max_non_finite_ratio)

    def evaluate(self, signal: ArrayLike, fs: float = 500.0) -> QualityResult:
        """Evaluate raw vibration waveform against all quality gate criteria.

        Args:
            signal: 1D acceleration waveform (in g).
            fs: Sampling rate in Hz (default ``500.0``).

        Returns:
            :class:`QualityResult` detailing pass/fail status and diagnostic telemetry.
        """
        if fs <= 0.0 or not math.isfinite(fs):
            raise ValueError(f"Sampling frequency fs must be positive and finite, got {fs!r}.")

        arr = np.asarray(signal, dtype=np.float64).ravel()
        n = arr.size
        if n < self.min_samples:
            return QualityResult(
                passed=False,
                status=QualityStatus.SENSOR_FAULT,
                snr_db=-10.0,
                reason=f"Insufficient samples: got {n}, minimum required is {self.min_samples}.",
                recommendation="Verify DAQ buffer acquisition window and sensor serial link.",
                metrics={"n_samples": float(n), "non_finite_ratio": 0.0},
            )

        finite_mask = np.isfinite(arr)
        n_finite = int(np.count_nonzero(finite_mask))
        non_finite_ratio = 1.0 - (n_finite / n)

        if n_finite == 0 or non_finite_ratio > self.max_non_finite_ratio:
            return QualityResult(
                passed=False,
                status=QualityStatus.SENSOR_FAULT,
                snr_db=-10.0,
                reason=(
                    f"Non-finite values detected (NaN/Inf ratio={non_finite_ratio * 100:.2f}% "
                    f"> {self.max_non_finite_ratio * 100:.2f}%)."
                ),
                recommendation="Inspect ADC/I2C bus framing, cable shielding, and sensor power rail.",
                metrics={
                    "n_samples": float(n),
                    "non_finite_ratio": non_finite_ratio,
                },
            )

        clean = arr[finite_mask]
        ac = clean - float(np.mean(clean))
        sig_std = float(np.std(ac))
        sig_max_abs = float(np.max(np.abs(clean)))
        ac_max_abs = float(np.max(np.abs(ac)))

        if sig_std < self.flatline_std_threshold or ac_max_abs < 1e-6:
            return QualityResult(
                passed=False,
                status=QualityStatus.FLATLINE,
                snr_db=-10.0,
                reason=(
                    f"Flatline / sensor disconnect detected (AC std={sig_std:.2e} g "
                    f"< {self.flatline_std_threshold:.2e} g)."
                ),
                recommendation="Check accelerometer cable continuity, IEPE/5V bias, and mounting contact.",
                metrics={
                    "n_samples": float(n),
                    "std_g": sig_std,
                    "peak_abs_g": sig_max_abs,
                    "non_finite_ratio": non_finite_ratio,
                    "clip_ratio": 0.0,
                },
            )

        clip_ratio = 0.0
        if self.clip_limit is not None:
            clip_ratio = float(np.mean(np.abs(clean) >= self.clip_limit))
            if clip_ratio > self.max_clip_ratio:
                return QualityResult(
                    passed=False,
                    status=QualityStatus.CLIPPING,
                    snr_db=estimate_spectral_snr_db(clean, fs),
                    reason=(
                        f"ADC saturation/clipping detected ({clip_ratio * 100:.1f}% of samples "
                        f">= {self.clip_limit:.2f} g)."
                    ),
                    recommendation="Increase accelerometer full-scale range (e.g., +/-8g or +/-16g) and inspect mechanical shock.",
                    metrics={
                        "n_samples": float(n),
                        "std_g": sig_std,
                        "peak_abs_g": sig_max_abs,
                        "non_finite_ratio": non_finite_ratio,
                        "clip_ratio": clip_ratio,
                    },
                )

        snr_db = estimate_spectral_snr_db(clean, fs)
        metrics = {
            "n_samples": float(n),
            "std_g": sig_std,
            "peak_abs_g": sig_max_abs,
            "non_finite_ratio": non_finite_ratio,
            "clip_ratio": clip_ratio,
            "snr_db": snr_db,
        }

        if snr_db < self.snr_threshold_db:
            return QualityResult(
                passed=False,
                status=QualityStatus.LOW_SNR,
                snr_db=snr_db,
                reason=(
                    f"Signal-to-noise ratio below gate threshold "
                    f"(SNR={snr_db:.2f} dB < {self.snr_threshold_db:.2f} dB)."
                ),
                recommendation="Re-seat magnetic/stud sensor mount, isolate ambient impact noise, and re-acquire.",
                metrics=metrics,
            )

        return QualityResult(
            passed=True,
            status=QualityStatus.PASS,
            snr_db=snr_db,
            reason=f"Signal quality verified (SNR={snr_db:.2f} dB >= {self.snr_threshold_db:.2f} dB).",
            recommendation="Proceed with DSP spectral analysis and AI anomaly inference.",
            metrics=metrics,
        )
