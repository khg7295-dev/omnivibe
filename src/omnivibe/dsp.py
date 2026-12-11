"""Deterministic vibration digital signal processing (DSP) engine.

Provides:
- Single-sided Hann-windowed FFT with coherent amplitude correction (default 500 Hz).
- Hilbert transform analytic envelope demodulation for bearing impact detection.
- Frequency-domain integration from acceleration (g) to ISO 20816-3 velocity (mm/s RMS).
- Bearing kinematic characteristic fault frequencies (BPFO, BPFI, BSF, FTF).
- 26-dimensional physics-informed feature extraction for unsupervised PHM models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import rfft, rfftfreq
from scipy.signal import hilbert
from scipy.stats import kurtosis, skew

G_TO_MM_S2: float = 9806.65  # Standard gravity in mm/s^2

FEATURE_NAMES_26D: tuple[str, ...] = (
    # Time domain (5)
    "rms_g",
    "peak_g",
    "crest_factor",
    "kurtosis",
    "skewness",
    # Frequency domain (11)
    "fft_peak_1",
    "fft_peak_2",
    "fft_peak_3",
    "fft_peak_4",
    "fft_peak_5",
    "fft_peak_6",
    "fft_peak_7",
    "fft_peak_8",
    "fft_peak_9",
    "fft_peak_10",
    "spectral_entropy",
    # Envelope domain (2)
    "envelope_rms",
    "envelope_kurtosis",
    # Bearing characteristic fault envelope amplitudes (4)
    "bpfo_env_amp",
    "bpfi_env_amp",
    "bsf_env_amp",
    "ftf_env_amp",
    # Bearing characteristic fault envelope ratios (4)
    "bpfo_env_ratio",
    "bpfi_env_ratio",
    "bsf_env_ratio",
    "ftf_env_ratio",
)


@dataclass(frozen=True)
class BearingGeometry:
    """Rolling-element bearing kinematic geometry parameters.

    Attributes:
        designation: Standard bearing designation (e.g., ``"SKF 6205-2RSH"``).
        n_balls: Number of rolling elements (:math:`N_b`).
        ball_diameter_mm: Rolling element diameter (:math:`B_d`, mm).
        pitch_diameter_mm: Pitch circle diameter (:math:`P_d`, mm).
        contact_angle_deg: Contact angle (:math:`\\theta`, degrees).
    """

    designation: str
    n_balls: int
    ball_diameter_mm: float
    pitch_diameter_mm: float
    contact_angle_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.n_balls <= 0:
            raise ValueError("n_balls must be positive.")
        if self.ball_diameter_mm <= 0.0 or self.pitch_diameter_mm <= 0.0:
            raise ValueError("ball_diameter_mm and pitch_diameter_mm must be positive.")
        if self.ball_diameter_mm >= self.pitch_diameter_mm:
            raise ValueError("ball_diameter_mm must be strictly smaller than pitch_diameter_mm.")


SKF_6205 = BearingGeometry(
    designation="SKF 6205-2RSH",
    n_balls=9,
    ball_diameter_mm=7.94,
    pitch_diameter_mm=39.04,
    contact_angle_deg=0.0,
)

SKF_6206 = BearingGeometry(
    designation="SKF 6206-2RS",
    n_balls=9,
    ball_diameter_mm=9.525,
    pitch_diameter_mm=46.0,
    contact_angle_deg=0.0,
)


@dataclass(frozen=True)
class SpectrumResult:
    """Single-sided frequency spectrum output."""

    freqs_hz: NDArray[np.float64]
    amplitudes: NDArray[np.float64]
    peak_freq_hz: float
    peak_amplitude: float


@dataclass(frozen=True)
class DSPResult:
    """Comprehensive deterministic DSP analysis output for a vibration waveform."""

    fs: float
    rpm: float
    n_samples: int
    rms_g: float
    peak_g: float
    crest_factor: float
    kurtosis: float
    skewness: float
    velocity_rms_mm_s: float
    dominant_freq_hz: float
    dominant_amplitude_g: float
    envelope_rms: float
    envelope_kurtosis: float
    fault_frequencies_hz: dict[str, float]
    fault_energies: dict[str, float]
    features_26d: NDArray[np.float64]
    fft_freqs_hz: NDArray[np.float64]
    fft_amplitudes_g: NDArray[np.float64]
    envelope_freqs_hz: NDArray[np.float64]
    envelope_amplitudes: NDArray[np.float64]

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary (excluding raw spectrum arrays)."""
        return {
            "fs_hz": self.fs,
            "rpm": self.rpm,
            "n_samples": self.n_samples,
            "rms_g": round(self.rms_g, 5),
            "peak_g": round(self.peak_g, 5),
            "crest_factor": round(self.crest_factor, 4),
            "kurtosis": round(self.kurtosis, 4),
            "skewness": round(self.skewness, 4),
            "velocity_rms_mm_s": round(self.velocity_rms_mm_s, 4),
            "dominant_freq_hz": round(self.dominant_freq_hz, 2),
            "dominant_amplitude_g": round(self.dominant_amplitude_g, 5),
            "envelope_rms": round(self.envelope_rms, 5),
            "envelope_kurtosis": round(self.envelope_kurtosis, 4),
            "fault_frequencies_hz": {k: round(v, 2) for k, v in self.fault_frequencies_hz.items()},
            "fault_energies": {k: round(v, 6) for k, v in self.fault_energies.items()},
        }


def _validate_signal_and_fs(signal: ArrayLike, fs: float) -> NDArray[np.float64]:
    if fs <= 0.0 or not math.isfinite(fs):
        raise ValueError(f"Sampling frequency fs must be positive and finite, got {fs!r}.")
    arr = np.asarray(signal, dtype=np.float64).ravel()
    if arr.size < 16:
        raise ValueError(f"Signal must contain at least 16 samples, got {arr.size}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Signal contains NaN or Inf values; run SignalQualityGate first.")
    return arr


def compute_bearing_fault_frequencies(
    rpm: float,
    geometry: BearingGeometry = SKF_6205,
) -> dict[str, float]:
    """Compute kinematic bearing characteristic fault frequencies in Hz.

    Args:
        rpm: Shaft rotational speed in revolutions per minute (> 0).
        geometry: Bearing geometric specification (default :data:`SKF_6205`).

    Returns:
        Dictionary with keys ``"1X"``, ``"BPFO"``, ``"BPFI"``, ``"BSF"``, ``"FTF"``.
    """
    if rpm <= 0.0 or not math.isfinite(rpm):
        raise ValueError(f"rpm must be positive and finite, got {rpm!r}.")

    fr = rpm / 60.0
    ratio = (geometry.ball_diameter_mm / geometry.pitch_diameter_mm) * math.cos(
        math.radians(geometry.contact_angle_deg)
    )
    nb = float(geometry.n_balls)
    return {
        "1X": fr,
        "BPFO": 0.5 * nb * fr * (1.0 - ratio),
        "BPFI": 0.5 * nb * fr * (1.0 + ratio),
        "BSF": (geometry.pitch_diameter_mm / (2.0 * geometry.ball_diameter_mm))
        * fr
        * (1.0 - ratio**2),
        "FTF": 0.5 * fr * (1.0 - ratio),
    }


def compute_fft_spectrum(signal: ArrayLike, fs: float = 500.0) -> SpectrumResult:
    """Compute single-sided Hann-windowed FFT amplitude spectrum.

    Removes DC offset prior to windowing and applies coherent gain scaling
    (``2.0 / sum(window)``) so a unit-amplitude sinusoid recovers amplitude ``1.0``.

    Args:
        signal: 1D finite acceleration waveform (in g).
        fs: Sampling frequency in Hz (default ``500.0``).

    Returns:
        :class:`SpectrumResult` with frequencies, amplitudes, and dominant peak.
    """
    arr = _validate_signal_and_fs(signal, fs)
    n = arr.size
    ac = arr - float(np.mean(arr))
    window = np.hanning(n)
    win_sum = float(np.sum(window))
    if win_sum <= 0.0:
        win_sum = float(n)

    raw_fft = np.abs(rfft(ac * window))
    amplitudes = (raw_fft * 2.0) / win_sum
    amplitudes[0] *= 0.5  # DC bin is not doubled
    if n % 2 == 0:
        amplitudes[-1] *= 0.5  # Nyquist bin is not doubled

    freqs = rfftfreq(n, d=1.0 / fs)
    if amplitudes.size > 1:
        peak_rel = int(np.argmax(amplitudes[1:])) + 1
        peak_freq = float(freqs[peak_rel])
        peak_amp = float(amplitudes[peak_rel])
    else:
        peak_freq = 0.0
        peak_amp = 0.0

    return SpectrumResult(
        freqs_hz=freqs,
        amplitudes=amplitudes,
        peak_freq_hz=peak_freq,
        peak_amplitude=peak_amp,
    )


def compute_envelope_spectrum(signal: ArrayLike, fs: float = 500.0) -> tuple[NDArray[np.float64], SpectrumResult]:
    """Compute Hilbert transform analytic envelope and its single-sided FFT spectrum.

    Args:
        signal: 1D finite acceleration waveform (in g).
        fs: Sampling frequency in Hz (default ``500.0``).

    Returns:
        Tuple of ``(envelope_waveform, envelope_spectrum)``.
    """
    arr = _validate_signal_and_fs(signal, fs)
    ac = arr - float(np.mean(arr))
    analytic = hilbert(ac)
    envelope = np.abs(analytic)
    env_spec = compute_fft_spectrum(envelope, fs=fs)
    return envelope, env_spec


def acceleration_to_velocity_rms_mm_s(
    signal_g: ArrayLike,
    fs: float = 500.0,
    f_min_hz: float = 10.0,
    f_max_hz: float = 1000.0,
) -> float:
    """Convert acceleration waveform (g) to ISO 20816-3 broadband velocity RMS (mm/s).

    Performs frequency-domain integration over ``[f_min_hz, min(f_max_hz, fs / 2)]``:
    .. math::
        V(f) = \\frac{A(f) \\cdot 9806.65}{2 \\pi f}, \\quad
        v_{\\text{RMS}} = \\sqrt{\\sum_{f \\in [f_{\\min}, f_{\\max}]} \\frac{|V_{\\text{peak}}(f)|^2}{2}}

    Args:
        signal_g: 1D finite acceleration waveform in g.
        fs: Sampling frequency in Hz (default ``500.0``).
        f_min_hz: Lower ISO integration cutoff in Hz (default ``10.0``).
        f_max_hz: Upper ISO integration cutoff in Hz (default ``1000.0``).

    Returns:
        Broadband velocity RMS in ``mm/s`` (guaranteed non-negative).
    """
    arr = _validate_signal_and_fs(signal_g, fs)
    n = arr.size
    ac = arr - float(np.mean(arr))

    # Parseval-consistent rectangular DFT integration over the ISO 20816-3 band
    freqs = rfftfreq(n, d=1.0 / fs)
    spec = rfft(ac)
    # Single-sided peak amplitude per bin
    amp_g = (np.abs(spec) * 2.0) / n
    amp_g[0] = 0.0
    if n % 2 == 0:
        amp_g[-1] *= 0.5

    upper = min(f_max_hz, fs * 0.5)
    band = (freqs >= max(f_min_hz, 1e-3)) & (freqs <= upper)
    if not np.any(band):
        return 0.0

    vel_peak_mm_s = (amp_g[band] * G_TO_MM_S2) / (2.0 * math.pi * freqs[band])
    # RMS of sum of sinusoids = sqrt(sum(A_peak^2 / 2))
    vel_rms = float(np.sqrt(0.5 * np.sum(vel_peak_mm_s**2)))
    return max(vel_rms, 0.0)


def extract_features_26d(
    signal: ArrayLike,
    fs: float = 500.0,
    rpm: float = 1800.0,
    geometry: BearingGeometry = SKF_6205,
    fault_tol_hz: float = 3.0,
) -> NDArray[np.float64]:
    """Extract the 26-dimensional physics-informed vibration feature vector.

    Feature layout (:data:`FEATURE_NAMES_26D`):
    - Time domain (5): RMS, Peak, Crest Factor, Kurtosis, Skewness.
    - Frequency domain (11): Top-10 FFT amplitudes (descending) + Spectral Entropy.
    - Envelope domain (2): Hilbert Envelope RMS, Envelope Kurtosis.
    - Physical fault amplitudes (4): Envelope FFT peak near BPFO, BPFI, BSF, FTF.
    - Physical fault ratios (4): Normalized fault amplitudes divided by envelope RMS.

    Args:
        signal: 1D finite acceleration waveform (in g).
        fs: Sampling frequency in Hz (default ``500.0``).
        rpm: Shaft rotational speed in RPM (default ``1800.0``).
        geometry: Bearing geometry for characteristic fault frequencies.
        fault_tol_hz: Half-width frequency tolerance around each fault frequency (Hz).

    Returns:
        1D ``np.float64`` array of shape ``(26,)``.
    """
    arr = _validate_signal_and_fs(signal, fs)
    ac = arr - float(np.mean(arr))

    # 1. Time domain (5)
    rms = float(np.sqrt(np.mean(ac**2)))
    peak = float(np.max(np.abs(ac)))
    crest = peak / rms if rms > 1e-12 else 0.0
    kurt = float(kurtosis(ac, fisher=False)) if rms > 1e-12 else 0.0
    sk = float(skew(ac)) if rms > 1e-12 else 0.0

    # 2. Frequency domain (11)
    fft_spec = compute_fft_spectrum(ac, fs=fs)
    amps_no_dc = fft_spec.amplitudes[1:]
    if amps_no_dc.size >= 10:
        top_peaks = np.sort(amps_no_dc)[-10:][::-1]
    else:
        padded = np.zeros(10, dtype=np.float64)
        sorted_a = np.sort(amps_no_dc)[::-1]
        padded[: sorted_a.size] = sorted_a
        top_peaks = padded

    prob = amps_no_dc / (float(np.sum(amps_no_dc)) + 1e-12)
    spec_entropy = -float(np.sum(prob * np.log(prob + 1e-12)))

    # 3. Hilbert envelope domain (2)
    env, env_spec = compute_envelope_spectrum(ac, fs=fs)
    env_rms = float(np.sqrt(np.mean(env**2)))
    env_kurt = float(kurtosis(env, fisher=False)) if env_rms > 1e-12 else 0.0

    # 4. Physical bearing fault envelope amplitudes & ratios (8)
    ff = compute_bearing_fault_frequencies(rpm, geometry=geometry)

    def _band_peak(target_hz: float) -> float:
        if target_hz >= fs * 0.5:
            return 0.0
        mask = np.abs(env_spec.freqs_hz - target_hz) <= fault_tol_hz
        return float(np.max(env_spec.amplitudes[mask])) if np.any(mask) else 0.0

    bpfo_a = _band_peak(ff["BPFO"])
    bpfi_a = _band_peak(ff["BPFI"])
    bsf_a = _band_peak(ff["BSF"])
    ftf_a = _band_peak(ff["FTF"])

    denom = env_rms + 1e-12
    bpfo_r = bpfo_a / denom
    bpfi_r = bpfi_a / denom
    bsf_r = bsf_a / denom
    ftf_r = ftf_a / denom

    vec = np.concatenate(
        [
            np.array([rms, peak, crest, kurt, sk], dtype=np.float64),
            top_peaks.astype(np.float64),
            np.array([spec_entropy], dtype=np.float64),
            np.array([env_rms, env_kurt], dtype=np.float64),
            np.array([bpfo_a, bpfi_a, bsf_a, ftf_a], dtype=np.float64),
            np.array([bpfo_r, bpfi_r, bsf_r, ftf_r], dtype=np.float64),
        ]
    )
    return vec


def analyze_signal(
    signal: ArrayLike,
    fs: float = 500.0,
    rpm: float = 1800.0,
    geometry: BearingGeometry = SKF_6205,
) -> DSPResult:
    """Run full DSP pipeline (FFT, Hilbert envelope, velocity RMS, 26D features).

    Args:
        signal: 1D finite acceleration waveform (in g).
        fs: Sampling frequency in Hz (default ``500.0``).
        rpm: Shaft rotational speed in RPM (default ``1800.0``).
        geometry: Bearing geometry preset (default :data:`SKF_6205`).

    Returns:
        :class:`DSPResult` containing scalar KPIs, spectra, and 26D feature vector.
    """
    arr = _validate_signal_and_fs(signal, fs)
    fft_spec = compute_fft_spectrum(arr, fs=fs)
    env, env_spec = compute_envelope_spectrum(arr, fs=fs)
    vel_rms = acceleration_to_velocity_rms_mm_s(arr, fs=fs)
    ff = compute_bearing_fault_frequencies(rpm, geometry=geometry)
    feats = extract_features_26d(arr, fs=fs, rpm=rpm, geometry=geometry)

    # Fault band energies (sum of squared envelope amplitudes within +/-3 Hz)
    fault_energies: dict[str, float] = {}
    for name in ("BPFO", "BPFI", "BSF", "FTF"):
        f0 = ff[name]
        if f0 < fs * 0.5:
            mask = np.abs(env_spec.freqs_hz - f0) <= 3.0
            fault_energies[name] = float(np.sum(env_spec.amplitudes[mask] ** 2))
        else:
            fault_energies[name] = 0.0

    return DSPResult(
        fs=float(fs),
        rpm=float(rpm),
        n_samples=arr.size,
        rms_g=float(feats[0]),
        peak_g=float(feats[1]),
        crest_factor=float(feats[2]),
        kurtosis=float(feats[3]),
        skewness=float(feats[4]),
        velocity_rms_mm_s=vel_rms,
        dominant_freq_hz=fft_spec.peak_freq_hz,
        dominant_amplitude_g=fft_spec.peak_amplitude,
        envelope_rms=float(feats[16]),
        envelope_kurtosis=float(feats[17]),
        fault_frequencies_hz=ff,
        fault_energies=fault_energies,
        features_26d=feats,
        fft_freqs_hz=fft_spec.freqs_hz,
        fft_amplitudes_g=fft_spec.amplitudes,
        envelope_freqs_hz=env_spec.freqs_hz,
        envelope_amplitudes=env_spec.amplitudes,
    )
