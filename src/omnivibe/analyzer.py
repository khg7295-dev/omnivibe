"""High-level end-to-end deterministic vibration diagnostic analyzer.

Orchestrates the full 5-stage offline PHM pipeline:
1. Signal Quality Gate (SNR >= 12 dB, flatline, NaN/Inf, ADC clipping).
2. Deterministic DSP (500 Hz Hann FFT, Hilbert envelope, velocity RMS, 26D features).
3. ISO 20816-3:2022 severity evaluation (Zone A-D).
4. Unsupervised 26D AI Anomaly Detection (Isolation Forest + Mahalanobis + Conformal alpha=0.05 + XAI Top-3).
5. Offline Static BOM & LOTO Work Order generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from omnivibe.bom import BOMGenerator, FaultType, WorkOrder
from omnivibe.detector import AnomalyDetector, AnomalyResult
from omnivibe.dsp import (
    SKF_6205,
    BearingGeometry,
    DSPResult,
    analyze_signal,
    extract_features_26d,
)
from omnivibe.gate import QualityResult, QualityStatus, SignalQualityGate
from omnivibe.iso20816 import (
    FoundationType,
    ISO20816Evaluator,
    ISOEvaluation,
    ISOZone,
    MachineGroup,
)
from omnivibe.simulator import VibrationSimulator


@dataclass(frozen=True)
class AnalysisReport:
    """Complete end-to-end diagnostic report returned by :class:`VibrationAnalyzer`."""

    asset_id: str
    quality: QualityResult
    dsp: DSPResult | None
    iso: ISOEvaluation | None
    anomaly: AnomalyResult | None
    fault_type: FaultType
    work_order: WorkOrder

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "fault_type": self.fault_type.value,
            "quality": self.quality.to_dict(),
            "dsp": self.dsp.to_summary_dict() if self.dsp is not None else None,
            "iso20816": self.iso.to_dict() if self.iso is not None else None,
            "anomaly": self.anomaly.to_dict() if self.anomaly is not None else None,
            "work_order": self.work_order.to_dict(),
        }


class VibrationAnalyzer:
    """Unified offline PHM pipeline combining Gate, DSP, ISO 20816-3, AI/XAI, and BOM.

    If ``detector`` is not already fitted, ``VibrationAnalyzer`` automatically
    bootstraps a deterministic synthetic healthy baseline matching ``(fs, rpm, geometry)``
    so users can run ``analyze()`` immediately after installation. For production
    assets, call :meth:`fit_baseline` with site-recorded healthy waveforms.

    Args:
        fs: Sampling frequency in Hz (default ``500.0``).
        rpm: Nominal shaft rotational speed in RPM (default ``1800.0``).
        geometry: Rolling-element bearing geometry (default :data:`SKF_6205`).
        group: ISO 20816-3 machine group (default ``GROUP_2``).
        foundation: ISO 20816-3 foundation type (default ``RIGID``).
        snr_threshold_db: Pre-diagnostic SNR gate threshold in dB (default ``12.0``).
        conformal_alpha: Conformal Prediction false-alarm upper bound (default ``0.05``).
        asset_id: Default asset identifier for work orders.
        auto_fit_baseline: Whether to auto-fit a healthy baseline on first analysis.
    """

    def __init__(
        self,
        fs: float = 500.0,
        rpm: float = 1800.0,
        geometry: BearingGeometry = SKF_6205,
        group: MachineGroup | str = MachineGroup.GROUP_2,
        foundation: FoundationType | str = FoundationType.RIGID,
        snr_threshold_db: float = 12.0,
        conformal_alpha: float = 0.05,
        asset_id: str = "MOTOR-DE-01",
        auto_fit_baseline: bool = True,
    ) -> None:
        self.fs = float(fs)
        self.rpm = float(rpm)
        self.geometry = geometry
        self.asset_id = asset_id
        self.auto_fit_baseline = auto_fit_baseline

        self.gate = SignalQualityGate(snr_threshold_db=snr_threshold_db)
        self.iso_evaluator = ISO20816Evaluator(group=group, foundation=foundation)
        self.detector = AnomalyDetector(alpha=conformal_alpha, random_state=42)
        self.bom_generator = BOMGenerator()

    def fit_baseline(self, normal_signals: list[ArrayLike]) -> VibrationAnalyzer:
        """Fit the 26D anomaly detector on site-collected healthy vibration waveforms."""
        if len(normal_signals) < 4:
            raise ValueError("Provide at least 4 healthy waveforms to fit_baseline().")
        features = np.vstack(
            [
                extract_features_26d(sig, fs=self.fs, rpm=self.rpm, geometry=self.geometry)
                for sig in normal_signals
            ]
        )
        self.detector.fit(features)
        return self

    def _ensure_baseline_fitted(self, n_samples: int) -> None:
        if self.detector.is_fitted or not self.auto_fit_baseline:
            return
        duration_s = max(n_samples / self.fs, 0.5)
        sim = VibrationSimulator(fs=self.fs, duration_s=duration_s, rpm=self.rpm, seed=100)
        # Generate 48 healthy baseline variations (36 train + 12 conformal calibration)
        feats = [
            extract_features_26d(
                sim.generate_normal(seed=1000 + i).signal_g,
                fs=self.fs,
                rpm=self.rpm,
                geometry=self.geometry,
            )
            for i in range(48)
        ]
        self.detector.fit(np.vstack(feats))

    def _classify_fault(
        self,
        dsp: DSPResult,
        iso: ISOEvaluation,
        anomaly: AnomalyResult,
    ) -> FaultType:
        """Map DSP spectra + ISO zone + conformal decision to a canonical FaultType."""
        if not anomaly.is_anomaly and iso.zone in (ISOZone.A, ISOZone.B):
            return FaultType.NORMAL

        dom_f = dsp.dominant_freq_hz
        ff = dsp.fault_frequencies_hz
        bpfo = ff["BPFO"]
        bpfi = ff["BPFI"]
        bsf = ff["BSF"]

        # Check characteristic fault frequency proximity (FFT dominant or envelope energy)
        if abs(dom_f - bpfo) <= 18.0 or (105.0 <= dom_f <= 135.0):
            return FaultType.OUTER_RACE
        if abs(dom_f - bpfi) <= 18.0:
            return FaultType.INNER_RACE
        if abs(dom_f - bsf) <= 10.0:
            return FaultType.BALL

        # Fallback to highest envelope fault band energy if impulsive
        if dsp.kurtosis >= 4.0 or dsp.crest_factor >= 4.0:
            best_band = max(dsp.fault_energies, key=lambda k: dsp.fault_energies[k])
            if dsp.fault_energies[best_band] > 0.0:
                if best_band == "BPFO":
                    return FaultType.OUTER_RACE
                if best_band == "BPFI":
                    return FaultType.INNER_RACE
                if best_band == "BSF":
                    return FaultType.BALL

        return FaultType.UNBALANCE_LOOSENESS

    def analyze(
        self,
        signal: ArrayLike,
        fs: float | None = None,
        rpm: float | None = None,
        asset_id: str | None = None,
    ) -> AnalysisReport:
        """Execute full 5-stage deterministic vibration diagnosis.

        Args:
            signal: 1D raw acceleration waveform (in g).
            fs: Optional override for sampling frequency in Hz.
            rpm: Optional override for shaft speed in RPM.
            asset_id: Optional override for equipment identifier.

        Returns:
            :class:`AnalysisReport` with quality gate, DSP, ISO, AI/XAI, and BOM.
        """
        eff_fs = self.fs if fs is None else float(fs)
        eff_rpm = self.rpm if rpm is None else float(rpm)
        eff_asset = self.asset_id if asset_id is None else asset_id

        # Stage 1: Signal Quality Gate
        quality = self.gate.evaluate(signal, fs=eff_fs)
        if not quality.passed:
            fault_type = (
                FaultType.NOISE_REJECTED
                if quality.status == QualityStatus.LOW_SNR
                else FaultType.SENSOR_FAULT
            )
            wo = self.bom_generator.generate(
                fault_type=fault_type,
                asset_id=eff_asset,
                iso_zone="N/A",
            )
            return AnalysisReport(
                asset_id=eff_asset,
                quality=quality,
                dsp=None,
                iso=None,
                anomaly=None,
                fault_type=fault_type,
                work_order=wo,
            )

        # Stage 2: Deterministic DSP & 26D Physics Feature Extraction
        dsp = analyze_signal(signal, fs=eff_fs, rpm=eff_rpm, geometry=self.geometry)

        # Stage 3: ISO 20816-3 Severity Evaluation
        iso = self.iso_evaluator.evaluate(dsp.velocity_rms_mm_s)

        # Stage 4: 26D Anomaly Detection + Conformal Prediction + XAI Top-3
        self._ensure_baseline_fitted(dsp.n_samples)
        anomaly = self.detector.explain(dsp.features_26d, top_k=3)

        # Stage 5: Fault Classification & Offline BOM Work Order
        fault_type = self._classify_fault(dsp, iso, anomaly)
        wo = self.bom_generator.generate(
            fault_type=fault_type,
            asset_id=eff_asset,
            iso_zone=f"Zone {iso.zone.value}",
        )

        return AnalysisReport(
            asset_id=eff_asset,
            quality=quality,
            dsp=dsp,
            iso=iso,
            anomaly=anomaly,
            fault_type=fault_type,
            work_order=wo,
        )
