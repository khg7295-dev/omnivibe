"""OmniVibe Core: Deterministic industrial vibration PHM & anomaly detection library.

Zero-API / Zero-Web / Zero-Secret standalone scientific Python package.
"""

from omnivibe.analyzer import AnalysisReport, VibrationAnalyzer
from omnivibe.bom import BOMGenerator, BOMItem, FaultType, WorkOrder
from omnivibe.detector import AnomalyDetector, AnomalyResult, FeatureContribution
from omnivibe.dsp import (
    FEATURE_NAMES_26D,
    SKF_6205,
    SKF_6206,
    BearingGeometry,
    DSPResult,
    SpectrumResult,
    acceleration_to_velocity_rms_mm_s,
    analyze_signal,
    compute_bearing_fault_frequencies,
    compute_envelope_spectrum,
    compute_fft_spectrum,
    extract_features_26d,
)
from omnivibe.gate import (
    QualityResult,
    QualityStatus,
    SignalQualityGate,
    estimate_spectral_snr_db,
)
from omnivibe.iso20816 import (
    FoundationType,
    ISO20816Evaluator,
    ISOEvaluation,
    ISOZone,
    MachineGroup,
)
from omnivibe.simulator import SimulatedSignal, VibrationSimulator

__version__ = "1.0.0"

__all__ = [
    "__version__",
    # High-level analyzer
    "VibrationAnalyzer",
    "AnalysisReport",
    # Signal quality gate
    "SignalQualityGate",
    "QualityResult",
    "QualityStatus",
    "estimate_spectral_snr_db",
    # DSP engine
    "BearingGeometry",
    "SKF_6205",
    "SKF_6206",
    "FEATURE_NAMES_26D",
    "SpectrumResult",
    "DSPResult",
    "compute_bearing_fault_frequencies",
    "compute_fft_spectrum",
    "compute_envelope_spectrum",
    "acceleration_to_velocity_rms_mm_s",
    "extract_features_26d",
    "analyze_signal",
    # ISO 20816-3 evaluator
    "ISO20816Evaluator",
    "ISOEvaluation",
    "ISOZone",
    "MachineGroup",
    "FoundationType",
    # AI Anomaly detection & XAI
    "AnomalyDetector",
    "AnomalyResult",
    "FeatureContribution",
    # Offline BOM & Work orders
    "BOMGenerator",
    "BOMItem",
    "FaultType",
    "WorkOrder",
    # Synthetic signal generator
    "VibrationSimulator",
    "SimulatedSignal",
]
