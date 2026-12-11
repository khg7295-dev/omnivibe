"""Quickstart example: 5-stage deterministic vibration diagnosis in <15 lines."""

from omnivibe import VibrationAnalyzer, VibrationSimulator

sim = VibrationSimulator(fs=500.0, duration_s=2.0, rpm=1800.0, seed=42)
analyzer = VibrationAnalyzer(fs=500.0, rpm=1800.0, asset_id="MOTOR-DE-01")

for scenario in ("normal", "fault", "noise"):
    sig = sim.generate(scenario)
    report = analyzer.analyze(sig.signal_g)
    zone = report.iso.zone.value if report.iso else "N/A"
    print(f"[{scenario:6s}] Gate={report.quality.status.value:7s} SNR={report.quality.snr_db:5.1f}dB "
          f"ISO=Zone {zone:3s} Fault={report.fault_type.value} Priority={report.work_order.priority}")
