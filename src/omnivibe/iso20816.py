"""ISO 20816-3:2022 vibration severity evaluator (Zones A-D).

Evaluates broadband vibration velocity RMS (mm/s) according to machine group
(Group 1: >300 kW large machines; Group 2: 15-300 kW medium industrial machines)
and support foundation type (Rigid vs. Flexible).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any


class MachineGroup(str, Enum):
    """ISO 20816-3 machine power/size classification."""

    GROUP_1 = "GROUP_1"  # Large machines (> 300 kW, shaft height >= 315 mm)
    GROUP_2 = "GROUP_2"  # Medium machines (15 kW to 300 kW, 160 <= H < 315 mm)


class FoundationType(str, Enum):
    """ISO 20816-3 structural support stiffness classification."""

    RIGID = "RIGID"
    FLEXIBLE = "FLEXIBLE"


class ISOZone(str, Enum):
    """ISO 20816-3 vibration evaluation zones."""

    A = "A"  # Newly commissioned / excellent
    B = "B"  # Acceptable for unrestricted long-term operation
    C = "C"  # Unsatisfactory for long-term continuous operation (plan maintenance)
    D = "D"  # Sufficiently severe to cause damage (immediate action)


# ISO 20816-3:2022 Table 1 broadband velocity RMS (mm/s) zone boundaries: (A/B, B/C, C/D)
_ISO_20816_3_THRESHOLDS: dict[tuple[MachineGroup, FoundationType], tuple[float, float, float]] = {
    (MachineGroup.GROUP_2, FoundationType.RIGID): (1.4, 2.8, 4.5),
    (MachineGroup.GROUP_2, FoundationType.FLEXIBLE): (2.3, 4.5, 7.1),
    (MachineGroup.GROUP_1, FoundationType.RIGID): (2.3, 4.5, 7.1),
    (MachineGroup.GROUP_1, FoundationType.FLEXIBLE): (3.5, 7.1, 11.0),
}

_ZONE_SEVERITY: dict[ISOZone, str] = {
    ISOZone.A: "NORMAL",
    ISOZone.B: "SATISFACTORY",
    ISOZone.C: "WARNING",
    ISOZone.D: "CRITICAL",
}

_ZONE_DESCRIPTIONS: dict[ISOZone, str] = {
    ISOZone.A: "Newly commissioned / optimal operating condition.",
    ISOZone.B: "Acceptable for unrestricted long-term continuous operation.",
    ISOZone.C: "Unsatisfactory for long-term operation; schedule corrective maintenance.",
    ISOZone.D: "Severe vibration capable of causing immediate mechanical damage; stop and inspect.",
}


@dataclass(frozen=True)
class ISOEvaluation:
    """Immutable ISO 20816-3 zone evaluation result."""

    zone: ISOZone
    severity: str
    velocity_rms_mm_s: float
    group: MachineGroup
    foundation: FoundationType
    thresholds_mm_s: dict[str, float]
    standard_ref: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation to a JSON-compatible dictionary."""
        return {
            "zone": self.zone.value,
            "severity": self.severity,
            "velocity_rms_mm_s": round(self.velocity_rms_mm_s, 4),
            "group": self.group.value,
            "foundation": self.foundation.value,
            "thresholds_mm_s": self.thresholds_mm_s,
            "standard_ref": self.standard_ref,
            "description": self.description,
        }


class ISO20816Evaluator:
    """Deterministic ISO 20816-3 vibration severity evaluator.

    Args:
        group: Machine power class (:class:`MachineGroup`, default ``GROUP_2``).
        foundation: Support stiffness (:class:`FoundationType`, default ``RIGID``).
    """

    def __init__(
        self,
        group: MachineGroup | str = MachineGroup.GROUP_2,
        foundation: FoundationType | str = FoundationType.RIGID,
    ) -> None:
        self.group = MachineGroup(group) if isinstance(group, str) else group
        self.foundation = FoundationType(foundation) if isinstance(foundation, str) else foundation
        self._ab, self._bc, self._cd = _ISO_20816_3_THRESHOLDS[(self.group, self.foundation)]

    @property
    def thresholds(self) -> dict[str, float]:
        """Return ``(A/B, B/C, C/D)`` velocity thresholds in mm/s RMS."""
        return {"A_B": self._ab, "B_C": self._bc, "C_D": self._cd}

    def evaluate(self, velocity_rms_mm_s: float) -> ISOEvaluation:
        """Classify broadband velocity RMS (mm/s) into ISO 20816-3 Zone A-D.

        Args:
            velocity_rms_mm_s: Non-negative finite vibration velocity in mm/s RMS.

        Returns:
            :class:`ISOEvaluation` with zone, severity, thresholds, and citation.
        """
        if not math.isfinite(velocity_rms_mm_s) or velocity_rms_mm_s < 0.0:
            raise ValueError(
                f"velocity_rms_mm_s must be finite and non-negative, got {velocity_rms_mm_s!r}."
            )

        if velocity_rms_mm_s <= self._ab:
            zone = ISOZone.A
        elif velocity_rms_mm_s <= self._bc:
            zone = ISOZone.B
        elif velocity_rms_mm_s <= self._cd:
            zone = ISOZone.C
        else:
            zone = ISOZone.D

        return ISOEvaluation(
            zone=zone,
            severity=_ZONE_SEVERITY[zone],
            velocity_rms_mm_s=float(velocity_rms_mm_s),
            group=self.group,
            foundation=self.foundation,
            thresholds_mm_s=self.thresholds,
            standard_ref=(
                f"ISO 20816-3:2022 ({self.group.value}, {self.foundation.value}) — Zone {zone.value}"
            ),
            description=_ZONE_DESCRIPTIONS[zone],
        )
