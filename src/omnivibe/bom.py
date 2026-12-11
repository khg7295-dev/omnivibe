"""Offline deterministic maintenance BOM & work-order generator.

Uses an embedded static bearing and industrial asset catalog (Zero-API / Zero-Web)
to map diagnosed fault classes to replacement part numbers, grease quantities,
required tooling, LOTO safety procedures, and optional ReportLab PDF work orders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class FaultType(str, Enum):
    """Canonical fault classifications supported by the offline BOM catalog."""

    NORMAL = "NORMAL"
    OUTER_RACE = "OUTER_RACE"
    INNER_RACE = "INNER_RACE"
    BALL = "BALL"
    UNBALANCE_LOOSENESS = "UNBALANCE_LOOSENESS"
    HYDRAULIC_CAVITATION = "HYDRAULIC_CAVITATION"
    SENSOR_FAULT = "SENSOR_FAULT"
    NOISE_REJECTED = "NOISE_REJECTED"


@dataclass(frozen=True)
class BOMItem:
    """Single Bill-of-Materials line item."""

    part_number: str
    description: str
    quantity: str
    erp_code: str
    notes: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "part_number": self.part_number,
            "description": self.description,
            "quantity": self.quantity,
            "erp_code": self.erp_code,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class WorkOrder:
    """Structured offline maintenance work order."""

    work_order_id: str
    created_utc: str
    asset_id: str
    fault_type: FaultType
    priority: str
    iso_zone: str
    summary: str
    grease_spec: str
    grease_qty_grams: float
    estimated_minutes: int
    items: tuple[BOMItem, ...]
    tools: tuple[str, ...]
    loto_checklist: tuple[str, ...]
    standard_refs: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "work_order_id": self.work_order_id,
            "created_utc": self.created_utc,
            "asset_id": self.asset_id,
            "fault_type": self.fault_type.value,
            "priority": self.priority,
            "iso_zone": self.iso_zone,
            "summary": self.summary,
            "grease_spec": self.grease_spec,
            "grease_qty_grams": self.grease_qty_grams,
            "estimated_minutes": self.estimated_minutes,
            "items": [item.to_dict() for item in self.items],
            "tools": list(self.tools),
            "loto_checklist": list(self.loto_checklist),
            "standard_refs": list(self.standard_refs),
        }

    def to_text(self) -> str:
        """Render work order as a clean plain-text field report."""
        lines = [
            f"Work Order ID : {self.work_order_id}",
            f"Asset ID      : {self.asset_id}",
            f"Fault Type    : {self.fault_type.value} (Priority: {self.priority}, ISO Zone: {self.iso_zone})",
            f"Summary       : {self.summary}",
            f"Lubrication   : {self.grease_spec} ({self.grease_qty_grams:.1f} g)",
            f"Est. Duration : {self.estimated_minutes} min",
            "BOM Items     :",
        ]
        if self.items:
            for item in self.items:
                lines.append(
                    f"  - [{item.erp_code}] {item.part_number} | {item.description} | Qty: {item.quantity}"
                )
        else:
            lines.append("  - None (no component replacement required)")
        lines.append("Tools         : " + (", ".join(self.tools) if self.tools else "None"))
        lines.append("LOTO Safety   :")
        for step in self.loto_checklist:
            lines.append(f"  [ ] {step}")
        if self.standard_refs:
            lines.append("Standards     : " + "; ".join(self.standard_refs))
        return "\n".join(lines)

    def export_pdf(self, output_path: str | Path) -> Path:
        """Export the work order to a PDF file using optional ``reportlab``.

        Raises:
            ImportError: If ``reportlab`` is not installed (install via ``pip install omnivibe-core[pdf]``).
        """
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.pdfgen import canvas
        except ImportError as exc:
            raise ImportError(
                "PDF export requires optional dependency 'reportlab'. "
                "Install it with: pip install 'omnivibe-core[pdf]'"
            ) from exc

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        c = canvas.Canvas(str(path), pagesize=A4)
        _, height = A4
        y = height - 48
        c.setFont("Helvetica-Bold", 14)
        c.drawString(40, y, f"OmniVibe Maintenance Work Order: {self.work_order_id}")
        y -= 24
        c.setFont("Helvetica", 10)
        for line in self.to_text().splitlines():
            if y < 48:
                c.showPage()
                c.setFont("Helvetica", 10)
                y = height - 48
            c.drawString(40, y, line[:105])
            y -= 14
        c.save()
        return path


# Static embedded catalog (100% offline, deterministic)
_STATIC_CATALOG: dict[FaultType, dict[str, Any]] = {
    FaultType.OUTER_RACE: {
        "priority": "P1 - URGENT",
        "summary": "Outer race spalling / BPFO impact fault detected. Schedule immediate bearing replacement.",
        "grease_spec": "SKF LGMT 2 (NLGI #2 Lithium Complex)",
        "grease_qty_grams": 15.0,
        "estimated_minutes": 45,
        "items": (
            BOMItem(
                part_number="SKF 6205-2RSH",
                description="Deep groove ball bearing (25x52x15 mm, dual rubber seals)",
                quantity="1 EA",
                erp_code="MAT-BRG-6205",
                notes="Drive-end (DE) housing replacement",
            ),
            BOMItem(
                part_number="SKF LGMT 2/0.4",
                description="General-purpose lithium base bearing grease (NLGI #2)",
                quantity="15 g",
                erp_code="MAT-LUB-LGMT2",
                notes="Fill 30-40% of free bearing cavity",
            ),
            BOMItem(
                part_number="TC 25x52x7",
                description="NBR Rotary shaft lip seal",
                quantity="1 EA",
                erp_code="MAT-SEAL-2552",
                notes="Replace simultaneously to prevent grease ingress/leak",
            ),
        ),
        "tools": (
            "Induction heater (110 C max)",
            "2-jaw mechanical bearing puller",
            "Torque wrench (15-20 Nm)",
            "Personal LOTO padlock & tag",
        ),
        "loto_checklist": (
            "Isolate main disconnect breaker and apply personal LOTO lock and tag.",
            "Verify zero-energy state (0 V) and confirm full shaft standstill.",
            "Allow bearing housing to cool below 50 C before disassembly.",
            "Heat replacement bearing to <= 110 C via induction heater prior to press-fit.",
        ),
        "standard_refs": (
            "ISO 20816-3:2022 (Industrial rotating machinery vibration)",
            "ISO 15243:2017 Section 5.1 (Subsurface-initiated fatigue / outer race spalling)",
        ),
    },
    FaultType.INNER_RACE: {
        "priority": "P1 - URGENT",
        "summary": "Inner race fatigue / BPFI sideband modulation detected. Replace bearing and check shaft runout.",
        "grease_spec": "SKF LGMT 2 (NLGI #2 Lithium Complex)",
        "grease_qty_grams": 15.0,
        "estimated_minutes": 60,
        "items": (
            BOMItem(
                part_number="SKF 6205-2RSH",
                description="Deep groove ball bearing (25x52x15 mm)",
                quantity="1 EA",
                erp_code="MAT-BRG-6205",
                notes="Inner ring wear replacement",
            ),
            BOMItem(
                part_number="DIN 6885-A 8x7x30",
                description="Parallel shaft key",
                quantity="1 EA",
                erp_code="MAT-KEY-8730",
                notes="Inspect shaft journal for fretting/slip",
            ),
            BOMItem(
                part_number="Loctite 243",
                description="Medium-strength threadlocker",
                quantity="5 ml",
                erp_code="MAT-CHM-243",
                notes="Apply to housing retention bolts",
            ),
        ),
        "tools": (
            "Induction heater (110 C max)",
            "Hydraulic bearing puller",
            "Dial indicator (runout <= 0.01 mm)",
            "Personal LOTO padlock & tag",
        ),
        "loto_checklist": (
            "Isolate main disconnect breaker and apply personal LOTO lock and tag.",
            "Verify zero-energy state and lock mechanical coupling guard.",
            "Measure shaft journal diameter and runout (<= 0.01 mm) before reassembly.",
        ),
        "standard_refs": (
            "ISO 20816-3:2022",
            "ISO 15243:2017 Section 5.2 (Inner ring fatigue cracking)",
        ),
    },
    FaultType.BALL: {
        "priority": "P2 - HIGH",
        "summary": "Rolling-element (ball) pitting / BSF impulse detected. Plan bearing replacement.",
        "grease_spec": "SKF LGMT 2 (NLGI #2 Lithium Complex)",
        "grease_qty_grams": 15.0,
        "estimated_minutes": 45,
        "items": (
            BOMItem(
                part_number="SKF 6205-2RSH",
                description="Deep groove ball bearing (25x52x15 mm)",
                quantity="1 EA",
                erp_code="MAT-BRG-6205",
                notes="Rolling element pitting replacement",
            ),
            BOMItem(
                part_number="SKF LGMT 2/0.4",
                description="General-purpose lithium grease",
                quantity="15 g",
                erp_code="MAT-LUB-LGMT2",
                notes="Restore lubrication film",
            ),
        ),
        "tools": ("Induction heater", "Bearing puller", "Laser shaft alignment tool", "LOTO kit"),
        "loto_checklist": (
            "Isolate power supply and apply personal LOTO lock.",
            "Confirm zero rotational speed before opening housing cover.",
        ),
        "standard_refs": ("ISO 20816-3:2022", "ISO 15243:2017 (Rolling element indentation/spalling)"),
    },
    FaultType.UNBALANCE_LOOSENESS: {
        "priority": "P2 - HIGH",
        "summary": "Elevated broadband vibration (unbalance / misalignment / mechanical looseness).",
        "grease_spec": "SKF LGMT 2 (NLGI #2)",
        "grease_qty_grams": 10.0,
        "estimated_minutes": 40,
        "items": (
            BOMItem(
                part_number="SHIM-KIT-SS304",
                description="Stainless steel precut alignment shim kit",
                quantity="1 SET",
                erp_code="MAT-MNT-SHIM",
                notes="Correct soft-foot and shaft misalignment",
            ),
            BOMItem(
                part_number="CPL-INS-98A",
                description="Flexible coupling polyurethane spider insert",
                quantity="1 EA",
                erp_code="MAT-CPL-98A",
                notes="Replace worn elastomeric coupling element",
            ),
        ),
        "tools": ("Torque wrench", "Dial gauge / laser aligner", "LOTO kit"),
        "loto_checklist": (
            "Isolate motor power and apply personal LOTO lock.",
            "Re-torque foundation anchor bolts and reinstall coupling safety guard.",
        ),
        "standard_refs": ("ISO 20816-3:2022", "ISO 1940-1 (Rotor balance quality)"),
    },
    FaultType.HYDRAULIC_CAVITATION: {
        "priority": "P2 - HIGH",
        "summary": "Hydraulic pump cavitation / fluid pulsation anomaly detected.",
        "grease_spec": "ISO VG 46 Anti-Wear Hydraulic Oil",
        "grease_qty_grams": 0.0,
        "estimated_minutes": 30,
        "items": (
            BOMItem(
                part_number="STR-100M-150U",
                description="Suction strainer element (100 Mesh / 150 Micron) + NBR O-Ring",
                quantity="1 EA",
                erp_code="MAT-HYD-STR100",
                notes="Clear suction restriction causing cavitation",
            ),
        ),
        "tools": ("Filter wrench", "Hex key set", "Air bleed hose", "LOTO kit"),
        "loto_checklist": (
            "Isolate hydraulic power pack and apply LOTO lock.",
            "Depressurize accumulator and confirm 0 MPa gauge reading before opening manifold.",
        ),
        "standard_refs": ("ISO 20816-1:2016", "ISO 4406:2021 (Hydraulic fluid cleanliness)"),
    },
    FaultType.NORMAL: {
        "priority": "P4 - ROUTINE",
        "summary": "Equipment operating within normal vibration envelope. Continue scheduled PM.",
        "grease_spec": "SKF LGMT 2 (scheduled relubrication only)",
        "grease_qty_grams": 0.0,
        "estimated_minutes": 10,
        "items": (),
        "tools": ("Vibration analyzer / tachometer",),
        "loto_checklist": (
            "No invasive maintenance required; maintain safe standoff from rotating guards.",
        ),
        "standard_refs": ("ISO 20816-3:2022 Zone A/B",),
    },
    FaultType.SENSOR_FAULT: {
        "priority": "P2 - INSTRUMENTATION",
        "summary": "Sensor fault (flatline, NaN/Inf, or ADC saturation). Diagnosis suspended.",
        "grease_spec": "N/A",
        "grease_qty_grams": 0.0,
        "estimated_minutes": 15,
        "items": (
            BOMItem(
                part_number="CBL-IEPE-BNC-3M",
                description="Shielded accelerometer cable (3 m) / terminal connector",
                quantity="1 EA",
                erp_code="MAT-SNS-CBL3M",
                notes="Replace if continuity test fails",
            ),
        ),
        "tools": ("Digital multimeter", "Hex driver", "Contact cleaner"),
        "loto_checklist": (
            "Verify safe access around machine guard before inspecting sensor cable and mount.",
        ),
        "standard_refs": ("ISO 20816-1:2016", "IEEE 1451.4 (Smart transducer health)"),
    },
    FaultType.NOISE_REJECTED: {
        "priority": "P3 - RE-ACQUIRE",
        "summary": "Low SNR (< 12 dB) ambient interference or poor magnetic mount. Re-measure.",
        "grease_spec": "N/A",
        "grease_qty_grams": 0.0,
        "estimated_minutes": 10,
        "items": (),
        "tools": ("Clean rag for mount surface", "Magnetic base / stud mount"),
        "loto_checklist": (
            "Clean paint/oil debris from bearing housing flat before re-seating magnetic base.",
        ),
        "standard_refs": ("ISO 13373-1 (Vibration condition monitoring measurement quality)",),
    },
}


class BOMGenerator:
    """Offline static catalog lookup for structured maintenance work orders."""

    def __init__(self, custom_catalog: dict[FaultType, dict[str, Any]] | None = None) -> None:
        self._catalog = dict(_STATIC_CATALOG)
        if custom_catalog:
            self._catalog.update(custom_catalog)

    def generate(
        self,
        fault_type: FaultType | str,
        asset_id: str = "MOTOR-DE-01",
        iso_zone: str = "N/A",
        work_order_id: str | None = None,
    ) -> WorkOrder:
        """Create a deterministic :class:`WorkOrder` for the diagnosed fault class."""
        ft = FaultType(fault_type) if isinstance(fault_type, str) else fault_type
        entry = self._catalog.get(ft, self._catalog[FaultType.UNBALANCE_LOOSENESS])
        now_utc = datetime.now(timezone.utc)
        wo_id = work_order_id or f"WO-{now_utc.strftime('%Y%m%d')}-{asset_id}-{ft.value[:4]}"

        return WorkOrder(
            work_order_id=wo_id,
            created_utc=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            asset_id=asset_id,
            fault_type=ft,
            priority=str(entry["priority"]),
            iso_zone=iso_zone,
            summary=str(entry["summary"]),
            grease_spec=str(entry["grease_spec"]),
            grease_qty_grams=float(entry["grease_qty_grams"]),
            estimated_minutes=int(entry["estimated_minutes"]),
            items=tuple(entry["items"]),
            tools=tuple(entry["tools"]),
            loto_checklist=tuple(entry["loto_checklist"]),
            standard_refs=tuple(entry["standard_refs"]),
        )
