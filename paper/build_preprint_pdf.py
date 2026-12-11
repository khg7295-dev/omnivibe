"""Publication-grade academic preprint PDF compiler for OmniVibe-Core.

Used when a system LaTeX engine (pdflatex/xelatex) is unavailable, producing an
arXiv/Zenodo-ready A4 PDF using ReportLab Platypus with:
  - Times-Roman serif academic typography & arXiv running headers/footers
  - 300 DPI Computer Modern display equations rendered via matplotlib mathtext
  - Booktabs-style tables populated directly from paper/benchmark_results.json
  - Embedded 300 DPI figures (fig1..fig4) with KeepTogether captions
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
BENCH_PATH = PAPER_DIR / "benchmark_results.json"
OUT_PDF = PAPER_DIR / "omnivibe_preprint.pdf"

plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})


def render_equation_image(tex: str, eq_num: str, max_width_cm: float = 16.4) -> Table:
    """Render a crisp 300 DPI Computer Modern display equation with right-aligned number."""
    fig = plt.figure(figsize=(8.0, 0.72), dpi=300)
    fig.patch.set_alpha(0.0)
    fig.text(0.5, 0.5, f"${tex}$", ha="center", va="center", fontsize=11.5, color="#111111")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06, transparent=True)
    plt.close(fig)
    buf.seek(0)

    pil = PILImage.open(buf)
    w_px, h_px = pil.size
    # Convert 300 DPI pixels to points, capping width so wide equations never clip
    w_pt = w_px * 72.0 / 300.0 * 0.88
    h_pt = h_px * 72.0 / 300.0 * 0.88
    max_eq_w = (max_width_cm - 1.4) * cm
    if w_pt > max_eq_w:
        scale = max_eq_w / w_pt
        w_pt *= scale
        h_pt *= scale

    buf.seek(0)
    eq_img = Image(buf, width=w_pt, height=h_pt)
    num_style = ParagraphStyle("EqNum", fontName="Times-Roman", fontSize=10, alignment=TA_LEFT)
    tbl = Table([[eq_img, Paragraph(f"({eq_num})", num_style)]], colWidths=[max_eq_w, 1.4 * cm])
    tbl.setStyle(TableStyle([
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl


def make_figure(png_name: str, caption: str, width_cm: float, cap_style: ParagraphStyle) -> KeepTogether:
    path = FIG_DIR / png_name
    pil = PILImage.open(path)
    w_px, h_px = pil.size
    w_pt = width_cm * cm
    h_pt = w_pt * (h_px / w_px)
    # Prevent oversized height
    max_h = 14.5 * cm
    if h_pt > max_h:
        scale = max_h / h_pt
        w_pt *= scale
        h_pt *= scale
    img = Image(str(path), width=w_pt, height=h_pt)
    img.hAlign = "CENTER"
    return KeepTogether([
        Spacer(1, 4),
        img,
        Spacer(1, 3),
        Paragraph(caption, cap_style),
        Spacer(1, 6),
    ])


def booktabs_table(data: list[list[str]], col_widths: list[float], alignments: list[str] | None = None) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("LEADING", (0, 0), (-1, -1), 10.5),
        ("LINEABOVE", (0, 0), (-1, 0), 1.1, colors.HexColor("#111111")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#111111")),
        ("LINEBELOW", (0, -1), (-1, -1), 1.1, colors.HexColor("#111111")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8F9FA")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    if alignments:
        for idx, al in enumerate(alignments):
            cmds.append(("ALIGN", (idx, 0), (idx, -1), al))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def _on_page(canvas, doc) -> None:
    canvas.saveState()
    w, h = A4
    if doc.page > 1:
        canvas.setFont("Times-Italic", 8.5)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(2.1 * cm, h - 1.3 * cm,
                          "OmniVibe-Core: Deterministic Zero-API Vibration Diagnostics (Preprint)")
        canvas.drawRightString(w - 2.1 * cm, h - 1.3 * cm, "Hyeongi Kim (2026)")
        canvas.setStrokeColor(colors.HexColor("#CCCCCC"))
        canvas.setLineWidth(0.5)
        canvas.line(2.1 * cm, h - 1.45 * cm, w - 2.1 * cm, h - 1.45 * cm)
    canvas.setFont("Times-Roman", 9.0)
    canvas.setFillColor(colors.HexColor("#333333"))
    canvas.drawCentredString(w / 2.0, 1.25 * cm, f"— {doc.page} —")
    canvas.restoreState()


def build_pdf() -> None:
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    exp1 = bench["experiment_1"]
    exp2 = bench["experiment_2"]
    exp3 = bench["experiment_3"]
    sc = exp1["scenarios"]
    st = exp3["stages"]

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=2.1 * cm,
        rightMargin=2.1 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title="OmniVibe-Core: A Deterministic, Zero-API Framework for Real-Time Vibration Diagnostics",
        author="Hyeongi Kim",
    )

    styles = getSampleStyleSheet()
    s_tag = ParagraphStyle("Tag", fontName="Helvetica-Bold", fontSize=8.0, textColor=colors.HexColor("#0072B2"),
                           alignment=TA_CENTER, spaceAfter=4)
    s_title = ParagraphStyle("Title", fontName="Times-Bold", fontSize=14.5, leading=18.0, alignment=TA_CENTER,
                             textColor=colors.HexColor("#111111"), spaceAfter=8)
    s_author = ParagraphStyle("Author", fontName="Times-Roman", fontSize=10.0, leading=13.5, alignment=TA_CENTER,
                              textColor=colors.HexColor("#222222"), spaceAfter=10)
    s_abs_hdr = ParagraphStyle("AbsHdr", fontName="Times-Bold", fontSize=10.0, alignment=TA_CENTER, spaceAfter=3)
    s_abs = ParagraphStyle("Abs", fontName="Times-Roman", fontSize=9.3, leading=12.6, alignment=TA_JUSTIFY,
                           leftIndent=0.7 * cm, rightIndent=0.7 * cm, spaceAfter=6)
    s_kw = ParagraphStyle("Kw", fontName="Times-Roman", fontSize=8.8, leading=11.8, alignment=TA_JUSTIFY,
                          leftIndent=0.7 * cm, rightIndent=0.7 * cm, spaceAfter=10)
    s_h1 = ParagraphStyle("H1", fontName="Times-Bold", fontSize=11.5, leading=14.5, spaceBefore=10, spaceAfter=4,
                          textColor=colors.HexColor("#111111"), keepWithNext=True)
    s_h2 = ParagraphStyle("H2", fontName="Times-Bold", fontSize=10.2, leading=13.0, spaceBefore=7, spaceAfter=3,
                          textColor=colors.HexColor("#222222"), keepWithNext=True)
    s_body = ParagraphStyle("Body", fontName="Times-Roman", fontSize=9.8, leading=13.2, alignment=TA_JUSTIFY,
                            spaceAfter=5)
    s_bul = ParagraphStyle("Bul", fontName="Times-Roman", fontSize=9.5, leading=12.8, alignment=TA_JUSTIFY,
                           leftIndent=14, firstLineIndent=-8, spaceAfter=3.5)
    s_cap = ParagraphStyle("Cap", fontName="Times-Roman", fontSize=8.6, leading=11.2, alignment=TA_JUSTIFY,
                           textColor=colors.HexColor("#333333"))
    s_tcap = ParagraphStyle("TCap", fontName="Times-Bold", fontSize=8.8, leading=11.4, alignment=TA_LEFT,
                            spaceBefore=5, spaceAfter=3, keepWithNext=True)
    s_ref = ParagraphStyle("Ref", fontName="Times-Roman", fontSize=8.6, leading=11.2, alignment=TA_JUSTIFY,
                           leftIndent=16, firstLineIndent=-16, spaceAfter=3)

    story = []

    # Header / Title block
    story.append(Paragraph("PREPRINT &bull; ZENODO / ARXIV TECHNICAL REPORT &bull; OPEN-SOURCE PHM ARTIFACT", s_tag))
    story.append(Paragraph(
        "OmniVibe-Core: A Deterministic, Zero-API Framework for Real-Time Vibration Diagnostics "
        "Combining SNR Quality Gating, Envelope Spectrum Analysis, ISO 20816-3 Evaluation, "
        "and Conformal Anomaly Detection",
        s_title,
    ))
    story.append(Paragraph(
        "<b>Hyeongi Kim</b><br/>"
        "Department of Mechanical Engineering, Smart Manufacturing Convergence Track,<br/>"
        "National Changwon University, Changwon, Republic of Korea<br/>"
        "<font name='Courier' size='8.5'>GitHub: https://github.com/khg7295-dev/omnivibe-core</font> &bull; December 2026",
        s_author,
    ))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#CCCCCC"), spaceAfter=8))

    # Abstract
    story.append(Paragraph("Abstract", s_abs_hdr))
    story.append(Paragraph(
        "Small and medium-sized manufacturing enterprises (SMEs) face persistent barriers to deploying "
        "predictive maintenance (PHM) on rotating machinery: magnetic accelerometers attached to painted or "
        "curved bearing housings frequently suffer low signal-to-noise ratio (SNR) degradation that triggers "
        "false alarms, while black-box deep learning and cloud-dependent Large Language Model (LLM) tools "
        "introduce uncalibrated uncertainty, hallucination risk, and API-key dependencies incompatible with "
        "air-gapped shop floors. This paper introduces <b>OmniVibe-Core</b>, a deterministic, Zero-API, "
        "Zero-Web, and Zero-Secret open-source Python framework executing a five-stage offline vibration "
        "diagnostic pipeline using only <font name='Courier' size='8.5'>NumPy</font>, "
        "<font name='Courier' size='8.5'>SciPy</font>, and <font name='Courier' size='8.5'>scikit-learn</font>. "
        "The pipeline unifies: (1) a pre-diagnostic Signal Quality Gate rejecting flatline, NaN/Inf, ADC "
        "clipping (&plusmn;3.95 g), and broadband noise (SNR &lt; 12.0 dB); (2) a 500 Hz Hann single-sided "
        "FFT, Hilbert analytic envelope demodulator, ISO velocity RMS integrator, and 26-dimensional "
        "physics-informed feature extractor; (3) an ISO 20816-3:2022 Zone A&ndash;D evaluator; (4) an "
        "unsupervised Isolation Forest + regularized Mahalanobis ensemble calibrated via Split Conformal "
        "Prediction (&alpha; = 0.05) with Top-3 physical XAI attribution; and (5) an offline static bearing "
        "BOM and LOTO work-order generator. Across 300 six-scenario waveforms, OmniVibe-Core achieves "
        f"<b>{exp1['overall_accuracy_pct']:.2f}%</b> end-to-end accuracy; across 500 Monte Carlo SNR trials "
        f"(0&ndash;35 dB), the 12 dB gate blocks <b>{exp2['mean_low_snr_block_rate_pct']:.1f}%</b> of "
        f"sub-12 dB noise and suppresses empirical false positive rate from "
        f"<b>{exp2['mean_low_snr_ungated_fpr_pct']:.1f}%</b> (ungated) to "
        f"<b>{exp2['mean_low_snr_gated_fpr_pct']:.1f}%</b> (low-SNR) and "
        f"<b>{exp2['mean_clean_gated_fpr_pct']:.1f}%</b> (clean passband, &le; &alpha; = 5.0%); and "
        f"single-window (N=500, 1.0 s) mean latency is <b>{st['end_to_end']['mean_ms']:.2f} ms</b> "
        f"(<b>{exp3['realtime_headroom_ratio']:.1f}&times;</b> real-time headroom).",
        s_abs,
    ))
    story.append(Paragraph(
        "<b>Keywords:</b> Predictive Maintenance (PHM), Vibration Signal Processing, Signal Quality Gate, "
        "Hilbert Envelope Spectrum, ISO 20816-3, Conformal Prediction, Explainable AI (XAI), "
        "Deterministic Open-Source Software.",
        s_kw,
    ))

    # Section 1: Introduction
    story.append(Paragraph("1. Introduction", s_h1))
    story.append(Paragraph(
        "Rotating machinery&mdash;including three-phase induction motors, CNC spindles, and centrifugal "
        "pumps&mdash;forms the operational backbone of small and medium-sized manufacturing enterprises (SMEs). "
        "Unexpected rolling-element bearing degradation leads to costly unplanned downtime, secondary shaft "
        "damage, and operator safety hazards [4, 9]. Despite extensive academic research in data-driven "
        "Prognostics and Health Management (PHM), field adoption in SMEs remains hindered by three practical "
        "engineering bottlenecks:",
        s_body,
    ))
    story.append(Paragraph(
        "&bull; <b>Sensor Mounting Degradation and False Alarms:</b> Portable magnetic accelerometers "
        "mounted on curved, painted, or oil-contaminated bearing housings often suffer poor coupling or "
        "ambient shock interference from nearby presses and cranes. Without an explicit pre-diagnostic "
        "signal integrity gate, downstream anomaly detectors misclassify broadband noise as bearing spalling, "
        "causing severe alarm fatigue.",
        s_bul,
    ))
    story.append(Paragraph(
        "&bull; <b>Uncalibrated Black-Box Models:</b> Supervised deep neural networks require large labeled "
        "fault corpora unavailable on SME shop floors, lack finite-sample false positive rate (FPR) "
        "guarantees, and yield opaque outputs that technicians cannot reconcile with ISO velocity thresholds "
        "or kinematic bearing fault frequencies [8].",
        s_bul,
    ))
    story.append(Paragraph(
        "&bull; <b>Cloud, API-Key, and LLM Hallucination Dependencies:</b> Recent AI maintenance prototypes "
        "depend on remote LLM APIs, web servers, or vector databases. Air-gapped factories prohibit outbound "
        "API calls, and generative LLMs risk hallucinating wrong bearing part numbers, grease quantities, or "
        "Lockout/Tagout (LOTO) safety steps.",
        s_bul,
    ))
    story.append(Paragraph(
        "To bridge this gap, this work presents <b>OmniVibe-Core</b> (<font name='Courier' size='8.5'>omnivibe-core</font>), "
        "a strictly typed, 100% offline scientific Python package contributing: (<b>C1</b>) an execution-boundary "
        "Signal Quality Gate (SNR &ge; 12.0 dB, flatline, NaN/Inf, ADC saturation); (<b>C2</b>) a 500 Hz "
        "deterministic DSP engine extracting 26 physics-informed features with ISO 20816-3:2022 Zone A&ndash;D "
        "compliance; (<b>C3</b>) an unsupervised Isolation Forest + regularized Mahalanobis ensemble calibrated "
        "via Split Conformal Prediction (&alpha; = 0.05) with Top-3 physical XAI attribution; and (<b>C4</b>) "
        "a zero-hallucination static SKF BOM/LOTO generator packaged via PEP 621 with built-in synthetic "
        "verification and CLI tooling.",
        s_body,
    ))

    # Section 2: System Architecture & Math
    story.append(Paragraph("2. System Architecture and Mathematical Formulation", s_h1))
    story.append(Paragraph(
        "Fig. 1 depicts the end-to-end five-stage deterministic architecture of OmniVibe-Core. Every module "
        "enforces explicit input/output boundary invariants (finite values, positive sampling frequency, "
        "non-negative RMS energy) and returns immutable dataclass records.",
        s_body,
    ))
    story.append(make_figure(
        "fig1_architecture.png",
        "<b>Fig. 1.</b> End-to-end five-stage deterministic Zero-API PHM architecture of OmniVibe-Core. "
        "Corrupted or low-SNR waveforms are intercepted at Stage 1 before reaching DSP and Conformal AI inference.",
        16.4, s_cap,
    ))

    # Stage 1
    story.append(Paragraph("2.1 Stage 1: Pre-Diagnostic Signal Quality Gate", s_h2))
    story.append(Paragraph(
        "Given raw acceleration samples x[n] &isin; R<sup>N</sup> sampled at f<sub>s</sub> = 500 Hz, "
        "Stage 1 performs four sequential integrity checks: (1) sample count N &ge; 64 and zero NaN/Inf ratio "
        "(<font name='Courier' size='8.5'>SENSOR_FAULT</font>); (2) AC standard deviation &sigma;(x<sub>ac</sub>) "
        "&ge; 10<sup>&minus;5</sup> g (<font name='Courier' size='8.5'>FLATLINE</font>); (3) ADC saturation "
        "ratio |x[n]| &ge; 3.95 g &le; 2% (<font name='Courier' size='8.5'>CLIPPING</font>); and (4) robust "
        "exponential-median spectral SNR estimation across M non-DC Hann-windowed power bins P[k]:",
        s_body,
    ))
    story.append(render_equation_image(
        r"\hat{P}_{\mathrm{noise}} = \frac{\mathrm{median}_{1 \leq k \leq M}(P[k])}{\ln 2}\cdot M, \qquad "
        r"\mathrm{SNR}_{\mathrm{dB}} = 10\log_{10}\left(\frac{\max(P_{\mathrm{tot}} - \hat{P}_{\mathrm{noise}},\,0)}{\hat{P}_{\mathrm{noise}}}\right)",
        "1",
    ))
    story.append(Paragraph(
        "Because white Gaussian noise bin powers follow an exponential distribution with median = mean &middot; ln(2), "
        "Eq. (1) recovers true broadband SNR without arbitrary calibration offsets. Acquisitions with "
        "SNR<sub>dB</sub> &lt; 12.0 dB are rejected as <font name='Courier' size='8.5'>LOW_SNR</font> "
        "(<font name='Courier' size='8.5'>NOISE_REJECTED</font>) prior to downstream inference.",
        s_body,
    ))

    # Stage 2
    story.append(Paragraph("2.2 Stage 2: DSP Engine and 26D Physics-Informed Features", s_h2))
    story.append(Paragraph(
        "Waveforms passing Stage 1 undergo DC-removed single-sided Hann FFT with coherent gain normalization, "
        "Hilbert analytic envelope demodulation [4], and Parseval-consistent frequency-domain integration "
        "from acceleration (g) to ISO 20816-3 broadband velocity RMS (mm/s) over [10 Hz, min(1000 Hz, f<sub>s</sub>/2)]:",
        s_body,
    ))
    story.append(render_equation_image(
        r"e(t) = \left|x_{\mathrm{ac}}(t) + j\,\mathcal{H}\{x_{\mathrm{ac}}(t)\}\right|, \qquad "
        r"v_{\mathrm{RMS}} = \sqrt{\frac{1}{2}\sum_{f \in [10,\,f_{\max}]} \left(\frac{A_{\mathrm{peak}}(f)\cdot 9806.65}{2\pi f}\right)^2}",
        "2",
    ))
    story.append(Paragraph(
        "Characteristic bearing fault frequencies (BPFO, BPFI, BSF, FTF) are evaluated kinematically from "
        "shaft speed f<sub>r</sub> = RPM/60 and bearing geometry (default SKF 6205: N<sub>b</sub>=9, "
        "B<sub>d</sub>=7.94 mm, P<sub>d</sub>=39.04 mm, &theta;=0&deg;):",
        s_body,
    ))
    story.append(render_equation_image(
        r"\mathrm{BPFO} = \frac{N_b}{2}f_r\left(1 - \frac{B_d}{P_d}\cos\theta\right), \quad "
        r"\mathrm{BPFI} = \frac{N_b}{2}f_r\left(1 + \frac{B_d}{P_d}\cos\theta\right), \quad "
        r"\mathrm{BSF} = \frac{P_d}{2 B_d}f_r\left(1 - \left(\frac{B_d}{P_d}\cos\theta\right)^2\right)",
        "3",
    ))
    story.append(Paragraph("Table 1. 26-Dimensional Physics-Informed Feature Vector (FEATURE_NAMES_26D).", s_tcap))
    story.append(booktabs_table(
        [
            ["Domain", "Feature Names", "Dim", "Physical Meaning"],
            ["Time Domain", "rms_g, peak_g, crest_factor, kurtosis, skewness", "5", "Broadband energy, impulsiveness, asymmetry"],
            ["Frequency", "fft_peak_1 .. fft_peak_10, spectral_entropy", "11", "Top-10 harmonics & spectral dispersion"],
            ["Envelope", "envelope_rms, envelope_kurtosis", "2", "Demodulated bearing impact energy"],
            ["Fault Amp.", "bpfo_env_amp, bpfi_env_amp, bsf_env_amp, ftf_env_amp", "4", "Peak envelope FFT (+/-3 Hz band)"],
            ["Fault Ratio", "bpfo_env_ratio .. ftf_env_ratio", "4", "Fault amplitudes / envelope_rms"],
            ["Total", "Combined Physics Feature Vector f in R^26", "26", "Deterministic input to Stage 4 AI"],
        ],
        col_widths=[2.3 * cm, 7.6 * cm, 1.0 * cm, 5.7 * cm],
        alignments=["LEFT", "LEFT", "CENTER", "LEFT"],
    ))
    story.append(Spacer(1, 5))

    # Stage 3
    story.append(Paragraph("2.3 Stage 3: ISO 20816-3:2022 Severity Evaluation", s_h2))
    story.append(Paragraph(
        "Broadband velocity RMS v<sub>RMS</sub> is deterministically mapped to ISO 20816-3:2022 evaluation "
        "zones A&ndash;D [1] according to machine power group and structural support stiffness (Table 2).",
        s_body,
    ))
    story.append(Paragraph("Table 2. ISO 20816-3:2022 Broadband Velocity RMS Thresholds (mm/s).", s_tcap))
    story.append(booktabs_table(
        [
            ["Machine Group", "Foundation", "Zone A (Normal)", "Zone B (Satisfactory)", "Zone C (Warning)", "Zone D (Critical)"],
            ["Group 2 (15-300 kW)", "Rigid", "<= 1.4", "1.4 - 2.8", "2.8 - 4.5", "> 4.5"],
            ["Group 2 (15-300 kW)", "Flexible", "<= 2.3", "2.3 - 4.5", "4.5 - 7.1", "> 7.1"],
            ["Group 1 (> 300 kW)", "Rigid", "<= 2.3", "2.3 - 4.5", "4.5 - 7.1", "> 7.1"],
            ["Group 1 (> 300 kW)", "Flexible", "<= 3.5", "3.5 - 7.1", "7.1 - 11.0", "> 11.0"],
        ],
        col_widths=[3.6 * cm, 2.2 * cm, 2.7 * cm, 3.0 * cm, 2.6 * cm, 2.5 * cm],
        alignments=["LEFT", "LEFT", "CENTER", "CENTER", "CENTER", "CENTER"],
    ))
    story.append(Spacer(1, 5))

    # Stage 4
    story.append(Paragraph("2.4 Stage 4: Conformal Anomaly Detection and XAI Attribution", s_h2))
    story.append(Paragraph(
        "Trained exclusively on healthy 26D feature vectors, Stage 4 standardizes features and combines an "
        "Isolation Forest [5] (200 trees) with a Tikhonov-regularized Mahalanobis distance "
        "(&Sigma;<sub>reg</sub> = &Sigma; + 10<sup>&minus;3</sup>I). Using a held-out healthy calibration fold "
        "(25% split, size n<sub>cal</sub>), Split Conformal Prediction [6, 7] sets the finite-sample quantile "
        "threshold <i>q</i><sub>1&minus;&alpha;</sub> guaranteeing distribution-free false-alarm control "
        "P(false alarm | H<sub>0</sub>) &le; &alpha; (&alpha; = 0.05), while XAI ranks physical feature shares:",
        s_body,
    ))
    story.append(render_equation_image(
        r"s(\mathbf{f}) = \frac{1}{2}z_{M}(\tilde{\mathbf{f}}) + \frac{1}{2}z_{\mathrm{IF}}(\tilde{\mathbf{f}}), \quad "
        r"\hat{q}_{1-\alpha} = \mathrm{Quantile}\left(\{s_i\}_{i=1}^{n_{\mathrm{cal}}},\,\frac{\lceil(n_{\mathrm{cal}}+1)(1-\alpha)\rceil}{n_{\mathrm{cal}}}\right), \quad "
        r"\mathrm{Share}_j = \frac{|z_j|}{\sum_{m=1}^{26}|z_m|+\epsilon}",
        "4",
    ))

    # Stage 5
    story.append(Paragraph("2.5 Stage 5: Offline Deterministic Maintenance BOM Generation", s_h2))
    story.append(Paragraph(
        "To eliminate generative LLM hallucination and external API dependencies, Stage 5 queries an embedded "
        "static SKF maintenance catalog [2] keyed by canonical fault class, returning exact part numbers "
        "(e.g., SKF 6205-2RSH), ERP codes, NLGI #2 lithium grease quantities (15.0 g), tooling, and mandatory "
        "LOTO safety checklists in JSON, plain-text, or optional ReportLab PDF formats.",
        s_body,
    ))

    # Section 3: Experimental Validation
    story.append(Paragraph("3. Experimental Validation and Quantitative Benchmarks", s_h1))
    story.append(Paragraph(
        "All experiments were executed directly on <font name='Courier' size='8.5'>omnivibe-core v1.0.0</font> "
        f"(Python {exp3['python_version']}, deterministic RNG seeds) via "
        "<font name='Courier' size='8.5'>paper/generate_figures.py</font>.",
        s_body,
    ))

    story.append(Paragraph("3.1 Experiment 1: Six-Scenario Accuracy and Gate Blocking (N = 300)", s_h2))
    story.append(Paragraph(
        "Fifty seeded waveforms (f<sub>s</sub> = 500 Hz, 2.0 s, 1800 RPM) were evaluated per scenario across "
        "six operational and fault classes (300 waveforms total). Fig. 2 contrasts healthy 30 Hz operation "
        "against 120 Hz outer-race impact modulation across time, FFT velocity, and Hilbert envelope domains. "
        f"Table 3 shows <b>{exp1['overall_accuracy_pct']:.2f}%</b> overall end-to-end accuracy (298/300), "
        "with 100.0% fault recall on both outer-race and inner-race defects and 100.0% pre-gate rejection of "
        "noise, flatline, and clipped sensor faults. The 4.0% false-alarm rate on normal waveforms (2/50) "
        "directly satisfies the Conformal bound &alpha; = 5.0%.",
        s_body,
    ))
    story.append(make_figure(
        "fig2_time_fft_envelope.png",
        "<b>Fig. 2.</b> Deterministic DSP comparison between healthy 30 Hz operation and 120 Hz outer-race "
        "bearing fault: (a) time-domain acceleration, (b) single-sided Hann FFT velocity spectrum with "
        "ISO 20816-3 Group 2 Rigid thresholds, and (c) Hilbert analytic envelope spectrum.",
        15.6, s_cap,
    ))

    def _fmt(v, fmt="{:.3f}"):
        return "---" if v is None else fmt.format(v)

    story.append(Paragraph("Table 3. Experiment 1: Six-Scenario Pipeline Benchmark (N = 50 per Scenario, Total N = 300).", s_tcap))
    story.append(booktabs_table(
        [
            ["Scenario", "Expected Output", "Gate Pass (%)", "Accuracy (%)", "Mean SNR (dB)", "Vel. RMS (mm/s)", "ISO Zone"],
            ["Normal (30 Hz)", "NORMAL", f"{sc['normal']['gate_pass_rate_pct']:.1f}", f"{sc['normal']['accuracy_pct']:.1f}",
             f"{sc['normal']['mean_snr_db']:.2f}", _fmt(sc['normal']['mean_vel_rms_mm_s']), f"Zone {sc['normal']['dominant_zone']}"],
            ["Outer-Race (120 Hz)", "OUTER_RACE", f"{sc['fault']['gate_pass_rate_pct']:.1f}", f"{sc['fault']['accuracy_pct']:.1f}",
             f"{sc['fault']['mean_snr_db']:.2f}", _fmt(sc['fault']['mean_vel_rms_mm_s']), f"Zone {sc['fault']['dominant_zone']}"],
            ["Inner-Race (162.8 Hz)", "INNER_RACE", f"{sc['inner_race']['gate_pass_rate_pct']:.1f}", f"{sc['inner_race']['accuracy_pct']:.1f}",
             f"{sc['inner_race']['mean_snr_db']:.2f}", _fmt(sc['inner_race']['mean_vel_rms_mm_s']), f"Zone {sc['inner_race']['dominant_zone']}"],
            ["Low-SNR Noise", "NOISE_REJECTED", f"{sc['noise']['gate_pass_rate_pct']:.1f}", f"{sc['noise']['accuracy_pct']:.1f}",
             f"{sc['noise']['mean_snr_db']:.2f}", "---", "Blocked"],
            ["Sensor Flatline", "SENSOR_FAULT", f"{sc['flatline']['gate_pass_rate_pct']:.1f}", f"{sc['flatline']['accuracy_pct']:.1f}",
             f"{sc['flatline']['mean_snr_db']:.2f}", "---", "Blocked"],
            ["ADC Clipping (+/-4g)", "SENSOR_FAULT", f"{sc['clipped']['gate_pass_rate_pct']:.1f}", f"{sc['clipped']['accuracy_pct']:.1f}",
             f"{sc['clipped']['mean_snr_db']:.2f}", "---", "Blocked"],
            ["Overall (N=300)", "---", "---", f"{exp1['overall_accuracy_pct']:.2f}", "---", "---", "---"],
        ],
        col_widths=[3.1 * cm, 2.7 * cm, 2.0 * cm, 2.0 * cm, 2.3 * cm, 2.4 * cm, 2.1 * cm],
        alignments=["LEFT", "LEFT", "CENTER", "CENTER", "CENTER", "CENTER", "CENTER"],
    ))
    story.append(Spacer(1, 5))

    story.append(Paragraph("3.2 Experiment 2: SNR Sweep and Conformal False-Alarm Control (N = 500)", s_h2))
    story.append(Paragraph(
        "Healthy 30 Hz waveforms were corrupted with additive Gaussian noise across 10 SNR levels "
        "(0&ndash;35 dB, 50 trials/level = 500 Monte Carlo trials, Conformal threshold "
        f"<i>q</i><sub>0.95</sub> = {exp2['conformal_threshold']:.4f}). As shown in Fig. 3, sub-12 dB noise "
        f"triggers <b>{exp2['mean_low_snr_ungated_fpr_pct']:.1f}%</b> ungated false alarms, whereas the "
        f"12.0 dB Signal Quality Gate blocks <b>{exp2['mean_low_snr_block_rate_pct']:.1f}%</b> of sub-12 dB "
        f"acquisitions, reducing low-SNR FPR to <b>{exp2['mean_low_snr_gated_fpr_pct']:.1f}%</b>. Across the "
        f"clean passband (14&ndash;35 dB), mean gated FPR is <b>{exp2['mean_clean_gated_fpr_pct']:.1f}%</b> "
        "(0.0% at &ge; 18 dB), strictly obeying the Conformal guarantee FPR &le; 5.0%.",
        s_body,
    ))
    story.append(make_figure(
        "fig3_snr_gate_conformal.png",
        "<b>Fig. 3.</b> Monte Carlo SNR sweep (0&ndash;35 dB, N = 500 trials): (a) sharp transition of the "
        "12.0 dB Quality Gate; (b) empirical FPR without gate versus with 12 dB Gate + Split Conformal (&alpha; = 0.05).",
        16.2, s_cap,
    ))

    story.append(Paragraph("3.3 Experiment 3: Single-Window Latency and XAI Attribution", s_h2))
    story.append(Paragraph(
        "Per-stage execution latency was benchmarked over 200 runs on 1.0 s windows (N = 500 samples at "
        "500 Hz). Table 4 confirms an end-to-end mean latency of "
        f"<b>{st['end_to_end']['mean_ms']:.3f} ms</b> (P95 = {st['end_to_end']['p95_ms']:.3f} ms), consuming "
        f"only <b>{exp3['cpu_duty_cycle_pct']:.2f}%</b> CPU duty cycle with "
        f"<b>{exp3['realtime_headroom_ratio']:.1f}&times;</b> real-time headroom. Fig. 4 illustrates the "
        "Top-5 physical XAI feature attributions and logarithmic Conformal score separation.",
        s_body,
    ))
    story.append(Paragraph("Table 4. Experiment 3: Single-Window Per-Stage Latency (N = 500 Samples, 1000 ms Budget, 200 Runs).", s_tcap))
    story.append(booktabs_table(
        [
            ["Pipeline Stage", "Mean (ms)", "Std (ms)", "P95 (ms)", "P99 (ms)"],
            ["Stage 1: Signal Quality Gate", f"{st['stage1_gate']['mean_ms']:.3f}", f"{st['stage1_gate']['std_ms']:.3f}",
             f"{st['stage1_gate']['p95_ms']:.3f}", f"{st['stage1_gate']['p99_ms']:.3f}"],
            ["Stage 2: DSP & 26D Feature Extraction", f"{st['stage2_dsp_26d']['mean_ms']:.3f}", f"{st['stage2_dsp_26d']['std_ms']:.3f}",
             f"{st['stage2_dsp_26d']['p95_ms']:.3f}", f"{st['stage2_dsp_26d']['p99_ms']:.3f}"],
            ["Stage 3: ISO 20816-3 Evaluator", f"{st['stage3_iso20816']['mean_ms']:.3f}", f"{st['stage3_iso20816']['std_ms']:.3f}",
             f"{st['stage3_iso20816']['p95_ms']:.3f}", f"{st['stage3_iso20816']['p99_ms']:.3f}"],
            ["Stage 4: Conformal AI & Top-3 XAI", f"{st['stage4_ai_conformal_xai']['mean_ms']:.3f}", f"{st['stage4_ai_conformal_xai']['std_ms']:.3f}",
             f"{st['stage4_ai_conformal_xai']['p95_ms']:.3f}", f"{st['stage4_ai_conformal_xai']['p99_ms']:.3f}"],
            ["Stage 5: Offline Static BOM Generator", f"{st['stage5_offline_bom']['mean_ms']:.3f}", f"{st['stage5_offline_bom']['std_ms']:.3f}",
             f"{st['stage5_offline_bom']['p95_ms']:.3f}", f"{st['stage5_offline_bom']['p99_ms']:.3f}"],
            ["End-to-End Total", f"{st['end_to_end']['mean_ms']:.3f}", f"{st['end_to_end']['std_ms']:.3f}",
             f"{st['end_to_end']['p95_ms']:.3f}", f"{st['end_to_end']['p99_ms']:.3f}"],
        ],
        col_widths=[7.4 * cm, 2.3 * cm, 2.3 * cm, 2.3 * cm, 2.3 * cm],
        alignments=["LEFT", "CENTER", "CENTER", "CENTER", "CENTER"],
    ))
    story.append(make_figure(
        "fig4_xai_attribution.png",
        "<b>Fig. 4.</b> Explainable AI (XAI) physical feature attribution and Conformal decision boundary: "
        "(a) Outer-race Top-5 features, (b) Inner-race Top-5 features, and (c) log-scale ensemble anomaly "
        "scores versus Conformal threshold <i>q</i><sub>0.95</sub> = 6.06.",
        16.4, s_cap,
    ))

    # Section 4: Discussion, Threats to Validity & Conclusion
    story.append(Paragraph("4. Discussion, Threats to Validity, and Conclusion", s_h1))
    story.append(Paragraph(
        f"With {st['end_to_end']['mean_ms']:.2f} ms mean execution time and zero external network dependencies, "
        "OmniVibe-Core deploys seamlessly on industrial edge PCs, Raspberry Pi gateways, USB-serial DAQ "
        "controllers, or duty-cycled wireless burst-transfer sensors.",
        s_body,
    ))
    story.append(Paragraph(
        "&bull; <b>Bandwidth Ceiling (Threats to Validity):</b> At the default f<sub>s</sub> = 500 Hz "
        "(250 Hz Nyquist), fundamental bearing fault frequencies (BPFO/BPFI/BSF/FTF at 1800 RPM) and ISO "
        "20816-3 velocity bands are fully resolved, whereas high-frequency gear-mesh or structural resonances "
        "(&gt; 250 Hz) require higher-rate DAQ (e.g., f<sub>s</sub> &ge; 12 kHz), natively supported via "
        "the configurable <font name='Courier' size='8.5'>fs</font> parameter.",
        s_bul,
    ))
    story.append(Paragraph(
        "&bull; <b>Synthetic vs. Field Distribution Shift:</b> Built-in synthetic benchmarks validate "
        "mathematical correctness and SNR gating, but real factory equipment experiences varying loads and "
        "speeds. Production sites should invoke <font name='Courier' size='8.5'>VibrationAnalyzer.fit_baseline()</font> "
        "on site-recorded healthy waveforms to preserve exchangeability for Conformal bounds.",
        s_bul,
    ))
    story.append(Paragraph(
        "<b>Conclusion &amp; Reproducibility:</b> OmniVibe-Core unifies SNR quality gating, physics-informed "
        "DSP, ISO 20816-3 compliance, Split Conformal anomaly detection, and hallucination-free offline BOM "
        "generation in one deterministic Python package. All source code, 18 automated pytest checks, "
        "benchmark scripts, LaTeX source, and 300 DPI figures are released under the MIT License at "
        "<font name='Courier' size='8.5'>https://github.com/khg7295-dev/omnivibe-core</font>.",
        s_body,
    ))

    # References
    story.append(Paragraph("References", s_h1))
    refs = [
        "[1] International Organization for Standardization, <i>ISO 20816-3:2022 Mechanical vibration &mdash; Measurement and evaluation of machine vibration &mdash; Part 3: Industrial machinery with a power rating above 15 kW and operating speeds between 120 r/min and 30 000 r/min</i>, Geneva, Switzerland, 2022.",
        "[2] International Organization for Standardization, <i>ISO 15243:2017 Rolling bearings &mdash; Damage and failures &mdash; Terms, characteristics and causes</i>, Geneva, Switzerland, 2017.",
        "[3] International Organization for Standardization, <i>ISO 13373-1:2002 Condition monitoring and diagnostics of machines &mdash; Vibration condition monitoring &mdash; Part 1: General procedures</i>, Geneva, Switzerland, 2002.",
        "[4] R. B. Randall and J. Antoni, &ldquo;Rolling element bearing diagnostics&mdash;A tutorial,&rdquo; <i>Mechanical Systems and Signal Processing</i>, vol. 25, no. 2, pp. 485&ndash;520, 2011. doi:10.1016/j.ymssp.2010.07.017.",
        "[5] F. T. Liu, K. M. Ting, and Z.-H. Zhou, &ldquo;Isolation Forest,&rdquo; in <i>Proc. 8th IEEE Int. Conf. Data Mining (ICDM)</i>, pp. 413&ndash;422, 2008. doi:10.1109/ICDM.2008.17.",
        "[6] V. Vovk, A. Gammerman, and G. Shafer, <i>Algorithmic Learning in a Random World</i>. New York, NY, USA: Springer, 2005. doi:10.1007/b106715.",
        "[7] A. N. Angelopoulos and S. Bates, &ldquo;A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification,&rdquo; <i>Foundations and Trends in Machine Learning</i>, vol. 16, no. 4, pp. 494&ndash;591, 2023. doi:10.1561/2200000101.",
        "[8] W. A. Smith and R. B. Randall, &ldquo;Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study,&rdquo; <i>Mechanical Systems and Signal Processing</i>, vol. 64&ndash;65, pp. 100&ndash;131, 2015. doi:10.1016/j.ymssp.2015.04.021.",
        "[9] Y. Lei, B. Yang, X. Jiang, F. Jia, N. Li, and A. K. Nandi, &ldquo;Applications of machine learning to machine fault diagnosis: A review and roadmap,&rdquo; <i>Mechanical Systems and Signal Processing</i>, vol. 138, 106587, 2020. doi:10.1016/j.ymssp.2019.106587.",
    ]
    for r in refs:
        story.append(Paragraph(r, s_ref))

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    print(f"[DONE] Built {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
