"""
report.py  —  PDF Calculation Note
Professional EPC format: title block, methodology, loads, results, checks
Design code: EN 1993-1-1 / BS 5950 compatible notation
"""

import datetime
import numpy as np
from typing import Dict, List

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable, KeepTogether
)

from geometry import Frame, SECTIONS
from loads import LoadCase, Combination, FrameLoading, COMBINATIONS
from analysis import ComboResult
from checks import AllChecks, Check


# ── Palette ──────────────────────────────────────────────────────────────────
C_DARK   = colors.HexColor("#0A1628")
C_BLUE   = colors.HexColor("#1A4A8A")
C_LBLUE  = colors.HexColor("#D0E4F7")
C_STEEL  = colors.HexColor("#4A5568")
C_PASS   = colors.HexColor("#1B6B3A")
C_FAIL   = colors.HexColor("#B91C1C")
C_AMBER  = colors.HexColor("#92400E")
C_WHITE  = colors.white
C_LGRAY  = colors.HexColor("#F1F5F9")
C_GRID   = colors.HexColor("#CBD5E1")


def styles():
    b = getSampleStyleSheet()
    def ps(name, **kw):
        return ParagraphStyle(name, parent=b["Normal"], **kw)
    return {
        "title"  : ps("T",  fontName="Helvetica-Bold",   fontSize=18, textColor=C_DARK,  alignment=TA_CENTER, spaceAfter=4),
        "sub"    : ps("S",  fontName="Helvetica",         fontSize=10, textColor=C_STEEL, alignment=TA_CENTER, spaceAfter=3),
        "h1"     : ps("H1", fontName="Helvetica-Bold",   fontSize=13, textColor=C_DARK,  spaceBefore=12, spaceAfter=5),
        "h2"     : ps("H2", fontName="Helvetica-Bold",   fontSize=10, textColor=C_BLUE,  spaceBefore=8,  spaceAfter=3),
        "body"   : ps("B",  fontName="Helvetica",         fontSize=8.5, leading=13, alignment=TA_JUSTIFY),
        "bold"   : ps("Bo", fontName="Helvetica-Bold",   fontSize=8.5),
        "small"  : ps("Sm", fontName="Helvetica",         fontSize=7.5, textColor=C_STEEL),
        "formula": ps("F",  fontName="Courier",           fontSize=8.5, textColor=C_BLUE,
                       backColor=C_LGRAY, borderPad=5, spaceBefore=3, spaceAfter=3),
        "th"     : ps("TH", fontName="Helvetica-Bold",   fontSize=8,   textColor=C_WHITE, alignment=TA_CENTER),
        "td"     : ps("TD", fontName="Helvetica",         fontSize=7.5, alignment=TA_CENTER),
        "tdl"    : ps("TDL",fontName="Helvetica",         fontSize=7.5),
        "pass"   : ps("P",  fontName="Helvetica-Bold",   fontSize=7.5, textColor=C_PASS,  alignment=TA_CENTER),
        "fail"   : ps("Fl", fontName="Helvetica-Bold",   fontSize=7.5, textColor=C_FAIL,  alignment=TA_CENTER),
    }

ST = styles()
P  = lambda t, s="body": Paragraph(t, ST[s])
SP = lambda h=6: Spacer(1, h)
HR = lambda: HRFlowable(width="100%", thickness=0.4, color=C_LBLUE, spaceAfter=4)

W_PAGE = A4[0] - 30*mm   # usable content width


def status_p(s): return P(f"{'✓' if s=='PASS' else '✗'} {s}", "pass" if s=="PASS" else "fail")
def ratio_color(r):
    if r <= 0.70: return C_PASS
    if r <= 0.90: return C_AMBER
    return C_FAIL


# ── Table style helper ────────────────────────────────────────────────────────
def tbl_style(header_bg=C_BLUE, alt=True):
    s = [
        ("BACKGROUND", (0,0), (-1,0), header_bg),
        ("TEXTCOLOR",  (0,0), (-1,0), C_WHITE),
        ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0), (-1,0), 8),
        ("GRID",       (0,0), (-1,-1), 0.4, C_GRID),
        ("TOPPADDING",    (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("LEFTPADDING",   (0,0), (-1,-1), 5),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
    ]
    if alt:
        s.append(("ROWBACKGROUNDS", (0,1), (-1,-1), [C_WHITE, C_LBLUE]))
    return TableStyle(s)


# ── Header / Footer ───────────────────────────────────────────────────────────
class HF:
    def __init__(self, proj, doc_no, rev):
        self.proj  = proj
        self.docno = doc_no
        self.rev   = rev
        self.date  = datetime.date.today().strftime("%d %b %Y").upper()

    def __call__(self, canvas, doc):
        canvas.saveState()
        W, H = A4
        # Header bar
        canvas.setFillColor(C_DARK)
        canvas.rect(0, H-28*mm, W, 28*mm, fill=1, stroke=0)
        canvas.setFillColor(C_WHITE)
        canvas.setFont("Helvetica-Bold", 12)
        canvas.drawString(15*mm, H-14*mm, "COMPRESSOR SKID — STRUCTURAL CALCULATION")
        canvas.setFont("Helvetica", 8)
        canvas.drawString(15*mm, H-21*mm, f"Project: {self.proj}")
        canvas.drawRightString(W-15*mm, H-14*mm, f"Doc: {self.docno}  Rev: {self.rev}")
        canvas.drawRightString(W-15*mm, H-21*mm, f"Date: {self.date}")
        # Footer
        canvas.setFillColor(C_DARK)
        canvas.rect(0, 0, W, 12*mm, fill=1, stroke=0)
        canvas.setFillColor(C_WHITE)
        canvas.setFont("Helvetica", 7)
        canvas.drawString(15*mm, 4*mm,
            "CONFIDENTIAL — Engineering Calculation — EN 1993-1-1:2005 / S355 Steel")
        canvas.drawRightString(W-15*mm, 4*mm, f"Page {doc.page}")
        canvas.restoreState()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN REPORT BUILDER
# ─────────────────────────────────────────────────────────────────────────────
def generate_report(
    output_path: str,
    frame: Frame,
    loading: FrameLoading,
    load_cases: Dict[str, LoadCase],
    combos: List[Combination],
    results: Dict[str, ComboResult],
    checks: AllChecks,
    project:  str = "Compressor Skid Frame Analysis",
    doc_no:   str = "STRUCT-Compressor-001",
    revision: str = "A",
):
    story = []

    # ═══════════════════════════════════════════════════════════════════════
    # COVER
    # ═══════════════════════════════════════════════════════════════════════
    story += [SP(40),
              P("COMPRESSOR SKID FRAME", "title"),
              P("STRUCTURAL CALCULATION NOTE", "title"),
              SP(6),
              P(f"{project}", "sub"),
              P("Design Code: EN 1993-1-1:2005  |  Material: S355 Steel  |  3D FEA — Direct Stiffness Method", "sub"),
              SP(4), HR(), SP(20)]

    tb = [
        [P("PROJECT:",      "bold"), P(project, "body"),             P("DOC NO:",   "bold"), P(doc_no,   "body")],
        [P("SUBJECT:",      "bold"), P("Structural Analysis — Comprssor Skid Steel Frame","body"), P("REV:",  "bold"), P(revision,"body")],
        [P("PREPARED BY:",  "bold"), P("Yusuff Olatunji Sikiru", "body"),  P("DATE:",     "bold"), P(datetime.date.today().strftime("%d %B %Y"),"body")],
        [P("CHECKED BY:",   "bold"), P("Engr. Harold Igbo", "body"),           P("CODE:",     "bold"), P("EN 1993-1-1:2005","body")],
        [P("APPROVED BY:",  "bold"), P("Engineering Manager","body"),      P("MATERIAL:", "bold"), P("S355 EN 10025-2","body")],
    ]
    story.append(Table(tb, colWidths=[32*mm, 72*mm, 28*mm, 48*mm],
                       style=tbl_style(C_BLUE)))
    story += [SP(18)]

    # Codes box
    story.append(P("APPLICABLE STANDARDS", "h2"))
    codes = [
        [P("Standard","th"),   P("Edition","th"), P("Application","th")],
        [P("EN 1993-1-1","td"),P("2005+NA","td"),  P("Design of steel structures — General rules","tdl")],
        [P("EN 1990","td"),    P("2002+A1","td"),   P("Basis of structural design — load combinations","tdl")],
        [P("EN 1991-1-1","td"),P("2002","td"),      P("Actions on structures — self-weight and imposed loads","tdl")],
        [P("EN 13155","td"),   P("2003","td"),      P("Non-fixed load lifting attachments — lifting frames","tdl")],
        [P("DNV-ST-N001","td"),P("2021","td"),      P("Marine operations and marine warranty — lifting DAF","tdl")],
        [P("BS EN 10219","td"),P("2006","td"),      P("Cold-formed hollow sections — SHS/RHS properties","tdl")],
        [P("BS EN 10025","td"),P("2019","td"),      P("Hot rolled structural steel — S355 material","tdl")],
    ]
    ct = Table(codes, colWidths=[32*mm, 22*mm, W_PAGE-54*mm])
    ct.setStyle(tbl_style())
    story.append(ct)
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════════
    # 1. GEOMETRY
    # ═══════════════════════════════════════════════════════════════════════
    story += [P("1. STRUCTURAL GEOMETRY", "h1"), HR(), SP(4)]
    story.append(P("1.1 Frame Dimensions and Configuration", "h2"))
    story.append(P(
        "The frame is a welded structural steel space frame of overall dimensions "
        "2800 mm (L) × 1610 mm (W) × 1770 mm (H). It is designed for lifting, "
        "transport, and supporting equipment on its deck plate. "
        "The structure is modelled as a 3D frame with 6 DOF per node "
        "(Ux, Uy, Uz, Rx, Ry, Rz). Boundary conditions at the 4 base corners "
        "are modelled as pinned supports (restrained in X, Y, Z; free to rotate).",
        "body"))
    story.append(SP(6))

    s = frame.summary()
    gd = [
        [P("Parameter","th"), P("Value","th"), P("Unit","th")],
        [P("Overall Length","td"),  P("2800","td"),           P("mm","td")],
        [P("Overall Width","td"),   P("1610","td"),           P("mm","td")],
        [P("Overall Height","td"),  P("1770","td"),           P("mm","td")],
        [P("Mid-rail Height","td"), P("820","td"),            P("mm","td")],
        [P("Nodes","td"),           P(str(s["nodes"]),"td"),  P("—","td")],
        [P("Elements","td"),        P(str(s["elements"]),"td"),P("—","td")],
        [P("Support Points","td"),  P(str(s["supports"]),"td"),P("(pinned)","td")],
        [P("Lifting Points","td"),  P(str(s["lift_pts"]),"td"),P("(top corners)","td")],
        [P("Total DOF","td"),       P(str(s["total_dof"]),"td"),P("—","td")],
    ]
    story.append(Table(gd, colWidths=[75*mm, 55*mm, 50*mm],
                       style=tbl_style()))
    story.append(SP(12))

    story.append(P("1.2 Member Schedule", "h2"))
    ms = [
        [P("Member","th"), P("Section","th"), P("Std","th"),
         P("A (mm²)","th"), P("Ix (mm⁴)","th"), P("Wpl,x (mm³)","th"), P("fy (MPa)","th")],
    ]
    member_map = [
        ("Columns & Top Rails",     "SHS100x100x6"),
        ("Mid-height Rails",        "SHS80x80x6"),
        ("Base Runners (long)",     "SHS200x100x6"),
        ("Base Runners (trans)",    "RHS200x100x6"),
        ("Top Internal Crossbeams", "UC100x50x5"),
    ]
    for mem, skey in member_map:
        s = SECTIONS[skey]
        ms.append([
            P(mem,"tdl"),      P(s.name,"td"),
            P("S355","td"),    P(f"{s.A:,}","td"),
            P(f"{s.Ix:.3e}","td"), P(f"{s.Wpl_x:,}","td"),
            P(f"{s.fy:.0f}","td"),
        ])
    story.append(Table(ms, colWidths=[42*mm, 32*mm, 15*mm, 22*mm, 28*mm, 26*mm, 15*mm],
                       style=tbl_style()))
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════════
    # 2. LOADS
    # ═══════════════════════════════════════════════════════════════════════
    story += [P("2. LOAD DEFINITION", "h1"), HR(), SP(4)]

    story.append(P("2.1 Design Loads Summary", "h2"))
    story.append(P(
        "Loads are defined per EN 1990 and EN 1991-1-1. "
        "Self-weight is computed from member dimensions and steel density (ρ = 7850 kg/m³). "
        "Equipment loads are distributed to adjacent nodes using inverse-distance weighting "
        "to simulate rigid baseplate action.", "body"))
    story.append(SP(6))

    ld = [
        [P("Symbol","th"), P("Load Case","th"), P("Description","th"),
         P("Vert. Resultant (kN)","th"), P("Code Ref.","th")],
    ]
    for sym, lc in load_cases.items():
        ld.append([P(sym,"td"), P(lc.name,"tdl"),
                   P(lc.description[:55]+("…" if len(lc.description)>55 else ""),"small"),
                   P(f"{lc.total_Fy():.1f}","td"), P("EN 1991-1-1","td")])
    story.append(Table(ld, colWidths=[16*mm, 30*mm, 74*mm, 26*mm, 24*mm],
                       style=tbl_style()))
    story.append(SP(12))

    story.append(P("2.2 EN 1990 Load Combinations", "h2"))
    story.append(P(
        "Partial safety factors per EN 1990 Table A1.2(B): "
        "γ_G = 1.35 (permanent), γ_Q = 1.50 (variable). "
        "Serviceability limit state uses characteristic combination (γ = 1.0).", "body"))
    story.append(SP(5))
    cd = [
        [P("Combo","th"), P("Expression","th"), P("Situation","th"), P("Limit State","th")],
    ]
    for c in combos:
        expr = " + ".join([f"{γ:.2f}·{s}" for s,γ in c.factors.items()])
        cd.append([P(c.name,"td"), P(expr,"td"),
                   P(c.design_situation.capitalize(),"td"), P(c.limit_state,"td")])
    story.append(Table(cd, colWidths=[20*mm, 90*mm, 38*mm, 22*mm],
                       style=tbl_style()))
    story.append(SP(10))

    story.append(P("2.3 Special Load Parameters", "h2"))
    sp = [
        [P("Parameter","th"), P("Value","th"), P("Reference","th")],
        [P("Forklift Dynamic Factor φ","tdl"), P(f"{loading.forklift_dynamic_factor:.2f}","td"), P("EN 1993-1-6 / ISO 10816","td")],
        [P("Forklift Horizontal Inertia","tdl"), P("0.30g","td"), P("SOLAS / industry standard","td")],
        [P("Crane Lift DAF","tdl"), P(f"{loading.lift_DAF:.2f}","td"), P("DNV-ST-N001 §5.2","td")],
        [P("Sling Angle from Vertical","tdl"), P(f"{loading.sling_angle_deg:.0f}°","td"), P("EN 13155","td")],
        [P("Sling Tension Factor (1/cosθ)","tdl"), P(f"{loading.sling_tension_factor:.3f}","td"), P("Trigonometry","td")],
        [P("Stacking Frames","tdl"), P(f"{loading.n_stack} frame(s)","td"), P("Client specification","td")],
        [P("Deck Plate (6mm S355)","tdl"), P(f"{loading.deck_plate_weight_kN:.2f} kN","td"), P("Self-weight","td")],
    ]
    story.append(Table(sp, colWidths=[75*mm, 35*mm, 60*mm], style=tbl_style()))
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════════
    # 3. ANALYSIS
    # ═══════════════════════════════════════════════════════════════════════
    story += [P("3. STRUCTURAL ANALYSIS", "h1"), HR(), SP(4)]
    story.append(P("3.1 Analysis Method", "h2"))
    story.append(P(
        "A 3D linear elastic frame analysis is performed using the Direct Stiffness Method. "
        "Each member is modelled as an Euler-Bernoulli beam element with 6 DOF per node. "
        "The global stiffness matrix [K] is assembled from individual 12×12 element stiffness "
        "matrices transformed to global coordinates. Boundary conditions are applied via the "
        "partition method, splitting the system into free and constrained DOF partitions.", "body"))
    story.append(SP(4))
    story.append(P("Governing equations:", "bold"))
    story.append(P("[K]{d} = {F}  →  {d_free} = [Kff]⁻¹·{Ff}  →  {R} = [K]{d} − {F}", "formula"))
    story.append(P("Element internal forces recovered via:  {f_local} = [k_local]·[T]ᵀ·{d_global}", "formula"))
    story.append(SP(10))

    story.append(P("3.2 Analysis Results Summary", "h2"))
    rd = [
        [P("Combination","th"), P("Situation","th"), P("Max δ_y (mm)","th"),
         P("Critical Node","th"), P("ΣR_y (kN)","th"), P("L.S.","th")],
    ]
    for cname, res in results.items():
        combo = next((c for c in combos if c.name==cname), None)
        sit   = combo.design_situation.capitalize() if combo else "—"
        ls    = combo.limit_state if combo else "—"
        rd.append([P(cname,"td"), P(sit,"td"),
                   P(f"{res.max_uy_mm:.4f}","td"),
                   P(str(res.max_uy_node),"td"),
                   P(f"{res.total_Ry_kN:.2f}","td"),
                   P(ls,"td")])
    story.append(Table(rd, colWidths=[22*mm, 30*mm, 28*mm, 28*mm, 28*mm, 16*mm],
                       style=tbl_style()))
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════════
    # 4. DESIGN CHECKS
    # ═══════════════════════════════════════════════════════════════════════
    story += [P("4. DESIGN CHECKS — EN 1993-1-1:2005", "h1"), HR(), SP(4)]

    def check_table(chk_list: List[Check], title: str, formula: str):
        story.append(P(title, "h2"))
        story.append(P(formula, "formula"))
        hdr = [[P("El.","th"), P("Member","th"), P("Demand","th"),
                P("Capacity","th"), P("Unit","th"), P("Ratio","th"), P("Status","th")]]
        rows = []
        for c in chk_list[:40]:
            rc = ratio_color(c.ratio)
            rows.append([
                P(str(c.eid),"td"),
                P(c.label[:35],"small"),
                P(f"{c.demand:.3f}","td"),
                P(f"{c.capacity:.3f}","td"),
                P(c.unit,"td"),
                Paragraph(
                    f"<font color='#{rc.hexval()[2:]}'><b>{c.ratio:.3f}</b></font>",
                    ST["td"]),
                status_p(c.status),
            ])
        t = Table(hdr + rows, colWidths=[12*mm, 55*mm, 22*mm, 22*mm, 14*mm, 16*mm, 16*mm])
        t.setStyle(tbl_style())
        story.append(t)
        story.append(SP(10))

    check_table(checks.bending,
                "4.1 Bending Capacity  (EN 1993-1-1 §6.2.5)",
                "Mc,Rd = Wpl,x · fy / γM0      (Class 1/2)      γM0 = 1.00")

    check_table(checks.shear,
                "4.2 Shear Capacity  (EN 1993-1-1 §6.2.6)",
                "Vc,Rd = Av · (fy/√3) / γM0      Av = A·h/(b+h)  for SHS/RHS")

    story.append(PageBreak())

    check_table(checks.axial,
                "4.3 Axial Capacity  (EN 1993-1-1 §6.2.4)",
                "Nc,Rd = A · fy / γM0")

    if checks.buckling:
        check_table(checks.buckling,
                    "4.4 Column Buckling  (EN 1993-1-1 §6.3.1)",
                    "Nb,Rd = χ · A · fy / γM1      Curve 'a' (α=0.21) for cold-formed SHS      k=0.85")

    story.append(PageBreak())

    check_table(checks.combined,
                "4.5 Combined N + M  (EN 1993-1-1 §6.2.9)",
                "UR = NEd/(Npl,Rd) + MEd/(Mpl,Rd) ≤ 1.0")

    check_table(checks.deflection,
                "4.6 Deflection Checks — SLS  (EN 1993-1-1 §7.2)",
                "δ_allow: beams = L/250,  columns = H/300  (EN 1993-1-1 Table 7.1)")

    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════════
    # 5. SUMMARY
    # ═══════════════════════════════════════════════════════════════════════
    story += [P("5. SUMMARY AND CONCLUSIONS", "h1"), HR(), SP(8)]
    summ = checks.summary()

    # Overall status banner
    ok = summ["overall"] == "PASS"
    banner_text = ("✓  ALL CHECKS SATISFIED — DESIGN ACCEPTABLE TO EN 1993-1-1"
                   if ok else
                   "✗  DESIGN REQUIRES REVIEW — FAILED CHECKS IDENTIFIED")
    bbt = Table([[Paragraph(
        f"<font color='white'><b>{banner_text}</b></font>",
        ParagraphStyle("bb", fontName="Helvetica-Bold", fontSize=11,
                       textColor=C_WHITE, alignment=TA_CENTER)
    )]], colWidths=[W_PAGE])
    bbt.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), C_PASS if ok else C_FAIL),
        ("TOPPADDING",    (0,0),(-1,-1), 10),
        ("BOTTOMPADDING", (0,0),(-1,-1), 10),
    ]))
    story.append(bbt)
    story.append(SP(12))

    # Category summary
    by_cat = checks.by_category()
    sd = [[P("Check Category","th"), P("Pass","th"), P("Fail","th"), P("Total","th"), P("Result","th")]]
    for cat, d in by_cat.items():
        if d["total"] == 0: continue
        sd.append([P(cat,"tdl"),
                   P(str(d["pass"]),"td"), P(str(d["fail"]),"td"),
                   P(str(d["total"]),"td"),
                   status_p("PASS" if d["fail"]==0 else "FAIL")])
    sd.append([P("TOTAL","bold"),
               P(str(summ["pass"]),"bold"), P(str(summ["fail"]),"bold"),
               P(str(summ["total"]),"bold"),
               status_p(summ["overall"])])
    st2 = Table(sd, colWidths=[80*mm, 25*mm, 25*mm, 25*mm, 25*mm])
    st2.setStyle(tbl_style())
    st2.setStyle(TableStyle([
        ("BACKGROUND", (0,-1), (-1,-1), C_LBLUE),
        ("FONTNAME",   (0,-1), (-1,-1), "Helvetica-Bold"),
    ]))
    story.append(st2)
    story.append(SP(12))

    # Top 5 critical
    crit = checks.top_critical(5)
    story.append(P("Critical Elements (Top 5 by Utilization Ratio)", "h2"))
    ctd = [[P("El.","th"), P("Check","th"), P("Member","th"),
            P("Ratio","th"), P("Status","th")]]
    for c in crit:
        rc = ratio_color(c.ratio)
        ctd.append([P(str(c.eid),"td"), P(c.check,"td"),
                    P(c.label[:45],"small"),
                    Paragraph(f"<font color='#{rc.hexval()[2:]}'><b>{c.ratio:.3f}</b></font>",ST["td"]),
                    status_p(c.status)])
    story.append(Table(ctd, colWidths=[14*mm, 28*mm, 90*mm, 20*mm, 18*mm],
                       style=tbl_style()))
    story.append(SP(14))

    # Conclusions
    story.append(P("Conclusions:", "h2"))
    conc = [
        "1. A 3D linear elastic FEA has been performed using the Direct Stiffness Method "
           "(6 DOF/node) matching the exact frame geometry from the engineering drawings.",
        "2. Five load cases were defined: self-weight, equipment, forklift (φ=1.40), "
           "crane lifting (DAF=1.15, 60° sling), and stacking.",
        "3. Seven EN 1990 load combinations (ULS persistent, transport, lifting, stacking; "
           "SLS characteristic) were evaluated.",
        f"4. Design checks per EN 1993-1-1 were performed: bending, shear, axial, "
           f"column buckling (curve 'a'), combined N+M, and deflection. "
           f"Total: {summ['total']} checks.",
        f"5. Overall design status: {summ['overall']}  "
           f"({summ['pass']} Pass / {summ['fail']} Fail).",
        "6. Elements with utilization ratio > 0.85 should be reviewed for section upsizing.",
        "7. Weld designs, padeye calculations, and baseplate checks are outside the scope "
           "of this calculation and shall be covered under separate documents.",
    ]
    for c in conc:
        story.append(P(c, "body"))
        story.append(SP(5))

    # ── Build ──
    hf  = HF(project, doc_no, revision)
    doc = SimpleDocTemplate(output_path, pagesize=A4,
                            topMargin=32*mm, bottomMargin=18*mm,
                            leftMargin=15*mm, rightMargin=15*mm)
    doc.build(story, onFirstPage=hf, onLaterPages=hf)
    print(f"[✓] PDF written → {output_path}")
