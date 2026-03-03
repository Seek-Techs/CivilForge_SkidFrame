"""
checks.py  —  EN 1993-1-1 Design Checks
Sections 4–6 of EN 1993-1-1:2005

Checks implemented:
  1. Cross-section classification (Table 5.2)
  2. Bending capacity  §6.2.5
  3. Shear capacity    §6.2.6
  4. Axial capacity    §6.2.4
  5. Column buckling   §6.3.1 (flexural buckling, curve 'a' for SHS cold-formed)
  6. Combined N+M      §6.2.9 / interaction formula
  7. Deflection (SLS)  EN 1993-1-1 §7.2

Material: S355  fy=355MPa  fu=510MPa  E=210GPa
Partial factors: γ_M0=1.00, γ_M1=1.00, γ_M2=1.25  (EN 1993-1-1 §6.1)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from geometry import Frame, Element, Section
from analysis import ComboResult, ElemResult


# ─────────────────────────────────────────────────────────────────────────────
# PARTIAL FACTORS (EN 1993-1-1 §6.1 NA)
# ─────────────────────────────────────────────────────────────────────────────
γM0 = 1.00   # cross-section resistance
γM1 = 1.00   # member stability
γM2 = 1.25   # net cross-section at holes


# ─────────────────────────────────────────────────────────────────────────────
# CHECK RESULT
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Check:
    check:    str         # "Bending", "Shear", etc.
    eid:      int
    label:    str
    demand:   float
    capacity: float
    unit:     str
    ratio:    float
    status:   str         # "PASS" / "FAIL"
    ref:      str         # code clause

    @property
    def ok(self): return self.status == "PASS"

    @classmethod
    def make(cls, check, eid, label, demand, cap, unit, ref):
        r = demand / cap if cap > 0 else 9.99
        return cls(check, eid, label, demand, cap, unit,
                   round(r, 4), "PASS" if r <= 1.0 else "FAIL", ref)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _classify_shs(s: Section) -> int:
    """
    Classify SHS/RHS flange/web per EN 1993-1-1 Table 5.2.
    ε = √(235/fy)
    """
    ε = np.sqrt(235 / s.fy)
    # Internal element (web/flange of SHS): c/t = (b - 3t) / t
    c_t = (s.b - 3 * s.t) / s.t
    if   c_t <= 33 * ε: return 1
    elif c_t <= 38 * ε: return 2
    elif c_t <= 42 * ε: return 3
    else:               return 4


def _buckling_reduction(s: Section, L_cr: float, axis: str = "y") -> float:
    """
    χ — buckling reduction factor, EN 1993-1-1 §6.3.1
    Buckling curve 'a' for cold-formed SHS (Table 6.2, α=0.21)
    """
    E  = s.E; fy = s.fy; A = s.A
    i  = s.i_x if axis == "x" else s.i_y
    λ1 = np.pi * np.sqrt(E / fy)           # reference slenderness
    λ_ = (L_cr / i) / λ1                    # non-dimensional slenderness
    α  = 0.21                               # imperfection factor, curve 'a'
    Φ  = 0.5 * (1 + α * (λ_ - 0.2) + λ_**2)
    χ  = min(1.0, 1.0 / (Φ + np.sqrt(Φ**2 - λ_**2)))
    return max(0.05, χ), λ_


# ─────────────────────────────────────────────────────────────────────────────
# INDIVIDUAL CHECKS
# ─────────────────────────────────────────────────────────────────────────────
def check_bending(er: ElemResult, el: Element) -> Check:
    """EN 1993-1-1 §6.2.5 — Mc,Rd = Wpl,x·fy/γM0"""
    s = el.sec
    cl = _classify_shs(s)
    W  = s.Wpl_x if cl <= 2 else s.Wel_x   # Class 1/2: plastic; 3: elastic
    Mc = W * s.fy / γM0 / 1e6               # kN·m
    return Check.make("Bending", er.eid, er.label,
                      er.Mz, Mc, "kN·m", "EN 1993-1-1 §6.2.5")


def check_shear(er: ElemResult, el: Element) -> Check:
    """EN 1993-1-1 §6.2.6 — Vc,Rd = Av·(fy/√3)/γM0"""
    s  = el.sec
    # Shear area for SHS/RHS bending about z: Av = A·h/(b+h)
    Av = s.A * s.h / (s.b + s.h)            # mm²
    Vc = Av * (s.fy / np.sqrt(3)) / γM0 / 1000   # kN
    return Check.make("Shear", er.eid, er.label,
                      er.Vy, Vc, "kN", "EN 1993-1-1 §6.2.6")


def check_axial(er: ElemResult, el: Element) -> Check:
    """EN 1993-1-1 §6.2.4 — Nc,Rd = A·fy/γM0 (compression or tension)"""
    s  = el.sec
    Nc = s.A * s.fy / γM0 / 1000   # kN
    return Check.make("Axial", er.eid, er.label,
                      er.N, Nc, "kN", "EN 1993-1-1 §6.2.4")


def check_buckling(er: ElemResult, el: Element,
                   effective_length_factor: float = 0.85) -> Check:
    """
    EN 1993-1-1 §6.3.1 — Flexural buckling of columns.
    Nb,Rd = χ·A·fy/γM1
    Effective length factor k=0.85 (base pinned, top partially restrained by frame).
    """
    s   = el.sec
    L   = el.L                               # mm
    Lcr = effective_length_factor * L        # effective buckling length
    # Check both axes, take minimum χ
    χx, λx = _buckling_reduction(s, Lcr, "x")
    χy, λy = _buckling_reduction(s, Lcr, "y")
    χ   = min(χx, χy)
    Nb  = χ * s.A * s.fy / γM1 / 1000       # kN
    return Check.make("Buckling", er.eid, er.label,
                      er.N, max(Nb, 0.01), "kN", "EN 1993-1-1 §6.3.1")


def check_combined(er: ElemResult, el: Element) -> Check:
    """
    EN 1993-1-1 §6.2.9 — Combined N + M (class 1/2 cross-sections).
    Interaction: NEd/(Npl,Rd) + Mz,Ed/(Mpl,Rd) ≤ 1.0  (conservative linear)
    """
    s   = el.sec
    Npl = s.A * s.fy / γM0 / 1000        # kN
    Mpl = s.Wpl_x * s.fy / γM0 / 1e6    # kN·m
    UR  = er.N / max(Npl, 0.01) + er.Mz / max(Mpl, 0.01)
    return Check.make("Combined N+M", er.eid, er.label,
                      UR, 1.0, "ratio", "EN 1993-1-1 §6.2.9")


# ─────────────────────────────────────────────────────────────────────────────
# DEFLECTION CHECK (SLS)
# ─────────────────────────────────────────────────────────────────────────────
DEFL_LIMITS = {
    "TopLong":   250,    # EN 1993-1-1 §7.2 Table 7.1 — horizontal beam L/250
    "TopTrans":  250,
    "MidLong":   250,
    "MidTrans":  250,
    "BaseRun":   300,    # base runner — L/300
    "Col":       300,    # column sway limit: H/300 (EN 1993-1-1 §7.2.2)
    "UC":        250,
    "default":   250,
}


def check_deflection(er: ElemResult, el: Element,
                     node_results=None) -> Check:
    """
    Deflection relative to span.
    δ_limit = L / limit_ratio
    """
    L = er.L_mm
    # pick limit
    limit_ratio = DEFL_LIMITS["default"]
    for key, val in DEFL_LIMITS.items():
        if key.lower() in er.label.lower():
            limit_ratio = val; break
    δ_allow = L / limit_ratio
    δ_demand = er.defl_mm
    return Check.make("Deflection", er.eid, er.label,
                      δ_demand, max(δ_allow, 0.01), "mm",
                      f"EN 1993-1-1 §7.2 (L/{limit_ratio})")


# ─────────────────────────────────────────────────────────────────────────────
# COLUMN IDENTIFIER
# ─────────────────────────────────────────────────────────────────────────────
def is_column(el: Element) -> bool:
    """Detect vertical elements (columns) by checking if the element is near vertical."""
    d = el.nj.coords() - el.ni.coords()
    angle_from_vert = np.degrees(np.arccos(
        abs(d[1]) / (np.linalg.norm(d) + 1e-9)))
    return angle_from_vert < 20.0   # within 20° of vertical


# ─────────────────────────────────────────────────────────────────────────────
# RUN ALL CHECKS
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class AllChecks:
    bending:    List[Check]
    shear:      List[Check]
    axial:      List[Check]
    buckling:   List[Check]
    combined:   List[Check]
    deflection: List[Check]

    def all_checks(self):
        return (self.bending + self.shear + self.axial +
                self.buckling + self.combined + self.deflection)

    def summary(self):
        all_c = self.all_checks()
        fails = [c for c in all_c if not c.ok]
        return {
            "total":   len(all_c),
            "pass":    len(all_c) - len(fails),
            "fail":    len(fails),
            "failed":  fails,
            "overall": "PASS" if not fails else "FAIL",
        }

    def top_critical(self, n=5):
        return sorted(self.all_checks(), key=lambda c: c.ratio, reverse=True)[:n]

    def by_category(self):
        cats = [("Bending", self.bending), ("Shear", self.shear),
                ("Axial",   self.axial),   ("Buckling", self.buckling),
                ("Combined",self.combined),("Deflection", self.deflection)]
        return {name: {"pass": sum(c.ok for c in lst),
                       "fail": sum(not c.ok for c in lst),
                       "total": len(lst)}
                for name, lst in cats}


def run_all_checks(uls_result: ComboResult, sls_result: ComboResult,
                   frame: Frame) -> AllChecks:
    """
    Run all EN 1993-1-1 checks using a SINGLE ULS combo result for strength.
    Retained for backwards compatibility and unit tests.
    For production use, prefer run_all_checks_envelope() which envelopes
    all ULS combinations so that no governing case is missed.
    """
    bending = []; shear = []; axial = []
    buckling = []; combined = []; deflection = []

    for el in frame.elements:
        er_uls = uls_result.elem_results[el.id]
        er_sls = sls_result.elem_results.get(el.id, er_uls)

        bending.append(check_bending(er_uls, el))
        shear.append(check_shear(er_uls, el))
        axial.append(check_axial(er_uls, el))
        combined.append(check_combined(er_uls, el))

        if is_column(el):
            buckling.append(check_buckling(er_uls, el))

        deflection.append(check_deflection(er_sls, el))

    return AllChecks(bending, shear, axial, buckling, combined, deflection)


def run_all_checks_envelope(envelope: dict, sls_result: ComboResult,
                            frame: Frame) -> AllChecks:
    """
    Run all EN 1993-1-1 checks using ENVELOPED ULS forces.

    envelope  -- {element_id: EnvelopeElemResult} from Solver.envelope_uls()
                 Each element carries the worst-case force from any ULS combo.
    sls_result -- SLS-1 ComboResult for deflection checks.

    This is the correct production function. It ensures a member that governs
    under lifting (ULS-4) is not masked by transport (ULS-3) or vice versa.
    """
    bending = []; shear = []; axial = []
    buckling = []; combined = []; deflection = []

    for el in frame.elements:
        er_env = envelope.get(el.id)
        if er_env is None:
            continue
        er_sls = sls_result.elem_results.get(el.id)

        # Strength checks use enveloped worst-case ULS forces
        bending.append(check_bending(er_env, el))
        shear.append(check_shear(er_env, el))
        axial.append(check_axial(er_env, el))
        combined.append(check_combined(er_env, el))

        if is_column(el):
            buckling.append(check_buckling(er_env, el))

        # Deflection uses SLS (worst SLS combo)
        deflection.append(check_deflection(er_sls if er_sls else er_env, el))

    return AllChecks(bending, shear, axial, buckling, combined, deflection)
