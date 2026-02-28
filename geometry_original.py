"""
geometry.py  —  Lifting/Transport Frame
Exact geometry from engineering drawings:
  Overall: 2800 mm (L) × 1610 mm (W) × 1770 mm (H)

Sections from drawing callouts:
  Columns / top rails      : SHS 100×100×6
  Mid-height horizontals   : SHS 80×80×6
  Base runners (long)      : SHS 200×100×6
  Base runners (trans)     : RHS 200×100×6
  Internal top cross beams : UC 100×50×5mm
  Deck plate               : 6mm (weight only)
  Cap plate                : 10mm (rigid end)

Design code: EN 1993-1-1 (Eurocode 3), S355 steel
Global axes: X = length (2800mm), Y = height, Z = width (1610mm)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict


# ─────────────────────────────────────────────────────────────────────────────
# SECTION LIBRARY  (all values in mm, mm², mm⁴, mm³)
# Source: SCI Blue Book / BS EN 10219-2 / BS EN 10210-2
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Section:
    name:  str
    A:     float   # mm²
    Ix:    float   # mm⁴  (major axis, strong)
    Iy:    float   # mm⁴  (minor axis)
    J:     float   # mm⁴  (torsion constant)
    Wpl_x: float   # mm³  (plastic section modulus, major)
    Wpl_y: float   # mm³  (plastic section modulus, minor)
    h:     float   # mm   height/depth
    b:     float   # mm   width
    t:     float   # mm   wall/flange thickness
    E:     float = 210000.0   # MPa — EN 1993-1-1 §3.2.6
    G:     float =  81000.0   # MPa
    fy:    float =    355.0   # MPa — S355 EN 10025-2
    fu:    float =    510.0   # MPa

    @property
    def Wel_x(self): return self.Ix / (self.h / 2)
    @property
    def Wel_y(self): return self.Iy / (self.b / 2)
    @property
    def i_x(self):   return np.sqrt(self.Ix / self.A)
    @property
    def i_y(self):   return np.sqrt(self.Iy / self.A)
    @property
    def weight_per_m(self): return self.A * 1e-6 * 7850 * 9.81  # N/m


SECTIONS: Dict[str, Section] = {

    # SHS 100×100×6  — columns & top rails
    # A=2199mm², Ix=2.769×10⁶mm⁴, J=4.388×10⁶mm⁴, Wpl=63200mm³
    "SHS100x100x6": Section(
        "SHS 100×100×6",
        A=2199, Ix=2.769e6, Iy=2.769e6,
        J=4.388e6, Wpl_x=63200, Wpl_y=63200,
        h=100, b=100, t=6),

    # SHS 80×80×6  — mid-height rails
    # A=1699mm², Ix=1.352×10⁶mm⁴
    "SHS80x80x6": Section(
        "SHS 80×80×6",
        A=1699, Ix=1.352e6, Iy=1.352e6,
        J=2.143e6, Wpl_x=39800, Wpl_y=39800,
        h=80, b=80, t=6),

    # SHS 200×100×6  — base runners (long direction)
    # Treated as RHS: h=200, b=100
    # Ix=12.82×10⁶, Iy=4.07×10⁶, A=3480mm²
    "SHS200x100x6": Section(
        "SHS 200×100×6",
        A=3480, Ix=1.282e7, Iy=4.068e6,
        J=8.220e6, Wpl_x=147700, Wpl_y=92200,
        h=200, b=100, t=6),

    # RHS 200×100×6  — base transverse runners (same profile)
    "RHS200x100x6": Section(
        "RHS 200×100×6",
        A=3480, Ix=1.282e7, Iy=4.068e6,
        J=8.220e6, Wpl_x=147700, Wpl_y=92200,
        h=200, b=100, t=6),

    # UC 100×50×5  — internal top cross beams
    # Approximated: A=1380, Ix=1.55×10⁶, Iy=0.209×10⁶
    "UC100x50x5": Section(
        "UC 100x50x5",
        A=1380, Ix=1.550e6, Iy=2.09e5,
        J=8.30e4, Wpl_x=35800, Wpl_y=10200,
        h=100, b=50, t=5),
}


# ─────────────────────────────────────────────────────────────────────────────
# NODE
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Node:
    id: int
    x:  float   # mm
    y:  float   # mm  (height, global vertical)
    z:  float   # mm
    bc: List[bool] = field(default_factory=lambda: [False]*6)
    dof: List[int] = field(default_factory=lambda: [-1]*6)

    def coords(self): return np.array([self.x, self.y, self.z])


# ─────────────────────────────────────────────────────────────────────────────
# 3D BEAM ELEMENT  (Euler-Bernoulli, 12 DOF)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Element:
    id:    int
    ni:    Node
    nj:    Node
    sec:   Section
    label: str = ""

    @property
    def L(self):
        return float(np.linalg.norm(self.nj.coords() - self.ni.coords()))

    def _R3(self):
        """3×3 rotation matrix: local x = element axis."""
        lx = (self.nj.coords() - self.ni.coords()) / self.L
        ref = np.array([0.,1.,0.]) if abs(lx[1]) < 0.9 else np.array([0.,0.,1.])
        ly = np.cross(ref, lx); ly /= np.linalg.norm(ly)
        lz = np.cross(lx, ly)
        return np.array([lx, ly, lz])

    def T12(self):
        R = self._R3()
        T = np.zeros((12,12))
        for i in range(4): T[3*i:3*i+3, 3*i:3*i+3] = R.T
        return T

    def k_local(self):
        s = self.sec; L = self.L
        E,G = s.E, s.G
        A,Ix,Iy,J = s.A, s.Ix, s.Iy, s.J
        k = np.zeros((12,12))
        # Axial
        ea=E*A/L
        k[0,0]=k[6,6]=ea; k[0,6]=k[6,0]=-ea
        # Torsion
        gj=G*J/L
        k[3,3]=k[9,9]=gj; k[3,9]=k[9,3]=-gj
        # Bending z (Ix)
        k[1,1]=k[7,7]=12*E*Ix/L**3
        k[1,7]=k[7,1]=-12*E*Ix/L**3
        k[1,5]=k[5,1]=k[1,11]=k[11,1]=6*E*Ix/L**2
        k[7,5]=k[5,7]=k[7,11]=k[11,7]=-6*E*Ix/L**2
        k[5,5]=k[11,11]=4*E*Ix/L; k[5,11]=k[11,5]=2*E*Ix/L
        # Bending y (Iy)
        k[2,2]=k[8,8]=12*E*Iy/L**3
        k[2,8]=k[8,2]=-12*E*Iy/L**3
        k[2,4]=k[4,2]=-6*E*Iy/L**2; k[2,10]=k[10,2]=6*E*Iy/L**2
        k[8,4]=k[4,8]=6*E*Iy/L**2;  k[8,10]=k[10,8]=-6*E*Iy/L**2
        k[4,4]=k[10,10]=4*E*Iy/L;   k[4,10]=k[10,4]=2*E*Iy/L
        return k

    def k_global(self):
        T = self.T12()
        return T @ self.k_local() @ T.T


# ─────────────────────────────────────────────────────────────────────────────
# FRAME BUILDER  —  exact match to drawing
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Frame:
    nodes:       List[Node]    = field(default_factory=list)
    elements:    List[Element] = field(default_factory=list)
    support_ids: List[int]     = field(default_factory=list)
    lift_ids:    List[int]     = field(default_factory=list)

    def add_node(self, x, y, z, bc=None):
        n = Node(id=len(self.nodes), x=x, y=y, z=z, bc=bc or [False]*6)
        self.nodes.append(n); return n

    def add_el(self, ni, nj, sec_key, label=""):
        e = Element(id=len(self.elements), ni=ni, nj=nj,
                    sec=SECTIONS[sec_key], label=label)
        self.elements.append(e); return e

    def assign_dofs(self):
        for i, n in enumerate(self.nodes):
            n.dof = list(range(6*i, 6*i+6))

    def ndof(self): return 6 * len(self.nodes)

    def summary(self):
        return {
            "nodes":     len(self.nodes),
            "elements":  len(self.elements),
            "supports":  len(self.support_ids),
            "lift_pts":  len(self.lift_ids),
            "total_dof": self.ndof(),
        }


def build_frame() -> Frame:
    """
    Build 3D frame model from drawing.

    Drawing key dims (mm):
      L = 2800   (X-direction, length)
      W = 1610   (Z-direction, width)
      H = 1770   (Y-direction, height — column height above base runners)
      Base runner depth h = 200 (SHS 200×100×6)
      Mid-rail height from base = 820mm (from front view: 1770-820=950 top section)
      Intermediate column positions from ends: 750mm (front view annotation)
      UC cross beam X positions: 450mm and 2350mm from near end (top view: 450/1800/450)
      Front view bay widths: 900/900/900 = 2700 (base runner between supports)
    """
    fr = Frame()

    # ── key dimensions ──
    L, W, H = 2800.0, 1610.0, 1770.0
    mid_y = 820.0        # mid-rail height (from base of columns)
    # Column X positions: 4 columns each side
    # From front view: 750mm from each end for intermediate columns
    col_x  = [0.0, 750.0, 2050.0, 2800.0]
    col_z  = [0.0, W]               # near rail (z=0) and far rail (z=W)

    # ── 1. BASE RUNNER NODES (y = 0, bottom of SHS200 runners) ──────────────
    # Supports at 4 corners (forklift pockets are at y=0 base level)
    # Additional mid-span nodes for runner elements
    base_corner = {}
    for ci, (xi_idx, x) in enumerate([(0, 0.0), (3, 2800.0)]):
        for zi, z in enumerate(col_z):
            bc = [True, True, True, False, False, False]   # pinned
            n = fr.add_node(x, 0.0, z, bc=bc)
            base_corner[(xi_idx, zi)] = n
            fr.support_ids.append(n.id)

    # Mid-span base nodes (runner mid-span for accurate deflection)
    base_mid_z0 = fr.add_node(1400.0, 0.0, 0.0)
    base_mid_z1 = fr.add_node(1400.0, 0.0, W)

    # ── 2. COLUMN BASE NODES (y = 0) ─────────────────────────────────────────
    # Intermediate column feet sit on the runners
    col_base = {}
    for xi, x in enumerate(col_x):
        for zi, z in enumerate(col_z):
            if xi == 0:
                col_base[(xi, zi)] = base_corner[(0, zi)]
            elif xi == 3:
                col_base[(xi, zi)] = base_corner[(3, zi)]
            else:
                # Intermediate columns: node on runner (no ground BC)
                n = fr.add_node(x, 0.0, z)
                col_base[(xi, zi)] = n

    # ── 3. MID-HEIGHT NODES (y = mid_y) ──────────────────────────────────────
    mid = {}
    for xi, x in enumerate(col_x):
        for zi, z in enumerate(col_z):
            n = fr.add_node(x, mid_y, z)
            mid[(xi, zi)] = n

    # ── 4. TOP FRAME NODES (y = H) ────────────────────────────────────────────
    top = {}
    for xi, x in enumerate(col_x):
        for zi, z in enumerate(col_z):
            n = fr.add_node(x, H, z)
            top[(xi, zi)] = n
    # Lift points at 4 corners
    for xi in [0, 3]:
        for zi in [0, 1]:
            fr.lift_ids.append(top[(xi, zi)].id)

    # ── 5. ELEMENTS ───────────────────────────────────────────────────────────

    # A) COLUMNS — lower (base→mid) and upper (mid→top): SHS 100×100×6
    for xi in range(4):
        for zi in range(2):
            fr.add_el(col_base[(xi,zi)], mid[(xi,zi)],
                      "SHS100x100x6", f"Col-lower x{xi}z{zi}")
            fr.add_el(mid[(xi,zi)], top[(xi,zi)],
                      "SHS100x100x6", f"Col-upper x{xi}z{zi}")

    # B) TOP LONGITUDINAL RAILS: SHS 100×100×6
    for zi in range(2):
        for xi in range(3):
            fr.add_el(top[(xi,zi)], top[(xi+1,zi)],
                      "SHS100x100x6", f"TopLong z{zi} seg{xi}")

    # C) TOP TRANSVERSE RAILS: SHS 100×100×6
    for xi in range(4):
        fr.add_el(top[(xi,0)], top[(xi,1)],
                  "SHS100x100x6", f"TopTrans x{xi}")

    # D) MID LONGITUDINALS: SHS 80×80×6
    for zi in range(2):
        for xi in range(3):
            fr.add_el(mid[(xi,zi)], mid[(xi+1,zi)],
                      "SHS80x80x6", f"MidLong z{zi} seg{xi}")

    # E) MID TRANSVERSE (front view shows these): SHS 80×80×6
    for xi in range(4):
        fr.add_el(mid[(xi,0)], mid[(xi,1)],
                  "SHS80x80x6", f"MidTrans x{xi}")

    # F) BASE RUNNERS — LONGITUDINAL: SHS 200×100×6
    # Near rail (z=0): corner0 → mid → corner1
    fr.add_el(base_corner[(0,0)], base_mid_z0, "SHS200x100x6", "BaseRun-long z0 seg0")
    fr.add_el(base_mid_z0, base_corner[(3,0)], "SHS200x100x6", "BaseRun-long z0 seg1")
    # Far rail (z=W)
    fr.add_el(base_corner[(0,1)], base_mid_z1, "SHS200x100x6", "BaseRun-long z1 seg0")
    fr.add_el(base_mid_z1, base_corner[(3,1)], "SHS200x100x6", "BaseRun-long z1 seg1")

    # G) BASE TRANSVERSE CROSS RUNNERS: RHS 200×100×6
    # Connect near and far runners at each column x position
    for xi, x in enumerate(col_x):
        fr.add_el(col_base[(xi,0)], col_base[(xi,1)],
                  "RHS200x100x6", f"BaseCross x{xi}")

    # H) TOP INTERNAL UC CROSS BEAMS: UC 100×50×5
    # From top view: at x=450mm and x=2350mm (450+1800+300 ≈ 2350 from near)
    for uc_x, label in [(450.0, "UC-left"), (2350.0, "UC-right")]:
        # Add intermediate nodes on top rails at this x
        n_near = fr.add_node(uc_x, H, 0.0)
        n_far  = fr.add_node(uc_x, H, W)
        fr.add_el(n_near, n_far, "UC100x50x5", f"{label}-beam")

        # Connect these nodes to the nearest top-rail nodes via short SHS stubs
        # Find nearest existing top node on near rail
        near_top_nodes = [n for n in fr.nodes
                         if abs(n.y - H) < 1.0 and abs(n.z) < 1.0
                         and n.id != n_near.id]
        near_top_nodes.sort(key=lambda n: abs(n.x - uc_x))
        far_top_nodes  = [n for n in fr.nodes
                         if abs(n.y - H) < 1.0 and abs(n.z - W) < 1.0
                         and n.id != n_far.id]
        far_top_nodes.sort(key=lambda n: abs(n.x - uc_x))

        if near_top_nodes:
            fr.add_el(near_top_nodes[0], n_near, "SHS100x100x6", f"{label}-stub-near")
        if far_top_nodes:
            fr.add_el(far_top_nodes[0],  n_far,  "SHS100x100x6", f"{label}-stub-far")

    fr.assign_dofs()
    return fr
