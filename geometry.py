"""
geometry.py  —  Compressor Skid Frame
Rebuilt to match drawing:
  - 2800 x 1610 x 1770mm overall
  - 4 corner columns SHS100x100x6, full height, split at y=820
  - Base runners RHS200x100x6, longitudinal
  - Base cross-beams SHS100x100x6 at x=0 and x=2800
  - Mid-rails SHS80x80x6 at y=820, longitudinal and transverse
  - Side panel intermediate verticals SHS80x80x6 at x=900,1800 (base to mid only)
  - UC100x50x5 deck cross-beams at x=450 and x=2350, y=820
  - Top rails SHS100x100x6, perimeter at y=1770
  - Lift points: 4 top corners
  - Supports: 4 base corners (pinned)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class Section:
    name: str; A: float; Ix: float; Iy: float; J: float
    Wpl_x: float; Wpl_y: float; h: float; b: float; t: float
    E: float = 210000.0; G: float = 81000.0; fy: float = 355.0; fu: float = 510.0

    @property
    def weight_per_m(self): return self.A * 1e-6 * 7850 * 9.81 / 1000
    @property
    def Wel_x(self): return self.Ix / (self.h / 2)
    @property
    def i_x(self): return np.sqrt(self.Ix / self.A) if self.A > 0 else 0
    @property
    def i_y(self): return np.sqrt(self.Iy / self.A) if self.A > 0 else 0


SECTIONS: Dict[str, Section] = {
    "SHS100x100x6": Section("SHS 100x100x6", A=2199, Ix=2.769e6, Iy=2.769e6,
                             J=4.388e6, Wpl_x=63200,  Wpl_y=63200,  h=100, b=100, t=6),
    "SHS80x80x6":   Section("SHS  80x80x6",  A=1699, Ix=1.352e6, Iy=1.352e6,
                             J=2.143e6, Wpl_x=39800,  Wpl_y=39800,  h=80,  b=80,  t=6),
    "RHS200x100x6": Section("RHS 200x100x6", A=3480, Ix=1.282e7, Iy=4.068e6,
                             J=8.220e6, Wpl_x=147700, Wpl_y=92200,  h=200, b=100, t=6),
    "SHS200x100x6": Section("SHS 200x100x6", A=3480, Ix=1.282e7, Iy=4.068e6,
                             J=8.220e6, Wpl_x=147700, Wpl_y=92200,  h=200, b=100, t=6),
    "UC100x50x5":   Section("UC  100x50x5",  A=1380, Ix=1.550e6, Iy=2.09e5,
                             J=8.30e4,  Wpl_x=35800,  Wpl_y=10200,  h=100, b=50,  t=5),
}


@dataclass
class Node:
    id: int; x: float; y: float; z: float
    bc:  List[bool] = field(default_factory=lambda: [False]*6)
    dof: List[int]  = field(default_factory=lambda: [-1]*6)
    def coords(self): return np.array([self.x, self.y, self.z])


@dataclass
class Element:
    id: int; ni: Node; nj: Node; sec: Section; label: str = ""

    def __post_init__(self):
        self.L = np.linalg.norm(self.nj.coords() - self.ni.coords())

    def _rot(self):
        """
        Build rotation matrix mapping global DOFs to local element DOFs.

        Convention (right-hand rule):
          local-x  = along element axis (ni -> nj)
          local-y  = in the vertical plane containing the element ("strong axis up")
          local-z  = horizontal perpendicular ("out-of-plane")

        For nearly-vertical elements (columns, |lx·ŷ| > 0.9):
          Use global-Z as the up reference so local-y points horizontally.
        For all other elements (horizontal/inclined beams):
          Use global-Y (vertical up) so local-y is in the vertical bending plane.
          This ensures vertical loads (global Y) produce Vy and Mz forces,
          which is what the code checks for bending and shear.
        """
        lx = (self.nj.coords() - self.ni.coords()) / self.L
        if abs(lx[1]) > 0.9:
            # Nearly vertical (column) — use global Z as reference
            ref = np.array([0., 0., 1.])
        else:
            # Horizontal / inclined beam — use global Y (up) as reference
            ref = np.array([0., 1., 0.])
        lz = np.cross(lx, ref);  lz /= np.linalg.norm(lz)
        ly = np.cross(lz, lx)    # right-hand: ly = lz × lx, ensures ly·ŷ > 0
        T = np.zeros((12, 12))
        R = np.array([lx, ly, lz])
        for i in range(4): T[3*i:3*i+3, 3*i:3*i+3] = R
        return T

    def T12(self): return self._rot()

    def k_local(self):
        s = self.sec; L = self.L
        E, G, A, Ix, Iy, J = s.E, s.G, s.A, s.Ix, s.Iy, s.J
        k = np.zeros((12, 12))
        ea, gj = E*A/L, G*J/L
        k[0,0]=k[6,6]=ea;   k[0,6]=k[6,0]=-ea
        k[3,3]=k[9,9]=gj;   k[3,9]=k[9,3]=-gj
        k[1,1]=k[7,7]=12*E*Ix/L**3; k[1,7]=k[7,1]=-12*E*Ix/L**3
        k[1,5]=k[5,1]=k[1,11]=k[11,1]=6*E*Ix/L**2
        k[7,5]=k[5,7]=k[7,11]=k[11,7]=-6*E*Ix/L**2
        k[5,5]=k[11,11]=4*E*Ix/L;   k[5,11]=k[11,5]=2*E*Ix/L
        k[2,2]=k[8,8]=12*E*Iy/L**3; k[2,8]=k[8,2]=-12*E*Iy/L**3
        k[2,4]=k[4,2]=-6*E*Iy/L**2; k[2,10]=k[10,2]=6*E*Iy/L**2
        k[8,4]=k[4,8]=6*E*Iy/L**2;  k[8,10]=k[10,8]=-6*E*Iy/L**2
        k[4,4]=k[10,10]=4*E*Iy/L;   k[4,10]=k[10,4]=2*E*Iy/L
        return k

    def k_global(self):
        T = self.T12()
        return T.T @ self.k_local() @ T


@dataclass
class Frame:
    nodes:       List[Node]    = field(default_factory=list)
    elements:    List[Element] = field(default_factory=list)
    support_ids: List[int]     = field(default_factory=list)
    lift_ids:    List[int]     = field(default_factory=list)

    def add_node(self, x, y, z, bc=None):
        n = Node(id=len(self.nodes), x=x, y=y, z=z, bc=bc or [False]*6)
        self.nodes.append(n); return n

    def add_el(self, ni, nj, sec, label=""):
        e = Element(id=len(self.elements), ni=ni, nj=nj, sec=sec, label=label)
        self.elements.append(e); return e

    def assign_dofs(self):
        for i, n in enumerate(self.nodes): n.dof = list(range(6*i, 6*i+6))

    def ndof(self): return 6 * len(self.nodes)

    def summary(self):
        return {"nodes": len(self.nodes), "elements": len(self.elements),
                "supports": len(self.support_ids), "lift_pts": len(self.lift_ids),
                "total_dof": self.ndof()}


def build_frame(config: dict) -> Frame:
    fr = Frame()

    # Dimensions
    L  = float(config['geometry']['length_mm'])        # 2800
    W  = float(config['geometry']['width_mm'])         # 1610
    Hl = float(config['geometry']['height_lower_mm'])  # 820
    Hu = float(config['geometry']['height_upper_mm'])  # 950
    H  = Hl + Hu                                       # 1770

    uc_xs   = config['geometry']['uc_beam_x_positions']        # [450, 2350]
    side_xs = config['geometry']['side_panel_intermediate_x']  # [900, 1800]

    # Sections
    s_col = SECTIONS[config['sections']['column']]
    s_run = SECTIONS[config['sections']['base_runner']]
    s_mid = SECTIONS[config['sections']['mid_rail']]
    s_top = SECTIONS[config['sections']['top_rail']]
    s_uc  = SECTIONS[config['sections']['uc_beam']]

    # Node deduplication helper
    _nmap = {}
    def N(x, y, z, bc=None):
        key = (round(x,1), round(y,1), round(z,1))
        if key not in _nmap:
            _nmap[key] = fr.add_node(x, y, z, bc=bc)
        return _nmap[key]

    PIN = [True, True, True, False, False, False]

    # ── BASE LEVEL (y=0) ──────────────────────────────────────────────────
    # Corner nodes — pinned supports
    b00 = N(0, 0, 0, bc=PIN); fr.support_ids.append(b00.id)
    b01 = N(0, 0, W, bc=PIN); fr.support_ids.append(b01.id)
    b10 = N(L, 0, 0, bc=PIN); fr.support_ids.append(b10.id)
    b11 = N(L, 0, W, bc=PIN); fr.support_ids.append(b11.id)

    # All intermediate X positions on base runners
    inner_xs = sorted(set(uc_xs + side_xs))  # [450, 900, 1800, 2350]

    bz0 = [b00] + [N(x, 0, 0) for x in inner_xs] + [b10]
    bz1 = [b01] + [N(x, 0, W) for x in inner_xs] + [b11]

    # Base runners (longitudinal, both Z faces)
    for i in range(len(bz0)-1):
        fr.add_el(bz0[i], bz0[i+1], s_run, "BaseRun")
        fr.add_el(bz1[i], bz1[i+1], s_run, "BaseRun")

    # Base cross-beams (transverse, at x=0 and x=L only)
    fr.add_el(b00, b01, s_col, "BaseCross")
    fr.add_el(b10, b11, s_col, "BaseCross")

    # ── MID-RAIL LEVEL (y=Hl=820) ─────────────────────────────────────────
    m00 = N(0, Hl, 0); m01 = N(0, Hl, W)
    m10 = N(L, Hl, 0); m11 = N(L, Hl, W)

    mz0 = [m00] + [N(x, Hl, 0) for x in inner_xs] + [m10]
    mz1 = [m01] + [N(x, Hl, W) for x in inner_xs] + [m11]

    # Mid-rails (longitudinal, both Z faces)
    for i in range(len(mz0)-1):
        fr.add_el(mz0[i], mz0[i+1], s_mid, "MidRail")
        fr.add_el(mz1[i], mz1[i+1], s_mid, "MidRail")

    # Mid cross-beams (transverse, at x=0 and x=L)
    fr.add_el(m00, m01, s_mid, "MidCross")
    fr.add_el(m10, m11, s_mid, "MidCross")

    # UC deck cross-beams (transverse, at x=450 and x=2350)
    for xuc in uc_xs:
        fr.add_el(N(xuc, Hl, 0), N(xuc, Hl, W), s_uc, "UCBeam")

    # ── TOP LEVEL (y=H=1770) ──────────────────────────────────────────────
    t00 = N(0, H, 0); t01 = N(0, H, W)
    t10 = N(L, H, 0); t11 = N(L, H, W)

    # Top rails (longitudinal)
    fr.add_el(t00, t10, s_top, "TopRail")
    fr.add_el(t01, t11, s_top, "TopRail")

    # Top cross-beams (transverse)
    fr.add_el(t00, t01, s_top, "TopCross")
    fr.add_el(t10, t11, s_top, "TopCross")

    # ── VERTICAL MEMBERS ──────────────────────────────────────────────────
    # Corner columns — full height, split at mid-rail
    for b, m, t in [(b00,m00,t00),(b01,m01,t01),(b10,m10,t10),(b11,m11,t11)]:
        fr.add_el(b, m, s_col, "Col-Lower")
        fr.add_el(m, t, s_col, "Col-Upper")

    # Side-panel intermediate verticals — base to mid-rail only (per drawing)
    for xv in side_xs:
        for z in [0, W]:
            fr.add_el(N(xv, 0, z), N(xv, Hl, z), s_mid, "SideVert")

    # ── LIFT POINTS ───────────────────────────────────────────────────────
    fr.lift_ids = [t00.id, t01.id, t10.id, t11.id]

    fr.assign_dofs()
    return fr
