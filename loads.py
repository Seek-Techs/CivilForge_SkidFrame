"""
loads.py  —  Load Cases & Combinations for Lifting/Transport Frame
Per: EN 1990:2002, EN 1993-1-1, EN 13155 (lifting frames), DNV-ST-N001

Load cases:
  SW    — Steel self-weight
  EQUIP — Equipment/payload on deck plate
  FORK  — Forklift handling (dynamic impact)
  LIFT  — Crane lifting from top padeyes
  STACK — Stacking of frames on top

Design situations:
  ULS   — Ultimate Limit State (strength)
  SLS   — Serviceability Limit State (deflection)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from geometry import Frame, Node, SECTIONS


# ─────────────────────────────────────────────────────────────────────────────
# PAYLOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class FrameLoading:
    """User-defined loads on the frame."""
    # Equipment / payload on deck
    payload_kN: float = 50.0             # kN — total equipment on deck plate
    payload_cg: Tuple = (1400.0, 200.0, 805.0)  # CG of payload (mm)

    # Deck plate self-weight (6mm S355, 2800×1610 area)
    deck_plate_thk_mm: float = 6.0
    deck_plate_area_m2: float = (2800 * 1610) / 1e6   # 4.508 m²

    # Forklift
    # EN 1993-1-6 / ISO 10816: dynamic factor φ for forklift = 1.4 (smooth floor)
    # Forklift enters from X=0 or X=2800 end; load applied at pocket centroids
    forklift_dynamic_factor: float = 1.40
    # Fork pocket positions: 340mm wide, centred at z=805mm, at y=0 (base level)
    fork_pocket_y: float = 100.0    # midheight of runner (mm) — approx

    # Crane lifting — DNV-ST-N001 §5.2
    # Dynamic amplification factor (DAF): minimum 1.30 for offshore, 1.10 onshore
    lift_DAF: float = 1.15            # onshore crane, smooth pick
    # Sling angle from vertical (degrees) — conservative 60° typical
    sling_angle_deg: float = 60.0

    # Stacking
    # Number of frames stacked on top of this one
    n_stack: int = 1
    stack_frame_weight_kN: float = 25.0   # estimated weight of one frame

    @property
    def deck_plate_weight_kN(self):
        """Self-weight of 6mm deck plate."""
        vol = self.deck_plate_area_m2 * (self.deck_plate_thk_mm / 1000)
        return vol * 7850 * 9.81 / 1000   # kN

    @property
    def sling_tension_factor(self):
        """Sling tension / vertical load per rope — accounts for angle."""
        theta = np.radians(self.sling_angle_deg)
        return 1.0 / np.cos(theta)   # = 1/cos(θ) ≥ 1.0


# ─────────────────────────────────────────────────────────────────────────────
# POINT LOAD
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class PointLoad:
    node_id:     int
    Fx: float = 0.0   # kN  (global X)
    Fy: float = 0.0   # kN  (global Y — positive = up)
    Fz: float = 0.0   # kN
    Mx: float = 0.0   # kN·m
    My: float = 0.0   # kN·m
    Mz: float = 0.0   # kN·m
    description: str = ""

    def vector(self): return np.array([self.Fx, self.Fy, self.Fz,
                                       self.Mx, self.My, self.Mz])


# ─────────────────────────────────────────────────────────────────────────────
# LOAD CASE
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class LoadCase:
    symbol:      str
    name:        str
    description: str
    loads:       List[PointLoad] = field(default_factory=list)

    def add(self, pl): self.loads.append(pl)
    def total_Fy(self): return sum(abs(l.Fy) for l in self.loads)


# ─────────────────────────────────────────────────────────────────────────────
# EN 1990 LOAD COMBINATIONS
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Combination:
    name:             str
    description:      str
    factors:          Dict[str, float]   # {symbol: γ_factor}
    limit_state:      str                # "ULS" or "SLS"
    design_situation: str                # "persistent", "lifting", "transport", "stacking"


# EN 1990 Table A1.2(B) — STR/GEO combinations
COMBINATIONS = [
    # ── ULS ──────────────────────────────────────────────────────────────────
    Combination("ULS-1", "EN 1990 6.10a — Self-weight dominant",
                {"SW": 1.35},
                "ULS", "persistent"),

    Combination("ULS-2", "EN 1990 6.10b — SW + Equipment",
                {"SW": 1.35, "EQUIP": 1.50},
                "ULS", "persistent"),

    Combination("ULS-3", "EN 1990 — SW + Forklift (governing transport)",
                {"SW": 1.35, "EQUIP": 1.05, "FORK": 1.50},
                "ULS", "transport"),

    Combination("ULS-4", "EN 1990 / EN 13155 — Lifting (SW + LIFT)",
                {"SW": 1.35, "LIFT": 1.50},
                "ULS", "lifting"),

    Combination("ULS-5", "EN 1990 — SW + Equipment + Stacking",
                {"SW": 1.35, "EQUIP": 1.05, "STACK": 1.50},
                "ULS", "stacking"),

    # ── SLS ──────────────────────────────────────────────────────────────────
    Combination("SLS-1", "EN 1990 SLS Characteristic — SW + Equipment",
                {"SW": 1.0, "EQUIP": 1.0},
                "SLS", "persistent"),

    Combination("SLS-2", "EN 1990 SLS Characteristic — Lifting",
                {"SW": 1.0, "LIFT": 1.0},
                "SLS", "lifting"),
]


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def nearest_node(frame: Frame, x, y, z) -> Node:
    best, bd = frame.nodes[0], 1e18
    for n in frame.nodes:
        d = (n.x-x)**2 + (n.y-y)**2 + (n.z-z)**2
        if d < bd: best, bd = n, d
    return best


def distribute_to_4_nodes(frame: Frame, cx, cy, cz,
                           Fy_total: float, desc: str) -> List[PointLoad]:
    """
    Distribute a vertical load to the 4 nearest nodes (inverse-distance weighting).
    Simulates rigid base-plate load spreading.
    """
    dists = sorted(
        [(np.sqrt((n.x-cx)**2 + (n.z-cz)**2) + 1e-6, n)
         for n in frame.nodes if abs(n.y - cy) < 300],
        key=lambda x: x[0])[:4]

    inv  = [1/d for d,_ in dists]
    tot  = sum(inv)
    return [PointLoad(n.id, Fy=Fy_total*w/tot, description=desc)
            for (d,n), w in zip(dists, inv)]


# ─────────────────────────────────────────────────────────────────────────────
# LOAD CASE BUILDERS
# ─────────────────────────────────────────────────────────────────────────────
def build_load_cases(frame: Frame, data: FrameLoading) -> Dict[str, LoadCase]:
    cases: Dict[str, LoadCase] = {}

    # ── SW — Self-weight ─────────────────────────────────────────────────────
    sw = LoadCase("SW", "Self-Weight",
                  "Steel self-weight of all structural members + deck plate")
    for el in frame.elements:
        w_kN = el.sec.weight_per_m * (el.L / 1000) / 1000   # kN total element
        for n in [el.ni, el.nj]:
            sw.add(PointLoad(n.id, Fy=-w_kN/2, description=f"SW el{el.id}"))
    # Deck plate
    dp_kN = data.deck_plate_weight_kN
    # Distribute to top-frame nodes
    top_nodes = [n for n in frame.nodes
                 if abs(n.y - 1770) < 10 or abs(n.y - 820) < 10]
    if top_nodes:
        per_node = -dp_kN / len(top_nodes)
        for n in top_nodes:
            sw.add(PointLoad(n.id, Fy=per_node, description="Deck plate SW"))
    cases["SW"] = sw

    # ── EQUIP — Equipment / payload ─────────────────────────────────────────
    equip = LoadCase("EQUIP", "Equipment Load",
                     f"Payload on deck: {data.payload_kN} kN, CG at "
                     f"({data.payload_cg[0]:.0f}, {data.payload_cg[1]:.0f}, {data.payload_cg[2]:.0f}) mm")
    cx, cy, cz = data.payload_cg
    for pl in distribute_to_4_nodes(frame, cx, 0, cz, -data.payload_kN, "Payload"):
        equip.add(pl)
    cases["EQUIP"] = equip

    # ── FORK — Forklift handling ─────────────────────────────────────────────
    # EN 1993-1-6 φ=1.40 dynamic factor
    # Forks enter along X-axis, pockets at z = ~805mm (centreline), y=0
    # Load applied at 4 base nodes (2 on each rail) — represents fork reaction
    fork = LoadCase("FORK", "Forklift Handling",
                    f"Dynamic forklift load, φ = {data.forklift_dynamic_factor}. "
                    f"Forks along X-axis, pockets @ y=0")
    # Total weight being lifted = SW + EQUIP
    sw_steel_kN = sum(
        el.sec.weight_per_m * (el.L / 1000) / 1000
        for el in frame.elements)
    total_fork_kN = (sw_steel_kN + data.payload_kN +
                     data.deck_plate_weight_kN) * data.forklift_dynamic_factor

    # Reaction at 4 corner base nodes (where pockets are)
    for nid in frame.support_ids[:4]:
        n = frame.nodes[nid]
        fork.add(PointLoad(n.id,
                           Fy=total_fork_kN / 4,   # upward reaction from ground
                           description=f"Fork reaction node {nid}"))
    # Also apply inertia (horizontal) — 0.3g lateral per forklift code
    horiz_kN = total_fork_kN * 0.30 / 4
    for nid in frame.support_ids[:4]:
        fork.add(PointLoad(nid, Fx=horiz_kN,
                           description="Fork horizontal inertia"))
    cases["FORK"] = fork

    # ── LIFT — Crane lifting ─────────────────────────────────────────────────
    lift = LoadCase("LIFT", "Crane Lifting",
                    f"Crane lift from 4 top corner padeyes. "
                    f"DAF={data.lift_DAF}, sling angle={data.sling_angle_deg}°")
    total_lift_kN = (sw_steel_kN + data.payload_kN +
                     data.deck_plate_weight_kN) * data.lift_DAF
    # Sling tension per leg (4 legs)
    sling_T = total_lift_kN * data.sling_tension_factor / 4
    # Resolve into vertical + horizontal (inward compression on frame)
    theta = np.radians(data.sling_angle_deg)
    Fy_per = sling_T * np.cos(theta)    # upward per lift point
    Fh_per = sling_T * np.sin(theta)    # horizontal inward

    # Lift point positions (corners at x=0,2800, z=0,1610)
    lift_corners = [
        (0,    0),    # near-left
        (2800, 0),    # near-right
        (0,    1610), # far-left
        (2800, 1610), # far-right
    ]
    for i, nid in enumerate(frame.lift_ids[:4]):
        n = frame.nodes[nid]
        cx_sign = 1.0 if n.x > 1400 else -1.0   # inward
        cz_sign = 1.0 if n.z > 805  else -1.0
        lift.add(PointLoad(n.id,
                           Fy=Fy_per,
                           Fx=-cx_sign * Fh_per * np.sin(np.radians(45)),
                           Fz=-cz_sign * Fh_per * np.cos(np.radians(45)),
                           description=f"Lift point {nid}"))
    cases["LIFT"] = lift

    # ── STACK — Stacking load ────────────────────────────────────────────────
    stack = LoadCase("STACK", "Stacking Load",
                     f"{data.n_stack} frame(s) stacked on top: "
                     f"{data.n_stack} × {data.stack_frame_weight_kN} kN")
    stack_total = data.n_stack * data.stack_frame_weight_kN
    # Applied downward at 4 top corner columns
    for i, nid in enumerate(frame.lift_ids[:4]):
        stack.add(PointLoad(nid, Fy=-stack_total / 4,
                            description=f"Stack load corner {nid}"))
    cases["STACK"] = stack

    return cases
