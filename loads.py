import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from geometry import Frame, Node, SECTIONS

@dataclass
class FrameLoading:
    """User-defined loads on the frame."""
    payload_kN: float = 50.0             
    payload_cg: Tuple = (1400.0, 200.0, 805.0)  
    deck_plate_thk_mm: float = 6.0
    forklift_dynamic_factor: float = 1.40
    lift_DAF: float = 1.15            
    sling_angle_deg: float = 60.0
    n_stack: int = 1
    stack_frame_weight_kN: float = 25.0
    
    @property
    def deck_plate_weight_kN(self):
        """
        The report tool expects this attribute. 
        We calculate it as a placeholder here; the actual FEA uses the 
        dynamic calculation in build_load_cases.
        """
        # Approximate: (Avg Area 3m x 1.6m) * thickness * density
        # This is just for the 'Input Summary' table in the PDF.
        approx_area = 4.5 # m2
        return approx_area * (self.deck_plate_thk_mm / 1000) * 7850 * 9.81 / 1000

    @property
    def sling_tension_factor(self):
        theta = np.radians(self.sling_angle_deg)
        return 1.0 / np.cos(theta)

@dataclass
class PointLoad:
    node_id: int
    Fx: float = 0.0; Fy: float = 0.0; Fz: float = 0.0
    Mx: float = 0.0; My: float = 0.0; Mz: float = 0.0
    description: str = ""
    def vector(self): return np.array([self.Fx, self.Fy, self.Fz, self.Mx, self.My, self.Mz])

@dataclass
class LoadCase:
    symbol: str; name: str; description: str
    loads: List[PointLoad] = field(default_factory=list)
    def add(self, pl): self.loads.append(pl)
    def total_Fy(self): return sum(l.Fy for l in self.loads)

@dataclass
class Combination:
    name: str; description: str; factors: Dict[str, float]
    limit_state: str; design_situation: str

COMBINATIONS = [
    Combination("ULS-1", "Self-weight dominant", {"SW": 1.35}, "ULS", "persistent"),
    Combination("ULS-2", "SW + Equipment", {"SW": 1.35, "EQUIP": 1.50}, "ULS", "persistent"),
    Combination("ULS-3", "Transport", {"SW": 1.35, "EQUIP": 1.05, "FORK": 1.50}, "ULS", "transport"),
    Combination("ULS-4", "Lifting", {"SW": 1.35, "LIFT": 1.50}, "ULS", "lifting"),
    Combination("ULS-5", "Stacking", {"SW": 1.35, "EQUIP": 1.05, "STACK": 1.50}, "ULS", "stacking"),
    Combination("SLS-1", "SLS Persistent", {"SW": 1.0, "EQUIP": 1.0}, "SLS", "persistent"),
    Combination("SLS-2", "SLS Lifting", {"SW": 1.0, "LIFT": 1.0}, "SLS", "lifting"),
]

def build_load_cases(frame: Frame, data: FrameLoading) -> Dict[str, LoadCase]:
    cases: Dict[str, LoadCase] = {}
    
    # 1. ESTABLISH GEOMETRIC BOUNDS
    x_max = max(n.x for n in frame.nodes)
    z_max = max(n.z for n in frame.nodes)
    y_max = max(n.y for n in frame.nodes)
    y_min = min(n.y for n in frame.nodes)

    # 2. SW - SELF WEIGHT
    sw = LoadCase("SW", "Self-Weight", "Structural steel + Deck plate")
    for el in frame.elements:
        w_kN = el.sec.weight_per_m * (el.L / 1000) / 1000
        for nid in [el.ni.id, el.nj.id]:
            sw.add(PointLoad(nid, Fy=-w_kN/2))
            
    area = (x_max * z_max) / 1e6
    dp_kN = area * (data.deck_plate_thk_mm / 1000) * 7850 * 9.81 / 1000
    top_nodes = [n for n in frame.nodes if abs(n.y - y_max) < 10]
    if top_nodes:
        for n in top_nodes:
            sw.add(PointLoad(n.id, Fy=-dp_kN/len(top_nodes)))
    cases["SW"] = sw

    # 3. EQUIP - EQUIPMENT LOAD
    # Equipment sits on the DECK (mid-rail level, y=Hl).
    # Distribute over the UC beam nodes and mid-rail nodes at that level,
    # excluding the corner columns (which are structural, not deck nodes).
    equip = LoadCase("EQUIP", "Equipment", "Compressor weight on deck (y=mid-rail)")
    y_deck = y_min + (y_max - y_min) * 0.3  # rough mid-level threshold
    # Find all nodes between base and top (i.e. at mid-rail level ~y=820)
    # More robust: find the second distinct y level
    y_levels = sorted(set(round(n.y, 0) for n in frame.nodes))
    y_mid = y_levels[1] if len(y_levels) >= 3 else y_max  # second level = mid-rail
    deck_nodes = [n for n in frame.nodes if abs(n.y - y_mid) < 10]
    if deck_nodes:
        f_per_node = -data.payload_kN / len(deck_nodes)
        for n in deck_nodes:
            equip.add(PointLoad(n.id, Fy=f_per_node))
    else:
        # fallback
        for nid in frame.support_ids:
            equip.add(PointLoad(nid, Fy=-data.payload_kN / len(frame.support_ids)))
    cases["EQUIP"] = equip

    # --- THE MISSING LINE: Define total weight here ---
    total_static_wt = abs(sw.total_Fy()) + abs(equip.total_Fy())
    # --------------------------------------------------

    # 4. FORK - FORKLIFT HANDLING
    # The forklift applies an inertial (dynamic) load to the whole frame mass.
    # DAF increases the effective gravity — model as downward load on all mass nodes,
    # scaled by (DAF - 1) extra gravity, distributed proportional to self-weight.
    # The actual support reactions from the forks are the boundary conditions, not loads.
    fork = LoadCase("FORK", "Forklift", "Dynamic inertial amplification (DAF on frame mass)")
    # Extra inertial load = (DAF - 1) * total_static_wt, applied downward to all nodes
    # proportional to their self-weight contribution (reuse SW load vectors, scaled)
    extra_factor = data.forklift_dynamic_factor - 1.0  # e.g. 0.40 for DAF=1.40
    for pl in sw.loads:
        fork.add(PointLoad(pl.node_id, Fy=pl.Fy * extra_factor))
    for pl in equip.loads:
        fork.add(PointLoad(pl.node_id, Fy=pl.Fy * extra_factor))
    # Also add a horizontal traction load at the base (10% of total weight)
    traction = total_static_wt * data.forklift_dynamic_factor * 0.10
    targets = frame.support_ids if frame.support_ids else [n.id for n in frame.nodes if n.y == y_min][:4]
    for nid in targets:
        fork.add(PointLoad(nid, Fx=traction / len(targets)))
    cases["FORK"] = fork

    # 5. LIFT - CRANE (Bottom Lug Logic)
    lift = LoadCase("LIFT", "Lifting", "Bottom lug tension + crushing")
    total_lift_f = total_static_wt * data.lift_DAF
    
    lift_nodes = [n for n in frame.nodes if abs(n.y - y_min) < 10 and 
                 (abs(n.x) < 10 or abs(n.x - x_max) < 10) and 
                 (abs(n.z) < 10 or abs(n.z - z_max) < 10)]
    frame.lift_ids = [n.id for n in lift_nodes]

    theta = np.radians(data.sling_angle_deg)
    tension_per_leg = (total_lift_f / 4) * data.sling_tension_factor
    fy_up = tension_per_leg * np.cos(theta)
    fh_in = tension_per_leg * np.sin(theta)

    for nid in frame.lift_ids[:4]:
        n = frame.nodes[nid] # Faster lookup
        sx = 1.0 if n.x > (x_max/2) else -1.0
        sz = 1.0 if n.z > (z_max/2) else -1.0
        lift.add(PointLoad(n.id, Fy=fy_up, Fx=-sx*fh_in*0.707, Fz=-sz*fh_in*0.707))
    cases["LIFT"] = lift

    # 6. STACK - STACKING
    stack = LoadCase("STACK", "Stacking", "Load from frame above")
    stack_total = data.n_stack * data.stack_frame_weight_kN
    top_corners = [n for n in frame.nodes if abs(n.y - y_max) < 10 and 
                  (abs(n.x) < 10 or abs(n.x - x_max) < 10) and 
                  (abs(n.z) < 10 or abs(n.z - z_max) < 10)]
    for n in top_corners:
        stack.add(PointLoad(n.id, Fy=-stack_total / 4))
    cases["STACK"] = stack

    return cases