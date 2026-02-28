import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict



@dataclass
class Section:
    name: str; A: float; Ix: float; Iy: float; J: float
    Wpl_x: float; Wpl_y: float; h: float; b: float; t: float
    E: float = 210000.0; G: float = 81000.0; fy: float = 355.0; fu: float = 510.0

    @property
    def weight_per_m(self): 
        return self.A * 1e-6 * 7850 * 9.81 / 1000 # kN/m

    @property
    def i_x(self): 
        """Radius of gyration about x-axis (mm)"""
        return np.sqrt(self.Ix / self.A) if self.A > 0 else 0

    @property
    def i_y(self): 
        """Radius of gyration about y-axis (mm)"""
        return np.sqrt(self.Iy / self.A) if self.A > 0 else 0

SECTIONS: Dict[str, Section] = {
"SHS100x100x6": Section("SHS 100×100×6", A=2199, Ix=2.769e6, Iy=2.769e6, J=4.388e6, Wpl_x=63200, Wpl_y=63200, h=100, b=100, t=6),
"SHS80x80x6":   Section("SHS 80×80×6",   A=1699, Ix=1.352e6, Iy=1.352e6, J=2.143e6, Wpl_x=39800, Wpl_y=39800, h=80, b=80, t=6),
"SHS200x100x6": Section("SHS 200×100×6", A=3480, Ix=1.282e7, Iy=4.068e6, J=8.220e6, Wpl_x=147700, Wpl_y=92200, h=200, b=100, t=6),
"RHS200x100x6": Section("RHS 200×100×6", A=3480, Ix=1.282e7, Iy=4.068e6, J=8.220e6, Wpl_x=147700, Wpl_y=92200, h=200, b=100, t=6),
"UC100x50x5":   Section("UC 100x50x5",   A=1380, Ix=1.550e6, Iy=2.09e5, J=8.30e4, Wpl_x=35800, Wpl_y=10200, h=100, b=50, t=5),
}

@dataclass
class Node:
    id: int; x: float; y: float; z: float
    bc: List[bool] = field(default_factory=lambda: [False]*6)
    dof: List[int] = field(default_factory=lambda: [-1]*6)
    def coords(self): return np.array([self.x, self.y, self.z])

@dataclass
class Element:
    id: int
    ni: Node
    nj: Node
    sec: Section
    label: str = ""

    def __post_init__(self):
        self.L = np.linalg.norm(self.nj.coords() - self.ni.coords())

    def _get_rotation_matrix(self):
        lx = (self.nj.coords() - self.ni.coords()) / self.L
        # Handle vertical members (columns) vs horizontal members (runners)
        ref = np.array([0., 0., 1.]) if abs(lx[1]) > 0.9 else np.array([0., 1., 0.])
        ly = np.cross(ref, lx); ly /= np.linalg.norm(ly)
        lz = np.cross(lx, ly)
        R = np.array([lx, ly, lz])
        T = np.zeros((12, 12))
        for i in range(4): T[3*i:3*i+3, 3*i:3*i+3] = R
        return T

    def T12(self):
        return self._get_rotation_matrix()

    def k_local(self):
        s = self.sec; L = self.L
        E, G, A, Ix, Iy, J = s.E, s.G, s.A, s.Ix, s.Iy, s.J
        k = np.zeros((12,12))
        ea, gj = E * A / L, G * J / L
        # Axial/Torsion
        k[0,0]=k[6,6]=ea; k[0,6]=k[6,0]=-ea
        k[3,3]=k[9,9]=gj; k[3,9]=k[9,3]=-gj
        # Major axis bending (Ix)
        k[1,1]=k[7,7]=12*E*Ix/L**3; k[1,7]=k[7,1]=-12*E*Ix/L**3
        k[1,5]=k[5,1]=k[1,11]=k[11,1]=6*E*Ix/L**2
        k[7,5]=k[5,7]=k[7,11]=k[11,7]=-6*E*Ix/L**2
        k[5,5]=k[11,11]=4*E*Ix/L; k[5,11]=k[11,5]=2*E*Ix/L
        # Minor axis bending (Iy)
        k[2,2]=k[8,8]=12*E*Iy/L**3; k[2,8]=k[8,2]=-12*E*Iy/L**3
        k[2,4]=k[4,2]=-6*E*Iy/L**2; k[2,10]=k[10,2]=6*E*Iy/L**2
        k[8,4]=k[4,8]=6*E*Iy/L**2; k[8,10]=k[10,8]=-6*E*Iy/L**2
        k[4,4]=k[10,10]=4*E*Iy/L; k[4,10]=k[10,4]=2*E*Iy/L
        return k

    def k_global(self):
        T = self.T12()
        return T.T @ self.k_local() @ T

# ─────────────────────────────────────────────────────────────────────────────
# 2. SOLVER LOGIC (The Equilibrium Fix)
# ─────────────────────────────────────────────────────────────────────────────

def solve_frame(frame, load_case):
    ndof = frame.ndof()
    K_global = np.zeros((ndof, ndof))
    F_global = np.zeros(ndof)

    # 1. Assemble Global Stiffness
    for el in frame.elements:
        ke = el.k_global()
        dofs = el.ni.dof + el.nj.dof
        for i in range(12):
            for j in range(12):
                K_global[dofs[i], dofs[j]] += ke[i, j]

    # 2. Apply Loads
    for pl in load_case.loads:
        dof_start = pl.node_id * 6
        F_global[dof_start:dof_start+6] += pl.vector()

    # 3. Boundary Conditions (Partitioning)
    free_dofs = [n.dof[i] for n in frame.nodes for i in range(6) if not n.bc[i]]
    support_dofs = [n.dof[i] for n in frame.nodes for i in range(6) if n.bc[i]]

    K_ff = K_global[np.ix_(free_dofs, free_dofs)]
    F_f = F_global[free_dofs]
    
    # Solve displacements
    u_free = np.linalg.solve(K_ff, F_f)
    u_global = np.zeros(ndof)
    u_global[free_dofs] = u_free

    # 4. Reaction Recovery (Crucial Step)
    # R = K * u - F
    reactions_full = K_global @ u_global - F_global
    
    # Sum of vertical reactions (Ry is index 1, 7, 13...)
    total_Ry = sum(reactions_full[d] for d in support_dofs if d % 6 == 1)
    
    return u_global, total_Ry

@dataclass
class Frame:
    nodes:    List[Node]    = field(default_factory=list)
    elements: List[Element] = field(default_factory=list)
    support_ids: List[int]     = field(default_factory=list)
    lift_ids:    List[int]     = field(default_factory=list)

    def add_node(self, x, y, z, bc=None):
        n = Node(id=len(self.nodes), x=x, y=y, z=z, bc=bc or [False]*6)
        self.nodes.append(n); return n

    def add_el(self, ni, nj, sec_obj, label=""):
        e = Element(id=len(self.elements), ni=ni, nj=nj, sec=sec_obj, label=label)
        self.elements.append(e); return e

    def assign_dofs(self):
        for i, n in enumerate(self.nodes): n.dof = list(range(6*i, 6*i+6))
    
    def ndof(self): return 6 * len(self.nodes)

    def summary(self):
        return {
            "nodes": len(self.nodes), 
            "elements": len(self.elements), 
            "supports": len(self.support_ids),
            "lift_pts": len(self.lift_ids),
            "total_dof": self.ndof()
        }

# ─────────────────────────────────────────────────────────────────────────────
# GEOMETRY GENERATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def build_frame(config: dict) -> Frame:
    fr = Frame()

    # 1. ASSIGN SECTIONS FIRST (Prevents UnboundLocalError)
    sec_col = SECTIONS[config['sections']['columns']]
    sec_run = SECTIONS[config['sections']['runners_long']]
    sec_mid = SECTIONS[config['sections']['mid_rails']]

    # 2. LOAD GRIDS
    gx = config['geometry']['grid_x']
    gy = config['geometry']['grid_y']
    gz = config['geometry']['grid_z']
    L, W = gx[-1], gz[-1]

    # 3. CREATE NODES
    nodes = {}
    for xi, x in enumerate(gx):
        for yi, y in enumerate(gy):
            for zi, z in enumerate(gz):
                is_base = (yi == 0)
                is_corner = (xi == 0 or xi == len(gx)-1) and (zi == 0 or zi == len(gz)-1)
                
                # Pinned base at corners
                bc = [True, True, True, False, False, False] if (is_base and is_corner) else [False]*6
                n = fr.add_node(x, y, z, bc=bc)
                nodes[(xi, yi, zi)] = n
                
                if is_base and is_corner:
                    fr.support_ids.append(n.id)
                    fr.lift_ids.append(n.id) 

    # 4. SPECIAL NODES (Mid-spans for runners)
    base_mid_z0 = fr.add_node(L/2, 0.0, 0.0)
    base_mid_z1 = fr.add_node(L/2, 0.0, W)

    # 5. CONNECT COLUMNS (Unified Logic)
    col_map = config['layout_rules']['column_map']
    for rule in col_map:
        xi, col_type = rule['xi'], rule['type']
        for zi in range(len(gz)):
            # Lower Column (Always)
            fr.add_el(nodes[(xi, 0, zi)], nodes[(xi, 1, zi)], sec_col, "Col-Lower")
            # Upper Column (If full)
            if col_type == "full":
                fr.add_el(nodes[(xi, 1, zi)], nodes[(xi, 2, zi)], sec_col, "Col-Upper")

    # 6. CONNECT RAILS (Longitudinal X-Direction)
    for zi in range(len(gz)):
        # Base Runners
        mid_node = base_mid_z0 if zi == 0 else base_mid_z1
        fr.add_el(nodes[(0, 0, zi)], nodes[(1, 0, zi)], sec_run, "BaseRun-1")
        fr.add_el(nodes[(1, 0, zi)], mid_node, sec_run, "BaseRun-2")
        fr.add_el(mid_node, nodes[(2, 0, zi)], sec_run, "BaseRun-3")
        fr.add_el(nodes[(2, 0, zi)], nodes[(3, 0, zi)], sec_run, "BaseRun-4")

        # Upper Rails
        for xi in range(len(gx)-1):
            # Mid-Rail
            if xi < (len(gx) - 2):
                fr.add_el(nodes[(xi, 1, zi)], nodes[(xi+1, 1, zi)], sec_mid, "MidRail-Long")
            # Top-Rail
            fr.add_el(nodes[(xi, 2, zi)], nodes[(xi+1, 2, zi)], sec_col, "TopRail-Long")

    # 7. TRANSVERSE MEMBERS (Width Z-Direction)
    for xi in range(len(gx)):
        fr.add_el(nodes[(xi, 0, 0)], nodes[(xi, 0, 1)], sec_run, "Base-Cross")
        fr.add_el(nodes[(xi, 1, 0)], nodes[(xi, 1, 1)], sec_mid, "Mid-Cross")
        if xi == 0 or xi == (len(gx)-1):
            fr.add_el(nodes[(xi, 2, 0)], nodes[(xi, 2, 1)], sec_col, "Top-Cross-Beam")

    fr.assign_dofs()
    return fr