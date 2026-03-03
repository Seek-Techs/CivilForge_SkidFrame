"""
analysis.py  —  3D Direct Stiffness Method Solver
Assembles [K]{d}={F}, applies pinned BCs via partitioning,
recovers element forces and support reactions.
"""

import numpy as np
from scipy import linalg
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from geometry import Frame, Element
from loads import LoadCase, Combination, PointLoad


# ─────────────────────────────────────────────────────────────────────────────
# RESULT CONTAINERS
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class ElemResult:
    eid:   int
    label: str
    L_mm:  float
    sec:   str
    # Internal forces (at critical end, from local stiffness recovery)
    N:     float = 0.0   # kN  axial (+ tension)
    Vy:    float = 0.0   # kN  shear y
    Vz:    float = 0.0   # kN  shear z
    Mz:    float = 0.0   # kN·m bending strong axis
    My:    float = 0.0   # kN·m bending weak axis
    T:     float = 0.0   # kN·m torsion
    defl_mm: float = 0.0  # mid-span deflection estimate


@dataclass
class EnvelopeElemResult:
    """Per-element worst-case ULS forces enveloped across all ULS combinations."""
    eid:   int
    label: str
    L_mm:  float
    sec:   str
    N:     float = 0.0
    Vy:    float = 0.0
    Vz:    float = 0.0
    Mz:    float = 0.0
    My:    float = 0.0
    T:     float = 0.0
    defl_mm: float = 0.0
    gov_combo_N:  str = ""
    gov_combo_Mz: str = ""
    gov_combo_Vy: str = ""


@dataclass
class NodeResult:
    nid:   int
    ux:    float = 0.0   # mm
    uy:    float = 0.0   # mm
    uz:    float = 0.0   # mm
    rx:    float = 0.0   # rad
    ry:    float = 0.0   # rad
    rz:    float = 0.0   # rad
    Rx:    float = 0.0   # kN  reaction
    Ry:    float = 0.0   # kN
    Rz:    float = 0.0   # kN
    RMx:   float = 0.0   # kN·m
    RMy:   float = 0.0   # kN·m
    RMz:   float = 0.0   # kN·m


@dataclass
class ComboResult:
    combo_name: str
    node_results: Dict[int, NodeResult]
    elem_results: Dict[int, ElemResult]
    max_uy_mm:    float = 0.0
    max_uy_node:  int   = 0
    total_Ry_kN:  float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# SOLVER
# ─────────────────────────────────────────────────────────────────────────────
class Solver:

    def __init__(self, frame: Frame):
        self.frame = frame
        self.ndof  = frame.ndof()
        self._K:   np.ndarray = None

    def _assemble_K(self):
        K = np.zeros((self.ndof, self.ndof))
        for el in self.frame.elements:
            kg = el.k_global()
            dofs = el.ni.dof + el.nj.dof
            for a in range(12):
                for b in range(12):
                    K[dofs[a], dofs[b]] += kg[a, b]
        self._K = K

    def _assemble_F(self, lc: LoadCase) -> np.ndarray:
        """Assemble global force vector.
        Loads stored in kN / kN·m; stiffness matrix is in N / N·mm.
        Convert: forces * 1000 (kN->N), moments * 1e6 (kN·m->N·mm).
        """
        F = np.zeros(self.ndof)
        for pl in lc.loads:
            if pl.node_id >= len(self.frame.nodes): continue
            d = self.frame.nodes[pl.node_id].dof
            v = pl.vector()
            for i in range(3):
                F[d[i]] += v[i] * 1000.0      # kN -> N
            for i in range(3, 6):
                F[d[i]] += v[i] * 1.0e6       # kN·m -> N·mm
        return F

    def _bc_mask(self):
        free = np.ones(self.ndof, dtype=bool)
        for n in self.frame.nodes:
            for i, fix in enumerate(n.bc):
                if fix: free[n.dof[i]] = False
        return free

    def _solve(self, F: np.ndarray):
        free  = self._bc_mask()
        fixed = ~free
        Kff   = self._K[np.ix_(free, free)]
        Ff    = F[free]
        try:
            d_free = linalg.solve(Kff, Ff)
        except linalg.LinAlgError:
            d_free = np.linalg.lstsq(Kff, Ff, rcond=None)[0]
        d = np.zeros(self.ndof)
        d[free] = d_free
        # Reactions
        R = np.zeros(self.ndof)
        R[fixed] = (self._K @ d - F)[fixed]
        return d, R

    def _elem_forces(self, el: Element, d: np.ndarray) -> ElemResult:
        dofs   = el.ni.dof + el.nj.dof
        d_glob = d[dofs]
        T      = el.T12()
        d_loc  = T.T @ d_glob
        f_loc  = el.k_local() @ d_loc   # [N, Vy, Vz, Mx, My, Mz, ...]
        # Critical end
        N   = max(abs(f_loc[0]),  abs(f_loc[6]))
        Vy  = max(abs(f_loc[1]),  abs(f_loc[7]))
        Vz  = max(abs(f_loc[2]),  abs(f_loc[8]))
        T_  = max(abs(f_loc[3]),  abs(f_loc[9]))
        My  = max(abs(f_loc[4]),  abs(f_loc[10]))
        Mz  = max(abs(f_loc[5]),  abs(f_loc[11]))
        # Midspan deflection estimate (simply-supported approximation)
        # At this point N, Vy, Vz are in N; My, Mz, T_ are in N·mm
        # EI in N·mm² → defl result in mm
        L   = el.L  # mm
        EI  = el.sec.E * el.sec.Ix   # N·mm²
        defl = abs(Vy * L**3) / (48 * EI) if EI > 0 else 0.0   # mm
        return ElemResult(
            eid=el.id, label=el.label, L_mm=L, sec=el.sec.name,
            N=N/1000,    # N  → kN
            Vy=Vy/1000,  # N  → kN
            Vz=Vz/1000,  # N  → kN
            Mz=Mz/1e6,   # N·mm → kN·m
            My=My/1e6,   # N·mm → kN·m
            T=T_/1e6,    # N·mm → kN·m
            defl_mm=defl)

    def run_combination(self, combo: Combination,
                        cases: Dict[str, LoadCase]) -> ComboResult:
        if self._K is None: self._assemble_K()
        F = np.zeros(self.ndof)
        for sym, γ in combo.factors.items():
            if sym in cases:
                F += γ * self._assemble_F(cases[sym])
        d, R = self._solve(F)
        # Node results
        nr = {}
        for n in self.frame.nodes:
            dg = n.dof
            nr[n.id] = NodeResult(
                nid=n.id,
                ux=d[dg[0]], uy=d[dg[1]], uz=d[dg[2]],  # already in mm
                rx=d[dg[3]], ry=d[dg[4]], rz=d[dg[5]],
                Rx=R[dg[0]]/1000, Ry=R[dg[1]]/1000, Rz=R[dg[2]]/1000,
                RMx=R[dg[3]]/1e6, RMy=R[dg[4]]/1e6, RMz=R[dg[5]]/1e6)
        # Element results
        er = {el.id: self._elem_forces(el, d) for el in self.frame.elements}
        # Summary
        uys = [abs(v.uy) for v in nr.values()]
        max_uy = max(uys)
        max_node = list(nr.values())[uys.index(max_uy)].nid
        # Compute total vertical reaction from support nodes.
        # Fall back to all fixed-Ry nodes if support_ids not set (e.g. unit test frames).
        support_ids = self.frame.support_ids if self.frame.support_ids else [
            n.id for n in self.frame.nodes if len(n.bc) > 1 and n.bc[1]
        ]
        total_R = sum(nr[nid].Ry for nid in support_ids if nid in nr)

        # Hard equilibrium assertion: SigmaRy == -SigmaFy_applied (within 0.1%)
        # Catches unit/sign/assembly bugs immediately. Never silently wrong.
        total_Fy_applied = sum(
            gamma * (sum(pl.Fy for pl in cases[sym].loads) if sym in cases else 0.0)
            for sym, gamma in combo.factors.items()
        )
        expected_R = -total_Fy_applied
        # Only assert if vertical loads are significant (skip purely horizontal cases).
        total_F_mag = sum(
            abs(gamma) * sum(abs(pl.Fy) for pl in cases[sym].loads)
            for sym, gamma in combo.factors.items() if sym in cases
        )
        if total_F_mag < 0.01:  # no meaningful vertical load -- skip assertion
            return ComboResult(combo.name, nr, er, max_uy, max_node, total_R)
        mag = abs(expected_R)
        equil_err_pct = abs(total_R - expected_R) / mag * 100
        if equil_err_pct > 0.1:
            raise ValueError(
                f'[{combo.name}] Equilibrium FAILED  '
                f'SigmaRy={total_R:.4f} kN  expected={expected_R:.4f} kN  '
                f'error={equil_err_pct:.3f}% > 0.1%  '
                f'-- Check unit conversions and load case assembly.'
            )

        return ComboResult(combo.name, nr, er, max_uy, max_node, total_R)

    def run_all(self, combos, cases) -> Dict[str, ComboResult]:
        self._assemble_K()
        return {c.name: self.run_combination(c, cases) for c in combos}

    def envelope_uls(self, results):
        """
        Envelope worst-case forces per element across ALL ULS combinations.
        Returns dict {element_id: EnvelopeElemResult}.
        Replaces single-combo strength checking so ULS-4 lifting failures are caught.
        """
        uls_results = {n: r for n, r in results.items() if n.startswith('ULS')}
        if not uls_results:
            return {}
        envelope = {}
        for el in self.frame.elements:
            env = None
            for cname, res in uls_results.items():
                er = res.elem_results.get(el.id)
                if er is None:
                    continue
                if env is None:
                    env = EnvelopeElemResult(
                        eid=el.id, label=er.label, L_mm=er.L_mm, sec=er.sec,
                        N=er.N, Vy=er.Vy, Vz=er.Vz, Mz=er.Mz,
                        My=er.My, T=er.T, defl_mm=er.defl_mm,
                        gov_combo_N=cname, gov_combo_Mz=cname, gov_combo_Vy=cname)
                else:
                    if er.N   > env.N:   env.N   = er.N;   env.gov_combo_N  = cname
                    if er.Vy  > env.Vy:  env.Vy  = er.Vy;  env.gov_combo_Vy = cname
                    if er.Vz  > env.Vz:  env.Vz  = er.Vz
                    if er.Mz  > env.Mz:  env.Mz  = er.Mz;  env.gov_combo_Mz = cname
                    if er.My  > env.My:  env.My  = er.My
                    if er.T   > env.T:   env.T   = er.T
                    if er.defl_mm > env.defl_mm: env.defl_mm = er.defl_mm
            if env is not None:
                envelope[el.id] = env
        return envelope
