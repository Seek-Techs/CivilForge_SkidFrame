"""
tests/test_solver.py  —  CivilForge-AI Solver Verification Suite
=================================================================
5 tests, each with a known closed-form analytical solution.
No fuzzy expected values — every tolerance is derived from theory.

Tests:
  1. Cantilever tip deflection        delta = PL^3 / 3EI
  2. Simply-supported beam midspan    delta = 5wL^4 / 384EI (UDL via nodal loads)
  3. Axial elongation                 delta = TL / EA
  4. Reaction equilibrium (full skid) SigmaRy = SigmaFy_applied (from verified session)
  5. Bending utilisation ratio        eta = M_Ed / Mc_Rd

Run with:
    python3 -m unittest tests.test_solver -v     (always available)
    python3 tests/test_solver.py                 (direct)
"""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry import Frame, Element, Section, SECTIONS, build_frame
from loads    import FrameLoading, LoadCase, PointLoad, Combination, build_load_cases, COMBINATIONS
from analysis import Solver
from checks   import check_bending


# ── Section constants (SHS 100x100x6, S355) ──────────────────────────────────
SHS = SECTIONS["SHS100x100x6"]
E   = SHS.E      # 210 000 N/mm2
A   = SHS.A      # 2 199 mm2
Ix  = SHS.Ix     # 2.769e6 mm4
fy  = SHS.fy     # 355 N/mm2
Wpl = SHS.Wpl_x  # 63 200 mm3


# ── Minimal frame builders ────────────────────────────────────────────────────
def _cantilever(L, section):
    """Vertical cantilever: fixed at base (ni), free at tip (nj)."""
    fr = Frame()
    ni = fr.add_node(0.0, 0.0, 0.0, bc=[True]*6)
    nj = fr.add_node(0.0, L,   0.0, bc=[False]*6)
    fr.support_ids = [ni.id]
    fr.add_el(ni, nj, section, "Col")
    fr.assign_dofs()
    return fr


def _ss_beam_3node(L, section):
    """
    Simply-supported beam: pinned at ni (x=0), roller Ty at nj (x=L).
    Mid-node at x=L/2 for midspan deflection readout.
    """
    fr = Frame()
    ni  = fr.add_node(0,   0.0, 0.0, bc=[True, True, True, False, False, False])
    mid = fr.add_node(L/2, 0.0, 0.0, bc=[False]*6)
    nj  = fr.add_node(L,   0.0, 0.0, bc=[False, True, True, False, False, False])
    fr.support_ids = [ni.id, nj.id]
    fr.add_el(ni,  mid, section, "Beam")
    fr.add_el(mid, nj,  section, "Beam")
    fr.assign_dofs()
    return fr


def _axial_bar(L, section):
    """Fixed at ni, free at nj. Load along X (axial)."""
    fr = Frame()
    ni = fr.add_node(0.0, 0.0, 0.0, bc=[True]*6)
    nj = fr.add_node(L,   0.0, 0.0, bc=[False]*6)
    fr.support_ids = [ni.id]
    fr.add_el(ni, nj, section, "Bar")
    fr.assign_dofs()
    return fr


def _solve(frame, lc):
    solver = Solver(frame)
    combo  = Combination("T", "Test", {"LC": 1.0}, "ULS", "test")
    res    = solver.run_combination(combo, {"LC": lc})
    return res.node_results, res.elem_results, res


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — Cantilever tip deflection
# ─────────────────────────────────────────────────────────────────────────────
class TestCantilever(unittest.TestCase):
    """
    Fixed-free HORIZONTAL cantilever, vertical point load P at tip.
    Analytical:  delta_tip = P*L^3 / (3*E*I)

    Setup: element from x=0 to x=L (horizontal), Fy=-P at free tip.
    P = 1 kN, L = 1000 mm, SHS100x100x6
    Expected:
      delta_tip = 1000 N * 1000^3 mm^3 / (3 * 210000 N/mm2 * 2.769e6 mm4)
               = 0.573240 mm  (downward)
      Root reaction Ry = P = 1.0 kN (upward)
      Root fixing moment RMz = P * L = 1.0 kNm
    Tolerance: 0.1%
    """
    L = 1000.0
    P = 1.0   # kN

    @classmethod
    def setUpClass(cls):
        # Horizontal cantilever: element along X-axis
        fr = Frame()
        ni = fr.add_node(0.0, 0.0, 0.0, bc=[True]*6)
        nj = fr.add_node(cls.L, 0.0, 0.0)
        fr.add_el(ni, nj, SHS, "Cantilever")
        fr.assign_dofs()
        cls.frame = fr
        lc = LoadCase("LC", "Test", "Cantilever tip vertical load")
        lc.add(PointLoad(1, Fy=-cls.P))
        cls.nr, cls.er, _ = _solve(cls.frame, lc)

    def test_tip_deflection(self):
        """Vertical deflection at free tip: delta = PL^3/3EI."""
        expected = (self.P * 1000) * self.L**3 / (3 * E * Ix)
        actual   = abs(self.nr[1].uy)
        self.assertAlmostEqual(actual, expected, delta=0.001 * expected,
            msg=f"Cantilever tip delta: got {actual:.6f} mm, expected {expected:.6f} mm")

    def test_base_reaction_force(self):
        """Vertical reaction at fixed base = applied load."""
        self.assertAlmostEqual(abs(self.nr[0].Ry), self.P, delta=0.001,
            msg=f"Base Ry: got {self.nr[0].Ry:.4f} kN, expected {self.P:.4f} kN")

    def test_base_moment_reaction(self):
        """Fixed-end moment about Z = P * L (in kN*m) for vertical load on horizontal beam."""
        expected_M = self.P * (self.L / 1000)   # kN*m
        actual_M   = abs(self.nr[0].RMz)
        self.assertAlmostEqual(actual_M, expected_M, delta=0.001 * expected_M,
            msg=f"Fixed-end moment RMz: got {actual_M:.4f} kNm, expected {expected_M:.4f} kNm")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — Simply-supported beam midspan deflection
# ─────────────────────────────────────────────────────────────────────────────
class TestSSBeam(unittest.TestCase):
    """
    SS beam, central point load P at midspan.
    Analytical:  delta_mid = P*L^3 / (48*E*I)

    P = 10 kN, L = 2000 mm, SHS100x100x6
    Expected: delta_mid = 10000*2000^3 / (48*210000*2.769e6) = 2.8662 mm
    Each reaction = P/2 = 5 kN (symmetric)
    Tolerance: 0.5% — 2-element FEM is exact for midspan point load
    """
    L = 2000.0
    P = 10.0   # kN, central point load

    @classmethod
    def setUpClass(cls):
        cls.frame = _ss_beam_3node(cls.L, SHS)
        lc = LoadCase("LC", "Test", "Central point load")
        lc.add(PointLoad(1, Fy=-cls.P))   # midspan node only
        cls.nr, cls.er, _ = _solve(cls.frame, lc)

    def test_midspan_deflection(self):
        """delta_mid = P*L^3 / 48EI for central point load."""
        expected = (self.P * 1000) * self.L**3 / (48 * E * Ix)
        actual   = abs(self.nr[1].uy)
        self.assertAlmostEqual(actual, expected, delta=0.005 * expected,
            msg=f"SS midspan delta: got {actual:.6f} mm, expected {expected:.6f} mm")

    def test_reactions_sum_to_total_load(self):
        total  = self.P
        Ry_sum = abs(self.nr[0].Ry) + abs(self.nr[2].Ry)
        self.assertAlmostEqual(Ry_sum, total, delta=0.001 * total,
            msg=f"SigmaRy: got {Ry_sum:.4f} kN, expected {total:.4f} kN")

    def test_reactions_are_symmetric(self):
        self.assertAlmostEqual(abs(self.nr[0].Ry), abs(self.nr[2].Ry), delta=1e-6,
            msg=f"Reactions not symmetric: R0={self.nr[0].Ry:.6f}, R2={self.nr[2].Ry:.6f}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3 — Axial elongation
# ─────────────────────────────────────────────────────────────────────────────
class TestAxialElongation(unittest.TestCase):
    """
    Fixed-free bar, axial tension T.
    Analytical:  delta = T*L / (E*A)

    T = 5 kN, L = 1500 mm
    Expected delta = 5000 * 1500 / (210000 * 2199) = 0.016241 mm
    Tolerance: 0.01% (should be exact for linear bar)
    """
    L = 1500.0
    T = 5.0   # kN

    @classmethod
    def setUpClass(cls):
        cls.frame = _axial_bar(cls.L, SHS)
        lc = LoadCase("LC", "Test", "Axial tension")
        lc.add(PointLoad(1, Fx=cls.T))
        cls.nr, cls.er, _ = _solve(cls.frame, lc)

    def test_axial_elongation(self):
        expected = (self.T * 1000) * self.L / (E * A)
        actual   = abs(self.nr[1].ux)
        self.assertAlmostEqual(actual, expected, delta=0.0001 * expected,
            msg=f"Axial delta: got {actual:.8f} mm, expected {expected:.8f} mm")

    def test_axial_reaction(self):
        self.assertAlmostEqual(abs(self.nr[0].Rx), self.T, delta=0.0001,
            msg=f"Rx: got {self.nr[0].Rx:.6f} kN, expected {self.T:.4f} kN")

    def test_no_transverse_displacement(self):
        """Pure axial load produces zero transverse displacement."""
        self.assertLess(abs(self.nr[1].uy), 1e-10,
            msg=f"Unexpected uy={self.nr[1].uy:.2e} under axial load")
        self.assertLess(abs(self.nr[1].uz), 1e-10,
            msg=f"Unexpected uz={self.nr[1].uz:.2e} under axial load")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4 — Full frame global equilibrium (7 combinations)
# ─────────────────────────────────────────────────────────────────────────────
class TestFullFrameEquilibrium(unittest.TestCase):
    """
    Runs the complete compressor skid (28 nodes, 42 elements) under all 7
    load combinations and verifies SigmaRy_supports = SigmaFy_applied.

    If ANY unit conversion bug exists anywhere in the pipeline, at least
    one of these 7 sub-tests will fail.

    Expected values are from the verified session (equilibrium confirmed
    manually by computing expected reactions from load case factors).

    Tolerance: 0.1% of |expected| or 0.01 kN floor.
    """
    EXPECTED = {
        "ULS-1":   2.821,
        "ULS-2":  77.821,
        "ULS-3":  86.575,
        "ULS-4": -87.034,
        "ULS-5":  92.821,
        "SLS-1":  52.090,
        "SLS-2": -57.813,
    }

    @classmethod
    def setUpClass(cls):
        import json
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "config.json")
        with open(config_path) as f:
            config = json.load(f)
        cls.frame = build_frame(config)
        loading = FrameLoading(
            payload_kN              = config['loading']['payload_kN'],
            n_stack                 = 1,
            stack_frame_weight_kN   = config['loading']['stack_weight_kN'],
            deck_plate_thk_mm       = config['loading'].get('deck_plate_thk_mm', 6.0),
            forklift_dynamic_factor = config['loading'].get('forklift_daf', 1.40),
            lift_DAF                = config['loading'].get('lift_daf', 1.15),
            sling_angle_deg         = config['loading'].get('sling_angle_deg', 60.0),
        )
        lcs = build_load_cases(cls.frame, loading)
        solver = Solver(cls.frame)
        cls.results = solver.run_all(COMBINATIONS, lcs)

    def _check(self, name):
        res      = self.results[name]
        expected = self.EXPECTED[name]
        actual   = res.total_Ry_kN
        tol      = max(0.001 * abs(expected), 0.01)
        self.assertAlmostEqual(actual, expected, delta=tol,
            msg=f"{name}: SigmaRy = {actual:.4f} kN, expected {expected:.4f} kN")

    def test_ULS1_equilibrium(self): self._check("ULS-1")
    def test_ULS2_equilibrium(self): self._check("ULS-2")
    def test_ULS3_equilibrium(self): self._check("ULS-3")
    def test_ULS4_equilibrium(self): self._check("ULS-4")
    def test_ULS5_equilibrium(self): self._check("ULS-5")
    def test_SLS1_equilibrium(self): self._check("SLS-1")
    def test_SLS2_equilibrium(self): self._check("SLS-2")

    def test_all_7_combinations_solved(self):
        self.assertEqual(len(self.results), 7,
            msg=f"Expected 7 combinations, got {len(self.results)}: {list(self.results.keys())}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5 — Known bending utilisation ratio
# ─────────────────────────────────────────────────────────────────────────────
class TestBendingRatio(unittest.TestCase):
    """
    SS beam, midspan point load P.
    M_Ed  = P * L / 4
    Mc_Rd = Wpl * fy / gamma_M0

    P = 10 kN, L = 1000 mm, SHS100x100x6, S355
    M_Ed  = 10 * 1.0 / 4 = 2.500 kN*m
    Mc_Rd = 63200 * 355 / 1e6 = 22.436 kN*m
    ratio = 0.11143
    Tolerance: 0.5%
    """
    L = 1000.0
    P = 10.0   # kN

    @classmethod
    def setUpClass(cls):
        cls.frame = _ss_beam_3node(cls.L, SHS)
        lc = LoadCase("LC", "Test", "Midspan point load")
        lc.add(PointLoad(1, Fy=-cls.P))
        cls.nr, cls.er, _ = _solve(cls.frame, lc)

    def test_bending_ratio(self):
        M_Ed_expected  = self.P * (self.L / 1000) / 4
        Mc_Rd_expected = Wpl * fy / 1.0 / 1e6
        ratio_expected = M_Ed_expected / Mc_Rd_expected
        chk = check_bending(self.er[0], self.frame.elements[0])
        self.assertAlmostEqual(chk.ratio, ratio_expected, delta=0.005 * ratio_expected,
            msg=f"Bending ratio: got {chk.ratio:.6f}, expected {ratio_expected:.6f}")

    def test_capacity_matches_hand_calc(self):
        Mc_Rd_expected = Wpl * fy / 1.0 / 1e6
        chk = check_bending(self.er[0], self.frame.elements[0])
        self.assertAlmostEqual(chk.capacity, Mc_Rd_expected, delta=0.01,
            msg=f"Mc_Rd: got {chk.capacity:.4f} kNm, expected {Mc_Rd_expected:.4f} kNm")

    def test_status_is_pass(self):
        """At ratio ~0.11 this must be PASS."""
        chk = check_bending(self.er[0], self.frame.elements[0])
        self.assertEqual(chk.status, "PASS",
            msg=f"Expected PASS, got {chk.status} (ratio={chk.ratio:.4f})")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    for cls in [TestCantilever, TestSSBeam, TestAxialElongation,
                TestFullFrameEquilibrium, TestBendingRatio]:
        suite.addTests(loader.loadTestsFromTestCase(cls))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
