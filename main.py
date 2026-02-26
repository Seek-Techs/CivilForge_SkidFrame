"""
main.py  —  Lifting/Transport Frame Structural Analysis
Run: python main.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from geometry  import build_frame, SECTIONS
from loads     import FrameLoading, build_load_cases, COMBINATIONS
from analysis  import Solver
from checks    import run_all_checks
from report    import generate_report


def banner(t, c="═", w=68):
    print(f"\n{c*w}\n  {t}\n{c*w}")

def section(t):
    print(f"\n  ─── {t}")

def row(lbl, val, unit=""):
    print(f"    {lbl:<42} {val}  {unit}")


def run():
    banner("LIFTING / TRANSPORT FRAME  —  STRUCTURAL ANALYSIS")
    print("  Code: EN 1993-1-1:2005   Material: S355   Method: 3D Direct Stiffness")

    # ── 1. Geometry ──────────────────────────────────────────────────────
    print("\n[1/5] Building frame geometry from drawing...")
    frame = build_frame()
    s = frame.summary()
    row("Nodes",    s["nodes"])
    row("Elements", s["elements"])
    row("Support points (pinned)", s["supports"])
    row("Lift points (top corners)", s["lift_pts"])
    row("Total DOF", s["total_dof"])

    # ── 2. Loads ─────────────────────────────────────────────────────────
    print("\n[2/5] Defining load cases...")
    loading    = FrameLoading(payload_kN=50.0, n_stack=1,
                               stack_frame_weight_kN=25.0)
    load_cases = build_load_cases(frame, loading)
    for sym, lc in load_cases.items():
        row(f"  {sym} — {lc.name}", f"{lc.total_Fy():.2f}", "kN")

    # ── 3. FEA ───────────────────────────────────────────────────────────
    print(f"\n[3/5] Running 3D FEA ({s['total_dof']} DOF)...")
    solver  = Solver(frame)
    results = solver.run_all(COMBINATIONS, load_cases)
    print(f"      → {len(results)} load combinations solved")

    # ── 4. Checks ────────────────────────────────────────────────────────
    print("\n[4/5] Running EN 1993-1-1 design checks...")
    # Use ULS-3 (forklift governing) for strength, SLS-1 for deflection
    uls_res = results.get("ULS-3", list(results.values())[0])
    sls_res = results.get("SLS-1", list(results.values())[-2])
    all_checks = run_all_checks(uls_res, sls_res, frame)
    summ = all_checks.summary()
    by_cat = all_checks.by_category()
    for cat, d in by_cat.items():
        if d["total"] == 0: continue
        sym = "✓" if d["fail"]==0 else "✗"
        print(f"    {sym}  {cat:<20}  {d['pass']:>3} PASS  {d['fail']:>3} FAIL  ({d['total']} total)")

    # ── 5. PDF ───────────────────────────────────────────────────────────
    print("\n[5/5] Generating PDF calculation note...")
    out = "/mnt/user-data/outputs/lifting_frame_calc_note.pdf"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    generate_report(
        output_path=out,
        frame=frame, loading=loading,
        load_cases=load_cases, combos=COMBINATIONS,
        results=results, checks=all_checks,
        project="Lifting & Transport Frame — Structural Analysis",
        doc_no="STRUCT-LIFT-001", revision="A")

    # ── Console Summary ──────────────────────────────────────────────────
    banner("ANALYSIS RESULTS SUMMARY", "─")

    section("LOAD COMBINATION RESULTS")
    print(f"\n  {'Combo':<10} {'Situation':<14} {'Max δ_y (mm)':<16} {'Node':<8} {'ΣRy (kN)'}")
    print(f"  {'─'*60}")
    for cname, res in results.items():
        from loads import COMBINATIONS as C2
        combo = next((c for c in C2 if c.name==cname), None)
        sit = combo.design_situation[:12].capitalize() if combo else "—"
        print(f"  {cname:<10} {sit:<14} {res.max_uy_mm:<16.5f} {res.max_uy_node:<8} {res.total_Ry_kN:.2f}")

    section("DESIGN CHECKS SUMMARY")
    overall_sym = "✓" if summ["overall"]=="PASS" else "✗"
    print(f"\n  {overall_sym}  OVERALL: [{summ['overall']}]  "
          f"({summ['pass']} pass / {summ['fail']} fail  from {summ['total']} checks)")

    section("TOP 5 CRITICAL ELEMENTS")
    print(f"\n  {'El':<5} {'Check':<18} {'Member':<40} {'Ratio':<8} Status")
    print(f"  {'─'*78}")
    for c in all_checks.top_critical(5):
        print(f"  {c.eid:<5} {c.check:<18} {c.label[:38]:<40} {c.ratio:<8.3f} {c.status}")

    print(f"\n  PDF saved → {out}\n")


if __name__ == "__main__":
    run()
