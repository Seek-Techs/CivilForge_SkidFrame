"""
main.py  —  Lifting/Transport Frame Structural Analysis
Run: python main.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from geometry  import build_frame, SECTIONS
from loads     import FrameLoading, build_load_cases, COMBINATIONS
from analysis  import Solver
from checks    import run_all_checks, run_all_checks_envelope
from report    import generate_report
import json


def banner(t, c="═", w=68):
    print(f"\n{c*w}\n  {t}\n{c*w}")

def section(t):
    print(f"\n  ─── {t}")

def row(lbl, val, unit=""):
    print(f"    {lbl:<42} {val}  {unit}")


def run():
    banner("COMPRESSOR SKID FRAME  —  STRUCTURAL ANALYSIS")
    print("  Code: EN 1993-1-1:2005   Material: S355   Method: 3D Direct Stiffness")

    # ── NEW: LOAD THE CONFIGURATION ──
    config_path = os.path.join(os.path.dirname(__file__), "config.json")
    if not os.path.exists(config_path):
        # Fallback if file doesn't exist yet for testing
        config = {
            "geometry": {"length_mm": 2800.0, "width_mm": 1610.0, "height_mm": 1770.0},
            "sections": {
                "columns": "SHS100x100x6",
                "runners_long": "SHS200x100x6",
                "internal_beam": "UC100x50x5"
            }
        }
    else:
        with open(config_path, 'r') as f:
            config = json.load(f)

    # ── 1. Geometry ──────────────────────────────────────────────────────
    print("\n[1/5] Building frame geometry from drawing...")
    frame = build_frame(config)
    s = frame.summary()
    row("Nodes",    s["nodes"])
    row("Elements", s["elements"])
    row("Support points (pinned)", s["supports"])
    row("Lift points (top corners)", s["lift_pts"])
    row("Total DOF", s["total_dof"])

    # ── 2. Loads ─────────────────────────────────────────────────────────
    print("\n[2/5] Defining load cases...")
    loading = FrameLoading(
        payload_kN=config['loading']['payload_kN'],
        n_stack=1,
        stack_frame_weight_kN=config['loading']['stack_weight_kN'],
        deck_plate_thk_mm=config['loading'].get('deck_plate_thk_mm', 6.0),
        forklift_dynamic_factor=config['loading'].get('forklift_daf', 1.40),
        lift_DAF=config['loading'].get('lift_daf', 1.15),
        sling_angle_deg=config['loading'].get('sling_angle_deg', 60.0),
    )
    load_cases = build_load_cases(frame, loading)
    for sym, lc in load_cases.items():
        row(f"  {sym} — {lc.name}", f"{lc.total_Fy():.2f}", "kN")

    # ── 3. FEA ───────────────────────────────────────────────────────────
    print(f"\n[3/5] Running 3D FEA ({s['total_dof']} DOF)...")
    solver  = Solver(frame)
    results = solver.run_all(COMBINATIONS, load_cases)
    print(f"      → {len(results)} load combinations solved")

    # ── 4. Checks ────────────────────────────────────────────────────────
    print("\n[4/5] Running EN 1993-1-1 design checks (ULS envelope + SLS-1)...")
    # Envelopes worst N, Vy, Mz per element across ALL ULS combinations.
    # Replaces single-combo ULS-3: ULS-4 lifting / ULS-5 stacking failures now caught.
    envelope = solver.envelope_uls(results)
    sls_res  = results.get("SLS-1", list(results.values())[-1])
    all_checks = run_all_checks_envelope(envelope, sls_res, frame)
    summ = all_checks.summary()
    by_cat = all_checks.by_category()
    for cat, d in by_cat.items():
        if d["total"] == 0: continue
        sym = "✓" if d["fail"]==0 else "✗"
        print(f"    {sym}  {cat:<20}  {d['pass']:>3} PASS  {d['fail']:>3} FAIL  ({d['total']} total)")

    # ── 5. PDF ───────────────────────────────────────────────────────────
    print("\n[5/5] Generating PDF calculation note...")
    # out = "/mnt/user-data/outputs/lifting_frame_calc_note.pdf"
    root_dir = os.path.dirname(os.path.abspath(__file__)) 
    out = os.path.join(root_dir, "compressor_skid_calc_note.pdf")
    generate_report(
        output_path=out,
        frame=frame, loading=loading,
        load_cases=load_cases, combos=COMBINATIONS,
        results=results, checks=all_checks,
        project="Compresor Skid — Structural Analysis",
        doc_no="STRUCT-Skid-001", revision="A")

    # ── Console Summary ──────────────────────────────────────────────────
    banner("ANALYSIS RESULTS SUMMARY", "─")

    section("LOAD COMBINATION RESULTS")
    print(f"\n  {'Combo':<10} {'Situation':<14} {'Max δ_y (mm)':<16} {'Node':<8} {'ΣRy (kN)  [≈ total applied Fy]'}")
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

    section("TOP 5 CRITICAL ELEMENTS  (governing ULS combo shown)")
    gov_Mz = {eid: e.gov_combo_Mz for eid, e in envelope.items()}
    gov_N  = {eid: e.gov_combo_N  for eid, e in envelope.items()}
    print(f"\n  {'El':<5} {'Check':<18} {'Member':<28} {'Ratio':<8} {'Combo':<8} Status")
    print(f"  {'─'*78}")
    for c in all_checks.top_critical(5):
        gov = gov_Mz.get(c.eid) or gov_N.get(c.eid) or "--"
        print(f"  {c.eid:<5} {c.check:<18} {c.label[:26]:<28} {c.ratio:<8.3f} {gov:<8} {c.status}")

    print(f"\n  PDF saved → {out}\n")


if __name__ == "__main__":
    run()
