import numpy as np
import geometry_original  # The original file
import geometry           # Your refactored file

def run_structural_audit():
    # Define a standard config to test the refactored code
    test_config = {
        'geometry': {
            'length_mm': 2800.0,
            'width_mm': 1610.0,
            'height_mm': 1770.0
        },
        'sections': {
            'columns': 'SHS100x100x6',
            'runners_long': 'SHS200x100x6',
            'internal_beam': 'UC100x50x5'
        }
    }

    print("--- BUILDING MODELS ---")
    # Build the Original Frame (Hardcoded 2800x1610x1770)
    # Note: Ensure your original file has a build_frame() or similar entry point
    fr_orig = geometry_original.build_frame() 
    
    # Build the Refactored Frame (Parametric)
    fr_ref = geometry.build_frame(test_config)

    print("\n=== AUDIT REPORT: ORIGINAL VS. REFACTORED ===")
    
    # A) Topology Summary
    print(f"{'Metric':<20} | {'Original':<12} | {'Refactored':<12} | {'Status'}")
    print("-" * 65)
    
    metrics = [
        ("Nodes", len(fr_orig.nodes), len(fr_ref.nodes)),
        ("Elements", len(fr_orig.elements), len(fr_ref.elements)),
        ("Support IDs", len(fr_orig.support_ids), len(fr_ref.support_ids)),
        ("Lift Points", len(fr_orig.lift_ids), len(fr_ref.lift_ids))
    ]
    
    for name, orig, ref in metrics:
        status = "MATCH" if orig == ref else "!!! DIFF !!!"
        print(f"{name:<20} | {orig:<12} | {ref:<12} | {status}")

    # B) Mass Balance Check (kN)
    w_orig = sum(el.sec.weight_per_m * el.L for el in fr_orig.elements) / 1000
    w_ref = sum(el.sec.weight_per_m * el.L for el in fr_ref.elements) / 1000
    w_status = "MATCH" if abs(w_orig - w_ref) < 0.01 else "!!! WEIGHT DRIFT !!!"
    print(f"{'Total Weight (kN)':<20} | {w_orig:<12.3f} | {w_ref:<12.3f} | {w_status}")

    # C) Coordinate Drift Analysis
    print("\n--- Coordinate Alignment Check (1.0mm Tolerance) ---")
    mismatches = 0
    for i, n_ref in enumerate(fr_ref.nodes):
        # Try to find a matching node in the original by coordinates
        match = any(np.linalg.norm(n_ref.coords() - n_orig.coords()) < 1.0 for n_orig in fr_orig.nodes)
        if not match:
            print(f"Refactored Node {n_ref.id} at {n_ref.coords()} has no counterpart in Original!")
            mismatches += 1
    
    if mismatches == 0:
        print("✓ All nodes in refactored model exist in the original spatial layout.")
    else:
        print(f"⚠ Found {mismatches} node coordinate discrepancies.")

if __name__ == "__main__":
    run_structural_audit()