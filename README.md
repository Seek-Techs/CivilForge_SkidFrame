# CivilForge-AI

**3D structural analysis and EN 1993-1-1 code checking for industrial steel skid frames — automated, auditable, PDF-ready.**

CivilForge-AI takes a frame geometry defined in a JSON config file, runs a full 3D direct stiffness FEA across 7 load combinations, performs EN 1993-1-1:2005 code checks on every member, and outputs a professional calculation note PDF — in under 5 seconds.

---

## What It Does

```
config.json  →  geometry.py  →  loads.py  →  analysis.py  →  checks.py  →  report.py  →  calc_note.pdf
```

| Stage | Module | Output |
|---|---|---|
| Frame geometry | `geometry.py` | 28 nodes, 42 elements, pinned supports, lift points |
| Load cases | `loads.py` | SW, EQUIP, FORK, LIFT, STACK |
| Load combinations | `loads.py` | 5× ULS + 2× SLS per EN 1990 |
| 3D FEA | `analysis.py` | Nodal displacements, reactions, element forces |
| Code checks | `checks.py` | Bending, shear, axial, buckling, combined, deflection |
| PDF report | `report.py` | Stamped calculation note with all inputs, results, checks |

---

## Frame Geometry (from drawing)

```
        SHS 100×100×6 (top rail)
  ┌─────────────────────────────┐  y = 1770mm
  │                             │
  │  col-upper  SHS 100×100×6   │  950mm
  │                             │
  ├──────────────────────────── ┤  y = 820mm  ← UC 100×50×5 deck beams at x=450, 2350
  │  col-lower  SHS 100×100×6   │  820mm
  │                             │
  └─────────────────────────────┘  y = 0
  RHS 200×100×6 (base runners)

  Plan: 2800mm × 1610mm
  Side verticals: SHS 80×80×6 at x=900mm and x=1800mm (base→mid only)
```

**Supports:** 4 pinned base corners  
**Lift points:** 4 top corners  

---

## Load Cases

| Symbol | Description | Modelling |
|---|---|---|
| `SW` | Self-weight | Element weight lumped to nodes; 6mm deck plate over full plan area |
| `EQUIP` | Equipment/payload | Uniform distribution across all mid-rail deck nodes (y=820mm) |
| `FORK` | Forklift transport | Inertial amplification: `(DAF−1) × (SW+EQUIP)` extra downward load |
| `LIFT` | Crane lifting | 4-leg sling tension at top corners with sling angle resolution |
| `STACK` | Stacking | Frame-above weight distributed to 4 top corners |

**Combinations (EN 1990):**

| Name | Factors | Situation |
|---|---|---|
| ULS-1 | 1.35·SW | Persistent |
| ULS-2 | 1.35·SW + 1.5·EQUIP | Persistent |
| ULS-3 | 1.35·SW + 1.05·EQUIP + 1.5·FORK | Transport |
| ULS-4 | 1.35·SW + 1.5·LIFT | Lifting |
| ULS-5 | 1.35·SW + 1.05·EQUIP + 1.5·STACK | Stacking |
| SLS-1 | 1.0·SW + 1.0·EQUIP | Serviceability |
| SLS-2 | 1.0·SW + 1.0·LIFT | Serviceability |

---

## Code Checks (EN 1993-1-1:2005)

| Check | Clause | Notes |
|---|---|---|
| Cross-section classification | Table 5.2 | ε = √(235/fy) |
| Bending resistance | §6.2.5 | Mc,Rd = Wpl·fy/γM0 (Class 1/2) |
| Shear resistance | §6.2.6 | Vc,Rd = Av·(fy/√3)/γM0 |
| Axial resistance | §6.2.4 | Nc,Rd = A·fy/γM0 |
| Flexural buckling | §6.3.1 | Curve 'a', α=0.21; Nb,Rd = χ·A·fy/γM1 |
| Combined N+M | §6.2.9 | N/Npl + M/Mpl ≤ 1.0 (linear interaction) |
| Deflection (SLS) | §7.2 | L/250 beams, H/300 columns |

Material: **S355**, fy = 355 MPa, γM0 = γM1 = 1.00, γM2 = 1.25

---

## Quick Start

### Requirements

```
Python 3.9+
numpy
scipy
reportlab
```

Install dependencies:

```bash
pip install numpy scipy reportlab
```

### Run the analysis

```bash
python main.py
```

Output:
- Console summary (frame stats, load totals, check results, critical elements)
- `compressor_skid_calc_note.pdf` in the project directory

### Run the test suite

```bash
python -m unittest tests.test_solver -v
```

Expected: **20 tests, 0 failures**

---

## Configuration

All geometry and loading is controlled by `config.json`. No Python edits required to change frame size, sections, or loads.

```json
{
  "geometry": {
    "length_mm": 2800.0,
    "width_mm": 1610.0,
    "height_lower_mm": 820.0,
    "height_upper_mm": 950.0,
    "uc_beam_x_positions": [450.0, 2350.0],
    "side_panel_intermediate_x": [900.0, 1800.0]
  },
  "sections": {
    "column":      "SHS100x100x6",
    "base_runner": "RHS200x100x6",
    "mid_rail":    "SHS80x80x6",
    "top_rail":    "SHS100x100x6",
    "uc_beam":     "UC100x50x5"
  },
  "loading": {
    "payload_kN":        50.0,
    "stack_weight_kN":   25.0,
    "deck_plate_thk_mm": 6.0,
    "forklift_daf":      1.40,
    "lift_daf":          1.15,
    "sling_angle_deg":   60.0
  },
  "material": {
    "grade": "S355",
    "fy_mpa": 355.0
  }
}
```

### Adding a new section

Add an entry to the `SECTIONS` dict in `geometry.py`:

```python
"SHS120x120x6": Section(
    "SHS 120x120x6", A=2759, Ix=5.480e6, Iy=5.480e6,
    J=8.676e6, Wpl_x=104700, Wpl_y=104700, h=120, b=120, t=6
),
```

Then reference it in `config.json` under `"sections"`.

---

## File Structure

```
civilforge-ai/
├── main.py              # Orchestrator — runs all stages, prints summary
├── geometry.py          # Frame builder: nodes, elements, BCs, section library
├── loads.py             # Load cases, combinations, FrameLoading dataclass
├── analysis.py          # 3D direct stiffness solver, element force recovery
├── checks.py            # EN 1993-1-1 code checks, AllChecks container
├── report.py            # PDF calculation note generator (reportlab)
├── config.json          # Frame geometry + loading (edit this, not the code)
├── visualization.py     # Basic matplotlib frame plot
├── tests/
│   ├── __init__.py
│   └── test_solver.py   # 20 unit tests with closed-form analytical solutions
└── README.md
```

---

## Test Suite

Tests are written with Python's built-in `unittest` (no extra dependencies). Every expected value is derived from a closed-form analytical formula — not from the solver itself.

| Test Class | What It Verifies | Analytical Formula |
|---|---|---|
| `TestCantilever` (3 tests) | Tip deflection, root reaction, fixing moment | δ = PL³/3EI |
| `TestSSBeam` (3 tests) | Midspan deflection, symmetric reactions, equilibrium | δ = PL³/48EI |
| `TestAxialElongation` (3 tests) | Elongation, axial reaction, no transverse coupling | δ = TL/EA |
| `TestBendingRatio` (3 tests) | Mc,Rd hand-calc, ratio at capacity, PASS/FAIL boundary | Mc,Rd = Wpl·fy/γM0 |
| `TestFullFrameEquilibrium` (8 tests) | ΣRy = ΣFy for all 7 combinations + count | Newton's 3rd law |

The equilibrium test (`TestFullFrameEquilibrium`) is the **most important**. It would have caught all three unit-conversion bugs that existed in early development before manual QA found them.

---

## Known Limitations

- **Single governing combo for strength checks** — currently ULS-3 (transport) governs all member checks. A full envelope across all ULS combinations is on the roadmap (P1).
- **Uniform EQUIP distribution** — equipment load is spread equally across all deck nodes. Eccentric CG is not yet modelled.
- **5 sections in library** — SHS100, SHS80, RHS200, SHS200, UC100. Full catalogue coming in a future release.
- **Column deflection check** — uses beam formula as a conservative estimate. Nodal sway displacement from FEA results is the correct approach and will replace this.
- **EN 1993-1-1 only** — AISC 360 and AS 4100 support planned.

---

## Roadmap

**P0 (pre-first-customer)**
- [ ] Governing combo envelope — check each element against its worst ULS combination
- [ ] Input validation with clear error messages on bad config
- [ ] Hard equilibrium assertion in solver (auto-catches unit bugs)

**P1 (product hardening)**
- [ ] JSON results export alongside PDF
- [ ] Eccentric equipment load via CG + tributary area
- [ ] Full section library from flat CSV
- [ ] Column sway deflection check using nodal displacements

**P2 (growth)**
- [ ] FastAPI wrapper — `POST /analyse` → results JSON + PDF
- [ ] Parametric section optimiser
- [ ] AISC 360 code checks
- [ ] IFC/DXF geometry export

---

## Design Principles

- **Config-driven** — changing the frame never requires touching Python source
- **No hidden state** — every result traces back to an input; every check cites a code clause
- **Equilibrium as the primary QA gate** — ΣRy must equal ΣFy applied; the solver asserts this
- **Tests with known answers** — no test compares the solver to itself; every expected value has a formula

---

## Disclaimer

This tool produces structural calculation output for engineering review. All results must be checked and signed off by a qualified structural engineer before use in design or fabrication. The authors accept no liability for errors in output used without professional review.

---

## Licence

MIT — see `LICENSE` for details.
