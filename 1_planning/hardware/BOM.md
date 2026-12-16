# Imaging Rig — Design Notes & Bill of Materials (Phase 2 — draft)

## Pixel budget (fill in with real numbers once tray size is chosen)

0.5kg sample ≈ 2,700–3,000 beans. Target minimum ~30–60px across each bean for reliable defect classification.

| Camera resolution | Tray size | Tiles | Effective px/bean (est.) |
|---|---|---|---|
| TBD | TBD | TBD | TBD |

Compute this for each candidate combination before ordering hardware — this table is the go/no-go gate for phase 2.

## Candidate components (fill in during phase 2 sourcing)

- Camera: machine-vision, 12–20MP, fixed focus
- Lighting: diffuse LED ring/dome, even coverage, low glare
- Tray/backdrop: matte, high-contrast vs green bean color, fixed grid dividers for tiling (avoid motorized stage — out of scope for 3-month timeline)
- Compute: Jetson Orin Nano
- Mount: fixed top-down camera mount, rigid, repeatable distance/angle

## Validation checklist (before signing off phase 2)

- [ ] Measured px/bean on a real captured tray meets the pixel-budget target
- [ ] Lighting uniform across full tray (no hot spots / shadowed corners)
- [ ] Focus/exposure/white-balance locked and repeatable across captures
- [ ] Tiling scheme captures full tray with no gaps
