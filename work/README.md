# Motion over original shutter windows — reopenable work pack

All measured inputs and the work card stay in
`data/shutter-transit-inputs` (synthetic originals and the card are explicitly
identified there). Nothing in this folder is imported as library code; every
script takes paths as arguments and is intended to run isolated with
`python -I`.

## What the work pack does

1. **Gate fill fraction (`rangephase/shutter_transit.py`)**
   For each long/short mixed shutter gate in the two independent front
   originals (`scene-11.zip` wide calibrated gates, `scene-12.zip` short gates
   moved onto the actual edges) and each read aperture, the calibrated gate
   level `A` is read on the aperture's true supported paths. Same-shutter,
   same-native-phase pure witness windows give the paddle (near) and
   background (far) levels:

       fill = (A - far) / (near - far)
       foreground overlap = fill * original shutter duration

   Dark/flat and actual-duration correction come from the native detector
   calibration; `phase_correction=off` is used as the work card requires.
   Gates whose pure references lose the 90 ADU contrast, or that have no
   supported path, are kept with their native clock and marked
   `unresolved` (pending evidence) instead of being fitted.

2. **One ordered interval per aperture**
   All six measured gates of an aperture are reconciled to one continuous
   foreground interval `[entry, exit]` by bounded least squares on the
   geometric overlap formula. Edge uncertainty is reported twice: from the
   empirical per-window standard errors and from the work-card 0.04 fraction
   budget. The 0.6 ms timing allowance governs edge placement inside the
   edge-bearing gates.

3. **One real trigger train**
   `pulse-21.zip` (delay 32 ms) and `pulse-61.zip` (delay 102 ms) are the only
   mountable delays, both inside the card's 0–145 ms range, each one complete
   12 ms round of twelve 1 ms gates (3 bands × 4 phases). A delay may sign an
   aperture's near-board distance only when the *whole* train lies inside that
   aperture's proven near dwell and every valid pixel ranges inside the adopted
   foreground band [2.55, 2.76] m. A gate partly occupied by background can
   never substitute for a full near gate.

4. **Independent top-view guide clearance**
   Each guide archive is ranged with its own gates/masks and `phase_correction
   =off`. Both original windows are projected along that receiver's calibrated
   rays onto its physical axis; the signed clearance is moving guide face minus
   fixed stop, admissible at 0.07–0.15 m. Front-view ranges are never reused for
   the top axis. Out-of-limit states name the measured window; unsupported
   moving-face windows remain pending evidence.

## Run it

```
python -I work/run_shutter_transit.py \
  --input-dir data/shutter-transit-inputs \
  --output-dir work/results
```

Outputs:

- `work/results/shutter-transit-workpack.json` — compact, hash-bound report
- `work/results/shutter-transit-workpack.pretty.json` — same content, indented

The report embeds every input's SHA-256, the per-gate readings, the fitted
intervals and residuals, the delay coverage table, every guide state's
verdict, and the final adoption decision, so re-running with the original
door stack, enclosure and paddle conditions reproduces the same answer.

## Workbench integration

Two Motion-group operations are registered in `rangephase/operations.py`:

- `shutter-transit` (requires the independent edge-short original as the
  second capture) — fill-fraction rasters plus the ordered interval report.
- `guide-clearance` — top-axis axial/slant rasters and the signed clearance.

Both accept the work card under `options.workcard`, persist through the normal
`Library` preview/save flow, and reproduce byte-identically via
`/api/results/<id>/reproduce`. Existing per-gate tools, ordinary static depth
operations and saved reports are untouched.

## Headline measured result

| aperture | entry (ms) | exit (ms) | dwell (ms) | largest fill residual |
|---|---|---|---|---|
| first  | 25.98 | 52.04 | 26.06 | 0.0085 |
| second | 93.94 | 123.94 | 30.00 | 0.0027 |

No single mountable delay covers both apertures (the dwell intervals do not
overlap). The adopted run is `pulse-21` at 32 ms: the first aperture's full
train sits inside its near dwell with median slant range 2.659 m inside the
foreground band, and `guide-21` gives an admissible clearance of 0.101 m.
`guide-22` is measured out of limit (0.290 m, moving-face window
[46,18,60,30]); `guide-23` has no supported moving face and stays pending.
