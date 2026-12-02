# RangePhase

RangePhase reads native phase-gated photographs from an amplitude-modulated optical receiver. It keeps the original detector codes, actual shutter bounds and independent support masks. The workbench estimates a complex response on each camera pixel, resolves absolute optical range with several real modulation frequencies, and lets the reader check independent visits, thermal reference boards, mixed returns and sequential exposure effects.

The indoor step boards, glass edge, sliding panel and tilted metric boards are explicitly labelled **Synthetic indoor teaching observation**. They model inert optical fixtures and independent numerical detector noise. No hardware setup or external service is needed.

## Start locally

```sh
./start.sh
```

Open [RangePhase](http://127.0.0.1:20655/). The `rangephase-255_measurements` volume holds original observations and findings. Set `RANGEPHASE_HOST_PORT` to choose another loopback port. `docker compose down` removes the container while retaining the volume. Matching wheels in `.wheelhouse` support `docker build --network none -t rangephase:255 .` when the pinned base image is already present. The project uses locked Python 3.11 dependencies in `requirements.lock`.

## Measure the teaching boards

1. Choose **Indoor step board · baseline**, then **Open observation**. Click a native detector pixel to read its 16-bit original, gate counter, angle and shutter time. **Show mask** displays the separate support array. The first baseline group uses 20 MHz with gates 41100 through 41105.
2. Use **Dark and flat response** to read independently measured detector references. **Same-pixel phase and amplitude** fits `background + I cos(gate) + Q sin(gate)` to the available original angles. **Single-frequency range** gives one periodic distance. **Resolve absolute distance** tests physically distinct distances against all included phases. In the teaching baseline, point `(62,26)` wraps below 2 m at 20 MHz but resolves beyond 8 m using the three recorded bands.
3. Choose **Indoor step board · warmed receiver**, then **Warm/cold phase reference**. Use `{"frequency_hz":43000000,"withhold_temperature_c":28}` in **Measurement settings** to fit the other actual temperature boards and check the unused 28 °C original.
4. Open **Glass edge · direct and secondary optical paths** and run **Compare optical path models**. Use `{"point":[36,25],"roi":[22,8,62,41],"held_frequency_hz":73000000}` to assess an unused complex response at that point. The independent blocked visit has no modeled secondary path. On **Sliding panel · sequential gate exposures**, **Compare separate gate cycles** reads early/late differences without treating adjacent uncertain edges as a static surface.
5. Open **Meter board · tilted pose**, choose **Range and room-board geometry**, and enter `{"training_roi":[9,9,60,47],"holdout_roi":[50,10,58,19]}`. Range is the distance along a camera ray, while axial depth is its camera-axis projection. Use a separate return with the same physical field and receiver grid for **Independent range return**. With the baseline and **Indoor step board · independent return**, real masks and a changed board patch can be read directly.
6. Use **Save finding** to pin source hashes, method, options, report and numerical layers. The **Saved findings** list reopens the same receipt after restarting. **Reproduce** recalculates from its original records. **Evidence ZIP** carries exact originals, numerical layers and report. **Metric points** exports only qualified absolute ray positions with native column/row, metres and original hashes.

## Original data and limits

`rangephase-observation/1` stores `observation.json` and hash-bound C-order `.npy` arrays `observations/{camera,dark,flat,calibration}.npy` with optional same-grid independent binary masks `*_support.npy`. Raw arrays are unsigned 16-bit and contain 1–360 frames at 16–320 pixels per axis, at most 9 million numeric cells per member. Compressed input is limited to 32 MiB and expanded members to 64 MiB. The manifest records a distinct counter, physical frequency in hertz, angle in degrees, shutter bounds in seconds, temperature in Celsius, acquisition cycle and known gauge-board axial metres where applicable. In the documented axes, x points to increasing native column, y to increasing native row and z away from the camera.

**Import camera files** accepts `rangephase-camera-files/1` ZIPs with `gates.json`, one unsigned 16-bit PNG or TIFF per original under `counts/`, and optional separate binary planes under `masks/`. The normalized capture retains the uploaded camera-file ZIP byte for byte and checks that its decoder arrays and physical declarations equal the measured native arrays. **Gate files** downloads those exact bytes when present. For a native numeric observation, the same export produces a clearly marked derived set of lossless 16-bit gate files and mask PNGs.

Optical periodic range is `c φ/(4πf)` for the phase convention in this workbench, with `c=299792458 m/s`. The fit treats a static single optical path as the normal range model. Ambiguous branches, inadequate phase support, marked shutter gaps and clipped codes have explicit flags. The two-path fit is a bounded, positive-amplitude model and needs at least four distinct recorded bands. Its output is conditional on the optical model. The thermal model uses actual recorded board temperatures, and unsupported extrapolations are excluded from calibrated range. Finite-window motion tools compare two model families at one selected station, including the actual rectangular shutter average. They do not infer a general moving scene or fill absent ranges.

The [Microsoft Research SPUMIC paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/06607553.pdf) and the [Kinect multipath inverse-problem paper](https://www.microsoft.com/en-us/research/publication/resolving-multipath-interference-in-kinect-an-inverse-problem-approach/) describe the measurement setting. The normal workbench implements its own bounded teaching solvers and ships its own procedural inputs.

## Source navigation

| Workbench responsibility | Source |
| --- | --- |
| Raw encoding, support, real shutters and photograph intake | `rangephase/native.py`, `intake.py`, `clocking.py` |
| Dark and flat reference, held receiver evidence | `rangephase/detector.py`, `receiver_audit.py` |
| Complex gate fit, waveform evidence and original gate angle | `rangephase/quadrature.py`, `phase_quality.py`, `phase_metrology.py` |
| Single/multifrequency range, independent branches and uncertainty | `rangephase/ranging.py`, `crossband.py`, `uncertainty.py` |
| Independent thermal calibration | `rangephase/instrument.py`, `thermal_field.py` |
| Optical path mixture and actual shutter motion | `rangephase/mixture.py`, `motion.py`, `finite_gate.py` |
| Room geometry, measured surfaces and external gauge evidence | `rangephase/surface.py`, `edges.py`, `metric_check.py`, `metric_export.py` |
| User operations, exact storage and exchange | `rangephase/operations.py`, `diagnostics.py`, `web.py`, `storage.py`, `layers.py`, `reporting.py`, `exchange.py` |
| Synthetic examples, excluded from production backend count | `rangephase_examples/teaching.py` |

For the formal Python 3.11 runtime without pip, unpack the provided lock-matching wheels into `.wheelhouse`, then run `python3 scripts/offline_env.py path/to/script.py`. The script expands compatible wheels temporarily. The source ZIP excludes wheel binaries. The separate runtime wheel archive contains the pinned wheelhouse.
