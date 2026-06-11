# NanoVNA TDR Radar GUI

Turns a NanoVNA (V2 / SAA-2) into a TDR radar over S11, using `pynanovna`.

## Run

```bash
./run.sh
```

or directly:

```bash
.venv/bin/python nanoradar_gui.py
```

## Recreate the environment

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Notes

- The GUI uses **PySide6** as the Qt binding (pyqtgraph is pinned to it via
  `PYQTGRAPH_QT_LIB` to avoid mixing Qt bindings).
- Serial access on Linux usually requires being in the `dialout` group:
  `sudo usermod -aG dialout $USER` (then log out / back in).
- TX-power control (incl. "Maximum") only applies to the NanoVNA V2 / SAA-2.

## Calibration (1-port SOL)

Calibrates S11 (and therefore the TDR) using pynanovna's built-in 1-port
Short-Open-Load:

1. Connect the device and set your Start/Stop/Points to the range you want to
   measure (calibrate over a span >= your measurement span).
2. Click **Short**, **Open**, **Load** in turn, attaching each standard before
   clicking. Each runs one sweep; the sweep grid is locked during the sequence
   so all three share identical frequencies.
3. Click **Apply** to compute the corrections. From then on every sweep is
   calibrated automatically.
4. **Save…** / **Load…** persist the calibration to a `.cal` file.

**Through** is an optional 2-port (S21) step (it also captures thru-reflect).
It is not used by the S11 TDR and is not required for Apply. A *complete*
2-port calibration in pynanovna additionally needs an isolation step.

Notes:
- `calibrate()` assumes *ideal* S-O-L standards (no cal-kit parasitics).
- Corrections are interpolated across frequency and clamped outside the
  calibrated span, so re-sweeping a narrower sub-band still works.
- Calibration steps run only while connected and not sweeping; the device's
  calibration is dropped on disconnect.

## TDR (bottom graph)

The bottom graph shows the round-trip range (`c0*t/2`) TDR derived from S11
each sweep (`tdr.py`, adapted from `snp2tdr.m`).

- **Resolution** sets the range-bin spacing; the padding frequency is
  `f_pad = c0 / (4 * dx)` and is shown live (1 cm -> ~7.5 GHz).
- **Chirp filter** toggles the `|H|^2` weighting from `chirp_filt.npz`
  (converted from `chirp_filt_100_2500.mat`; passband ~110-2490 MHz).
- **Smooth filter** is a disabled placeholder for a filter to be chosen later.

Both TDR controls can be changed live; the next sweep reflects the change.
Frequency-to-bin alignment uses nearest-bin placement; true resampling
(interpolation) onto a uniform grid is a marked hook in `tdr.py` for later.
