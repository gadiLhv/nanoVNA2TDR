#!/usr/bin/env python3
"""
nanoradar_gui - Turn a NanoVNA into a TDR radar over S11.

Left panel: connection + sweep controls.
Right panel (2/3 width): two stacked graphs.
  Top    - measured S11 magnitude (dB) and wrapped phase (deg).
  Bottom - reserved for the TDR result (filled in later).

Acquisition runs continuously on a background thread; the graphs are
redrawn only when a full sweep ends.

Targets the NanoVNA V2 / SAA-2 (supports software TX-power control).
"""

import os
import sys

# Both PyQt5 and PySide6 may be installed; pin everything (incl. pyqtgraph)
# to one binding so they don't get mixed in the same process.
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import numpy as np
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt, Signal, Slot
import pyqtgraph as pg

import pynanovna
import tdr


# --------------------------------------------------------------------------- #
# Worker: owns the VNA + serial connection, lives on its own QThread.
# --------------------------------------------------------------------------- #
class VnaWorker(QtCore.QObject):
    """All serial I/O happens here, off the GUI thread.

    The GUI talks to the worker through queued signals (connect / start),
    except for the ``_running`` stop-flag which it flips directly (an
    atomic bool assignment in CPython). The sweep loop checks that flag
    once per sweep, so Stop takes effect after the current sweep ends.
    """

    connected = Signal(dict)            # device info dict
    swept = Signal(object, object, object)   # freqs (Hz), s11, s21 (complex)
    stopped = Signal()                  # sweep loop has exited
    error = Signal(str)
    log = Signal(str)
    cal_step_done = Signal(str, bool, str)   # standard, ok, message
    cal_applied = Signal(bool, str)          # ok, message
    cal_saved = Signal(bool, str)            # ok, filename/message
    cal_loaded = Signal(bool, str)           # ok, filename/message

    def __init__(self):
        super().__init__()
        self.vna = None
        self._running = False

    # -- connection -------------------------------------------------------- #
    @Slot()
    def connect_device(self):
        try:
            self.vna = pynanovna.VNA(logging_level="critical")
            if not getattr(self.vna, "connected", False):
                raise RuntimeError(
                    "NanoVNA not found. Is it connected and turned on?"
                )
            info = self.vna.info()
            self.connected.emit(info)
        except Exception as exc:                              # noqa: BLE001
            self.vna = None
            self.error.emit(f"Connect failed: {exc}")

    @Slot()
    def disconnect_device(self):
        self._running = False
        if self.vna is not None:
            try:
                self.vna.kill()
            except Exception as exc:                          # noqa: BLE001
                self.log.emit(f"Disconnect warning: {exc}")
            self.vna = None

    # -- TX power ---------------------------------------------------------- #
    def _set_power(self, power_desc):
        """Set ADF4350 TX power (V2/SAA-2 only). No-op elsewhere."""
        hw = getattr(self.vna, "vna", None)
        ranges = getattr(hw, "txPowerRanges", None)
        if not ranges or not hasattr(hw, "setTXPower"):
            self.log.emit("TX power not settable on this device/firmware.")
            return
        freq_range = ranges[0][0]          # ((140e6, fmax), [descriptions])
        try:
            hw.setTXPower(freq_range, power_desc)
            self.log.emit(f"TX power: {power_desc}")
        except Exception as exc:                              # noqa: BLE001
            self.log.emit(f"TX power set failed: {exc}")

    # -- acquisition ------------------------------------------------------- #
    @Slot(float, float, int, str)
    def start_sweeping(self, start_hz, stop_hz, points, power_desc):
        if self.vna is None:
            self.error.emit("Not connected.")
            return
        try:
            self.vna.set_sweep(start_hz, stop_hz, int(points))
            self._set_power(power_desc)
        except Exception as exc:                              # noqa: BLE001
            self.error.emit(f"Failed to apply sweep settings: {exc}")
            return

        self._running = True
        self.log.emit(
            f"Sweeping {start_hz / 1e6:.3f}-{stop_hz / 1e6:.3f} MHz, "
            f"{int(points)} points."
        )
        try:
            while self._running:
                s11, s21, freqs = self.vna.sweep()
                self.swept.emit(np.asarray(freqs),
                                np.asarray(s11), np.asarray(s21))
        except Exception as exc:                              # noqa: BLE001
            self.error.emit(f"Sweep error: {exc}")
        finally:
            self._running = False
            self.stopped.emit()

    # -- calibration (1-port SOL) ----------------------------------------- #
    @Slot(str, float, float, int)
    def cal_step(self, name, start_hz, stop_hz, points):
        """Capture one SOL standard. Runs a blocking sweep at a fixed grid."""
        if self.vna is None:
            self.cal_step_done.emit(name, False, "Not connected.")
            return
        try:
            # Pin the grid so every standard shares identical frequencies.
            self.vna.set_sweep(start_hz, stop_hz, int(points))
            self.vna.calibration_step(name)
            self.cal_step_done.emit(name, True, "")
        except Exception as exc:                              # noqa: BLE001
            self.cal_step_done.emit(name, False, str(exc))

    @Slot()
    def cal_apply(self):
        try:
            self.vna.calibrate()              # assumes ideal SOL standards
            self.cal_applied.emit(True, "Calibration applied.")
        except Exception as exc:                              # noqa: BLE001
            self.cal_applied.emit(False, str(exc))

    @Slot(str)
    def cal_save(self, filename):
        try:
            ok = bool(self.vna.save_calibration(filename))
            self.cal_saved.emit(ok, filename if ok else "Save failed.")
        except Exception as exc:                              # noqa: BLE001
            self.cal_saved.emit(False, str(exc))

    @Slot(str)
    def cal_load(self, filename):
        try:
            self.vna.load_calibration(filename)   # validates and re-applies
            self.cal_loaded.emit(True, filename)
        except Exception as exc:                              # noqa: BLE001
            self.cal_loaded.emit(False, str(exc))


# --------------------------------------------------------------------------- #
# Main window
# --------------------------------------------------------------------------- #
# Valid datapoint counts for the NanoVNA V2 / SAA-2 (overwritten by the
# device's reported values on connect).
DEFAULT_POINTS = (101, 11, 51, 201, 301, 501, 1023)
POWER_DESCS = ("Maximum", "3dB attenuation", "6dB attenuation", "9dB attenuation")
RANGE_OPTIONS = (1.0, 2.0, 5.0, 10.0)   # selectable max TDR range (m)
DEFAULT_RANGE_M = 5.0
DEFAULT_DB_FLOOR = -60                   # bottom of the fixed dB scale


class MainWindow(QtWidgets.QMainWindow):
    # GUI -> worker (queued across the thread boundary)
    request_connect = Signal()
    request_start = Signal(float, float, int, str)
    request_cal_step = Signal(str, float, float, int)
    request_cal_apply = Signal()
    request_cal_save = Signal(str)
    request_cal_load = Signal(str)

    CAL_STANDARDS = ("short", "open", "load")        # required for Apply
    CAL_DISPLAY = ("short", "open", "load", "through")  # incl. optional 2-port

    def __init__(self):
        super().__init__()
        self.setWindowTitle("NanoVNA TDR Radar")
        self.resize(1100, 650)

        # Chirp filter table (None if the .npz is missing).
        self.chirp_f_hz, self.chirp_H = tdr.load_chirp_filter()
        self._db_floor_val = DEFAULT_DB_FLOOR   # current dB-scale floor

        # Calibration state.
        self._cal_busy = False          # a SOL step / apply is in flight
        self._calibrated = False        # corrections currently active
        self._cal_done = set()           # standards captured this sequence
        self._cal_params = None          # (start_hz, stop_hz, points) of seq

        self._build_ui()
        self._start_worker()
        self._refresh_enabled()

    # -- worker / thread plumbing ----------------------------------------- #
    def _start_worker(self):
        self.thread = QtCore.QThread(self)
        self.worker = VnaWorker()
        self.worker.moveToThread(self.thread)

        self.request_connect.connect(self.worker.connect_device)
        self.request_start.connect(self.worker.start_sweeping)
        self.request_cal_step.connect(self.worker.cal_step)
        self.request_cal_apply.connect(self.worker.cal_apply)
        self.request_cal_save.connect(self.worker.cal_save)
        self.request_cal_load.connect(self.worker.cal_load)

        self.worker.connected.connect(self._on_connected)
        self.worker.swept.connect(self._on_swept)
        self.worker.stopped.connect(self._on_stopped)
        self.worker.error.connect(self._on_error)
        self.worker.log.connect(self._set_status)
        self.worker.cal_step_done.connect(self._on_cal_step_done)
        self.worker.cal_applied.connect(self._on_cal_applied)
        self.worker.cal_saved.connect(self._on_cal_saved)
        self.worker.cal_loaded.connect(self._on_cal_loaded)

        self.thread.start()

    # -- UI construction --------------------------------------------------- #
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)

        controls = self._build_controls()
        root.addWidget(controls, 1)          # 1/3 width
        root.addWidget(self._build_plots(), 2)   # 2/3 width

    def _build_controls(self):
        panel = QtWidgets.QWidget()
        panel.setMaximumWidth(320)
        v = QtWidgets.QVBoxLayout(panel)

        # --- Connection ---
        conn_box = QtWidgets.QGroupBox("Connection")
        cv = QtWidgets.QVBoxLayout(conn_box)
        self.connect_btn = QtWidgets.QPushButton("Connect")
        self.connect_btn.clicked.connect(self._toggle_connect)
        self.device_lbl = QtWidgets.QLabel("Not connected.")
        self.device_lbl.setWordWrap(True)
        cv.addWidget(self.connect_btn)
        cv.addWidget(self.device_lbl)
        v.addWidget(conn_box)

        # --- Sweep settings ---
        sweep_box = QtWidgets.QGroupBox("Sweep")
        form = QtWidgets.QFormLayout(sweep_box)

        self.start_freq = QtWidgets.QDoubleSpinBox()
        self.start_freq.setRange(0.05, 4400.0)
        self.start_freq.setDecimals(3)
        self.start_freq.setValue(200.0)
        self.start_freq.setSuffix(" MHz")

        self.stop_freq = QtWidgets.QDoubleSpinBox()
        self.stop_freq.setRange(0.05, 4400.0)
        self.stop_freq.setDecimals(3)
        self.stop_freq.setValue(1500.0)
        self.stop_freq.setSuffix(" MHz")

        self.points_combo = QtWidgets.QComboBox()
        for p in DEFAULT_POINTS:
            self.points_combo.addItem(str(p), p)
        self.points_combo.setCurrentText("201")

        self.power_combo = QtWidgets.QComboBox()
        self.power_combo.addItems(POWER_DESCS)   # default = Maximum

        form.addRow("Start", self.start_freq)
        form.addRow("Stop", self.stop_freq)
        form.addRow("Points", self.points_combo)
        form.addRow("TX power", self.power_combo)
        v.addWidget(sweep_box)

        # --- Run control ---
        self.run_btn = QtWidgets.QPushButton("Start")
        self.run_btn.setCheckable(True)
        self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self._toggle_run)
        v.addWidget(self.run_btn)

        # --- Calibration (1-port SOL) ---
        cal_box = QtWidgets.QGroupBox("Calibration (1-port SOL)")
        cv = QtWidgets.QVBoxLayout(cal_box)

        std_row = QtWidgets.QHBoxLayout()
        self.cal_short_btn = QtWidgets.QPushButton("Short")
        self.cal_open_btn = QtWidgets.QPushButton("Open")
        self.cal_load_btn = QtWidgets.QPushButton("Load")
        self.cal_short_btn.clicked.connect(lambda: self._cal_capture("short"))
        self.cal_open_btn.clicked.connect(lambda: self._cal_capture("open"))
        self.cal_load_btn.clicked.connect(lambda: self._cal_capture("load"))
        for b in (self.cal_short_btn, self.cal_open_btn, self.cal_load_btn):
            std_row.addWidget(b)
        cv.addLayout(std_row)

        # Optional 2-port (S21) through step; also captures thru-reflect.
        self.cal_through_btn = QtWidgets.QPushButton("Through")
        self.cal_through_btn.setToolTip(
            "Connect port 1 to port 2 (S21). Optional and not used by the "
            "S11 TDR; a full 2-port cal also needs an isolation step."
        )
        self.cal_through_btn.clicked.connect(
            lambda: self._cal_capture("through"))
        cv.addWidget(self.cal_through_btn)

        self.cal_apply_btn = QtWidgets.QPushButton("Apply")
        self.cal_apply_btn.clicked.connect(self._cal_apply)
        cv.addWidget(self.cal_apply_btn)

        file_row = QtWidgets.QHBoxLayout()
        self.cal_save_btn = QtWidgets.QPushButton("Save…")
        self.cal_load_file_btn = QtWidgets.QPushButton("Load…")
        self.cal_save_btn.clicked.connect(self._cal_save)
        self.cal_load_file_btn.clicked.connect(self._cal_load)
        file_row.addWidget(self.cal_save_btn)
        file_row.addWidget(self.cal_load_file_btn)
        cv.addLayout(file_row)

        self.cal_status_lbl = QtWidgets.QLabel()
        cv.addWidget(self.cal_status_lbl)
        v.addWidget(cal_box)
        self._update_cal_status()

        # --- TDR settings ---
        tdr_box = QtWidgets.QGroupBox("TDR")
        tform = QtWidgets.QFormLayout(tdr_box)

        # S11 (monostatic) vs S21 (bistatic) source for the TDR.
        self.param_combo = QtWidgets.QComboBox()
        self.param_combo.addItems(("S11", "S21"))

        self.res_spin = QtWidgets.QDoubleSpinBox()
        self.res_spin.setRange(0.1, 100.0)       # cm
        self.res_spin.setDecimals(2)
        self.res_spin.setSingleStep(0.5)
        self.res_spin.setValue(1.0)
        self.res_spin.setSuffix(" cm")
        self.res_spin.valueChanged.connect(self._update_fpad_label)

        self.fpad_lbl = QtWidgets.QLabel()

        # Max displayed range.
        self.range_combo = QtWidgets.QComboBox()
        for r in RANGE_OPTIONS:
            self.range_combo.addItem(f"{r:g} m", r)
        self.range_combo.setCurrentIndex(RANGE_OPTIONS.index(DEFAULT_RANGE_M))
        self.range_combo.currentIndexChanged.connect(self._apply_range)

        # Fixed dB scale floor (rounded to a multiple of 5 on entry).
        self.db_floor_edit = QtWidgets.QLineEdit(str(DEFAULT_DB_FLOOR))
        self.db_floor_edit.setMaximumWidth(70)
        self.db_floor_edit.editingFinished.connect(self._apply_db_floor)

        # Chirp filter: optional toggle (|H|^2 weighting). Disabled if no table.
        self.chirp_btn = QtWidgets.QPushButton("Chirp filter")
        self.chirp_btn.setCheckable(True)
        self.chirp_btn.setEnabled(self.chirp_H is not None)
        if self.chirp_H is None:
            self.chirp_btn.setToolTip("chirp_filt.npz not found")

        # Smooth filter: placeholder for a filter chosen later -- disabled now.
        self.smooth_btn = QtWidgets.QPushButton("Smooth filter")
        self.smooth_btn.setCheckable(True)
        self.smooth_btn.setEnabled(False)
        self.smooth_btn.setToolTip("Reserved for a smoothing filter (TBD)")

        tform.addRow("Parameter", self.param_combo)
        tform.addRow("Resolution", self.res_spin)
        tform.addRow("Padding", self.fpad_lbl)
        tform.addRow("Max range", self.range_combo)
        tform.addRow("dB floor", self.db_floor_edit)
        tform.addRow(self.chirp_btn)
        tform.addRow(self.smooth_btn)
        v.addWidget(tdr_box)
        self._update_fpad_label()

        v.addStretch(1)
        self.status_lbl = QtWidgets.QLabel("")
        self.status_lbl.setWordWrap(True)
        v.addWidget(self.status_lbl)
        return panel

    def _build_plots(self):
        pg.setConfigOptions(antialias=True)
        glw = pg.GraphicsLayoutWidget()

        # --- Top: S11 magnitude (dB) + wrapped phase (deg) on twin axis ---
        self.s11_plot = glw.addPlot(row=0, col=0, title="Measured S11")
        self.s11_plot.showGrid(x=True, y=True, alpha=0.3)
        self.s11_plot.setLabel("bottom", "Frequency", units="MHz")
        self.s11_plot.setLabel("left", "|S11|", units="dB")
        self.s11_plot.getAxis("left").setPen("c")
        # Fixed |S11| scale: -25..0 dB, 5 dB ticks.
        self.s11_plot.setYRange(-25, 0, padding=0)
        self.s11_plot.enableAutoRange(axis="y", enable=False)
        self.s11_plot.getAxis("left").setTickSpacing(5, 5)

        self.mag_curve = self.s11_plot.plot(pen=pg.mkPen("c", width=1.5),
                                            name="|S11| (dB)")

        # Second ViewBox for phase, sharing the X axis.
        self.phase_vb = pg.ViewBox()
        self.s11_plot.showAxis("right")
        self.s11_plot.scene().addItem(self.phase_vb)
        self.s11_plot.getAxis("right").linkToView(self.phase_vb)
        self.phase_vb.setXLink(self.s11_plot)
        self.s11_plot.getAxis("right").setLabel("phase", units="deg")
        self.s11_plot.getAxis("right").setPen("y")
        self.phase_vb.setYRange(-180, 180, padding=0)

        self.phase_curve = pg.PlotCurveItem(pen=pg.mkPen("y", width=1.0))
        self.phase_vb.addItem(self.phase_curve)

        self.s11_plot.vb.sigResized.connect(self._sync_phase_view)

        # --- Bottom: TDR (round-trip range) ---
        self.tdr_plot = glw.addPlot(row=1, col=0,
                                    title=f"TDR — {self.param_combo.currentText()}")
        self.tdr_plot.showGrid(x=True, y=True, alpha=0.3)
        self.tdr_plot.setLabel("bottom", "Range", units="m")
        self.tdr_plot.setLabel("left", "Envelope", units="dB")
        self.tdr_curve = self.tdr_plot.plot(pen=pg.mkPen("m", width=1.5))
        # Fixed dB scale (no autoscale during scans), 10 dB ticks.
        self.tdr_plot.enableAutoRange(axis="y", enable=False)
        self.tdr_plot.getAxis("left").setTickSpacing(10, 10)
        self.param_combo.currentTextChanged.connect(
            lambda t: self.tdr_plot.setTitle(f"TDR — {t}"))
        self._apply_range()       # initial x-range / limits
        self._apply_db_floor()    # initial y-range

        return glw

    def _fpad_hz(self):
        """Padding frequency (Hz) from the resolution control (round-trip)."""
        return tdr.padding_freq_for_resolution(
            self.res_spin.value() / 100.0, roundtrip=True
        )

    def _update_fpad_label(self):
        self.fpad_lbl.setText(f"f_pad ≈ {self._fpad_hz() / 1e9:.2f} GHz")

    def _max_range_m(self):
        return float(self.range_combo.currentData())

    def _apply_range(self):
        m = self._max_range_m()
        # Widen limits before setting the range, else growing the range is
        # clamped back by the previous (smaller) limit.
        self.tdr_plot.setLimits(xMin=0, xMax=m)
        self.tdr_plot.setXRange(0, m, padding=0)

    def _apply_db_floor(self):
        try:
            val = float(self.db_floor_edit.text())
        except ValueError:
            val = self._db_floor_val          # revert to last good value
        val = int(round(val / 5.0)) * 5        # nearest multiple of 5
        val = max(-120, min(-5, val))          # keep strictly below 0 dB
        self._db_floor_val = val
        self.db_floor_edit.setText(str(val))
        self.tdr_plot.setYRange(val, 0, padding=0)

    def _sync_phase_view(self):
        """Keep the phase ViewBox aligned with the magnitude plot."""
        self.phase_vb.setGeometry(self.s11_plot.vb.sceneBoundingRect())
        self.phase_vb.linkedViewChanged(self.s11_plot.vb, self.phase_vb.XAxis)

    # -- control callbacks ------------------------------------------------- #
    def _toggle_connect(self):
        if self.worker.vna is None:
            self.connect_btn.setEnabled(False)
            self._set_status("Connecting...")
            self.request_connect.emit()
        else:
            if self.run_btn.isChecked():
                self._stop_run()
            QtCore.QMetaObject.invokeMethod(
                self.worker, "disconnect_device", Qt.QueuedConnection
            )
            self.device_lbl.setText("Not connected.")
            self.connect_btn.setText("Connect")
            # Disconnecting drops the device's calibration object.
            self._calibrated = False
            self._cal_done = set()
            self._cal_params = None
            self._update_cal_status()
            self._refresh_enabled()
            self._set_status("Disconnected.")

    def _toggle_run(self):
        if self.run_btn.isChecked():
            self.run_btn.setText("Stop")
            self._refresh_enabled()
            self.request_start.emit(
                self.start_freq.value() * 1e6,
                self.stop_freq.value() * 1e6,
                self.points_combo.currentData(),
                self.power_combo.currentText(),
            )
        else:
            self._stop_run()

    # -- calibration callbacks -------------------------------------------- #
    def _cal_capture(self, name):
        params = (self.start_freq.value() * 1e6,
                  self.stop_freq.value() * 1e6,
                  int(self.points_combo.currentData()))
        # Start a fresh SOL sequence if none is active or the grid changed.
        if not self._cal_done or params != self._cal_params:
            self._cal_done = set()
            self._cal_params = params
        self._cal_busy = True
        self._set_status(
            f"Measuring {name.upper()} — keep the {name} standard connected…"
        )
        self._refresh_enabled()
        self.request_cal_step.emit(name, params[0], params[1], params[2])

    def _cal_apply(self):
        self._cal_busy = True
        self._set_status("Computing calibration…")
        self._refresh_enabled()
        self.request_cal_apply.emit()

    def _cal_save(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save calibration", "nanovna.cal",
            "Calibration (*.cal);;All files (*)")
        if fn:
            self._cal_busy = True
            self._refresh_enabled()
            self.request_cal_save.emit(fn)

    def _cal_load(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load calibration", "",
            "Calibration (*.cal);;All files (*)")
        if fn:
            self._cal_busy = True
            self._set_status("Loading calibration…")
            self._refresh_enabled()
            self.request_cal_load.emit(fn)

    def _stop_run(self):
        # Flip the flag directly; the worker loop checks it each sweep.
        self.worker._running = False
        self.run_btn.setText("Stopping...")
        self.run_btn.setEnabled(False)

    # -- worker signal handlers ------------------------------------------- #
    @Slot(dict)
    def _on_connected(self, info):
        self.connect_btn.setText("Disconnect")

        # Populate the points dropdown from what the device reports.
        valid = info.get("Valid Datapoints")
        if valid:
            keep = self.points_combo.currentData()
            self.points_combo.blockSignals(True)
            self.points_combo.clear()
            for p in valid:
                self.points_combo.addItem(str(p), p)
            idx = self.points_combo.findData(keep)
            self.points_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.points_combo.blockSignals(False)

        sn = info.get("Serial Number", "?")
        ver = info.get("Version", "?")
        self.device_lbl.setText(f"Connected.\nSN: {sn}\nFW: {ver}")
        self._refresh_enabled()
        self._set_status("Ready.")

    @Slot(object, object, object)
    def _on_swept(self, freqs, s11, s21):
        freqs_mhz = np.asarray(freqs, dtype=float) / 1e6
        s11 = np.asarray(s11)
        mag = np.abs(s11)
        mag_db = 20.0 * np.log10(np.where(mag > 0, mag, 1e-12))
        phase_deg = np.angle(s11, deg=True)        # wrapped to (-180, 180]

        # Top graph always shows S11.
        self.mag_curve.setData(freqs_mhz, mag_db)
        self.phase_curve.setData(freqs_mhz, phase_deg)

        # Bottom graph: TDR from the selected parameter (S11 or S21).
        data = np.asarray(s21) if self.param_combo.currentText() == "S21" else s11
        rng, env = tdr.compute_tdr(
            freqs, data, self._fpad_hz(),
            roundtrip=True,
            use_chirp=self.chirp_btn.isChecked(),
            chirp_f_hz=self.chirp_f_hz,
            chirp_H=self.chirp_H,
        )
        if env.size:
            mask = rng <= self._max_range_m()
            r, e = rng[mask], env[mask]
            ref = e.max() if e.size and e.max() > 0 else 1.0
            e_db = 20.0 * np.log10(np.clip(e / ref, 1e-7, None))  # 0 dB at peak
            self.tdr_curve.setData(r, e_db)

    @Slot()
    def _on_stopped(self):
        self.run_btn.setChecked(False)
        self.run_btn.setText("Start")
        self._refresh_enabled()
        self._set_status("Stopped.")

    @Slot(str)
    def _on_error(self, msg):
        self._cal_busy = False
        self.run_btn.setChecked(False)
        self.run_btn.setText("Start")
        self._refresh_enabled()
        self._set_status(msg)
        QtWidgets.QMessageBox.warning(self, "NanoVNA", msg)

    @Slot(str, bool, str)
    def _on_cal_step_done(self, name, ok, msg):
        self._cal_busy = False
        if ok:
            self._cal_done.add(name)
            self._set_status(f"Captured {name.upper()}.")
        else:
            self._set_status(f"{name.upper()} failed: {msg}")
            QtWidgets.QMessageBox.warning(self, "Calibration", msg)
        self._update_cal_status()
        self._refresh_enabled()

    @Slot(bool, str)
    def _on_cal_applied(self, ok, msg):
        self._cal_busy = False
        if ok:
            self._calibrated = True
        else:
            QtWidgets.QMessageBox.warning(self, "Calibration", msg)
        self._set_status(msg)
        self._update_cal_status()
        self._refresh_enabled()

    @Slot(bool, str)
    def _on_cal_saved(self, ok, msg):
        self._cal_busy = False
        self._set_status(f"Calibration saved: {msg}" if ok else msg)
        if not ok:
            QtWidgets.QMessageBox.warning(self, "Calibration", msg)
        self._refresh_enabled()

    @Slot(bool, str)
    def _on_cal_loaded(self, ok, msg):
        self._cal_busy = False
        if ok:
            self._calibrated = True
            self._cal_done = set(self.CAL_STANDARDS)
            self._set_status(f"Calibration loaded: {msg}")
        else:
            self._set_status(f"Load failed: {msg}")
            QtWidgets.QMessageBox.warning(self, "Calibration", msg)
        self._update_cal_status()
        self._refresh_enabled()

    # -- helpers ----------------------------------------------------------- #
    def _refresh_enabled(self):
        """Single source of truth for control enable-state."""
        connected = self.worker.vna is not None
        running = self.run_btn.isChecked()
        busy = self._cal_busy
        # Lock the sweep grid while a SOL sequence is in progress so all
        # standards share identical frequencies.
        seq_active = bool(self._cal_done) and not self._calibrated
        idle = connected and not running and not busy

        self.connect_btn.setEnabled(not running and not busy)
        for w in (self.start_freq, self.stop_freq,
                  self.points_combo, self.power_combo):
            w.setEnabled(not running and not busy and not seq_active)
        self.run_btn.setEnabled(connected and not busy)

        for b in (self.cal_short_btn, self.cal_open_btn, self.cal_load_btn,
                  self.cal_through_btn, self.cal_load_file_btn):
            b.setEnabled(idle)
        self.cal_apply_btn.setEnabled(
            idle and set(self.CAL_STANDARDS) <= self._cal_done)
        self.cal_save_btn.setEnabled(idle and self._calibrated)

    def _update_cal_status(self):
        # Green-tint a standard's button once it has been captured.
        btns = {"short": self.cal_short_btn, "open": self.cal_open_btn,
                "load": self.cal_load_btn, "through": self.cal_through_btn}
        for std, b in btns.items():
            b.setStyleSheet(
                "background-color: #2e7d32; color: white;"
                if std in self._cal_done else ""
            )
        marks = "  ".join(
            f"{s[0].upper()}:{'✓' if s in self._cal_done else '·'}"
            for s in self.CAL_DISPLAY
        )
        state = "CALIBRATED" if self._calibrated else "uncalibrated"
        self.cal_status_lbl.setText(f"{marks}    [{state}]")

    def _set_status(self, msg):
        self.status_lbl.setText(msg)

    def closeEvent(self, event):
        self.worker._running = False
        QtCore.QMetaObject.invokeMethod(
            self.worker, "disconnect_device", Qt.BlockingQueuedConnection
        )
        self.thread.quit()
        self.thread.wait(3000)
        super().closeEvent(event)


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
