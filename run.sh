#!/usr/bin/env bash
# Launch the NanoVNA TDR Radar GUI using the project venv.
cd "$(dirname "$0")"
exec .venv/bin/python nanoradar_gui.py "$@"
