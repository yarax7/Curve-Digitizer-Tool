# Curve-Digitizer-Tool

A desktop tool (Python + Tkinter) that turns curve figures from scientific papers into calibrated data.
Open a PDF or an image, auto-digitize or click the figure, check and edit the result, and export it to
`.xlsx`, `.csv` or `.json`.

This repository holds **two versions of the same GUI**. They share the window, editing tools and export
formats. They differ in how **Auto-digitize** reads a figure:

| | `code/`: Basic OCR version | `curve_agent/`: Agentic version |
|---|---|---|
| Auto-digitize engine | Built in: reads PDF vector drawings directly; image analysis + OCR (RapidOCR) for pictures | Ramses' thesis pipeline: agent skills for figure finding, axis reading, curve extraction and quality checks |
| Raster figures | Image analysis + OCR for the axis numbers | Trained curve model (CurveNet), then colour tracing |
| Quality check | You review the points | A checker agent marks each curve accept / review / drop |
| Setup | One Python environment | Two environments (GUI + thesis pipeline) |

## Repository layout

```
Curve-Digitizer-Tool/
├── code/                          Version 1: basic OCR
│   ├── curve_digitizer_gui.py     the window (run this)
│   ├── curve_digitizer.py         calibration, auto-digitizing, export
│   ├── figure_extractor.py        optional DocLayout-YOLO figure finder
│   ├── requirements.txt
│   ├── synthetic/                 synthetic test figures (PDF/PNG + ground-truth JSON)
│   └── Zeng2010_extraction_annotated/   example output on a real paper
│
└── curve_agent/                   Version 2: agentic
    ├── digitizer/                 the GUI, plus the bridge to the pipeline
    │   ├── curve_digitizer_gui.py     the window (run this)
    │   ├── agent_bridge.py            starts the pipeline and converts its result for the GUI
    │   └── gui_worker.py              runs inside the pipeline's environment
    └── ramses_thesis/Code/        Ramses' thesis pipeline (agents, skills, trained models)
```

## Quick start

### Basic OCR version
```bash
cd code
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python curve_digitizer_gui.py
```

### Agentic version
The pipeline runs in its own environment, so its pinned packages don't clash with the GUI's.

```bash
# 1. Pipeline environment
cd curve_agent/ramses_thesis/Code
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision      # install separately first (see the note in requirements.txt)
pip install -r requirements.txt
deactivate

# 2. GUI environment
cd ../../digitizer
python -m venv .venv
source .venv/bin/activate
pip install numpy pillow pdfplumber openpyxl
python curve_digitizer_gui.py
```

The GUI finds the pipeline automatically. If you move it, set `TESIS_CODE` to the pipeline's `Code`
folder and `TESIS_PYTHON` to its Python.

## Output format

Both versions save the same calibration layout: min-x / min-y / max-x / max-y as values plus pixel
positions, physical units, pixel units, and each group of data points in pixels and converted units.
See `code/storage_example.json`.

## Credits

The agentic version uses the figure-to-data pipeline from Ramses' thesis (`curve_agent/ramses_thesis/`).
That code is his work; the GUI only calls it and does not change it.
