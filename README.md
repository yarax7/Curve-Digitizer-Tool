# Curve Digitizer Tool

A desktop tool (Python + Tkinter) that turns curve figures from scientific papers into calibrated data.
Open a PDF or an image, auto-digitize or click the figure, check and edit the result, and export it to
`.xlsx`, `.csv` or `.json`.

This repository holds **two versions of the same GUI**. They share the window, editing tools and export
formats. They differ in how **Auto-digitize** reads a figure:

| | `basic_ocr_gui/` | `agentic_gui/` |
|---|---|---|
| Auto-digitize engine | Built in: reads PDF vector drawings directly; image analysis + OCR (RapidOCR) for pictures | Ramses' thesis pipeline: agent skills for figure finding, axis reading, curve extraction and quality checks |
| Raster figures | Image analysis + OCR for the axis numbers | Trained curve model (CurveNet), then colour tracing |
| Quality check | You review the points | A checker agent marks each curve accept / review / drop |
| Setup | Install requirements and run | Separate environment for the thesis pipeline, then run |

## Repository layout

```
Curve-Digitizer-Tool/
├── basic_ocr_gui/                 Version 1: basic OCR
│   ├── curve_digitizer_gui.py     the window (run this)
│   ├── curve_digitizer.py         calibration, auto-digitizing, export
│   ├── figure_extractor.py        optional DocLayout-YOLO figure finder
│   ├── requirements.txt
│   ├── synthetic/                 synthetic test figures (PDF/PNG + ground-truth JSON)
│   └── Zeng2010_extraction_annotated/   example output on a real paper
│
└── agentic_gui/                   Version 2: agentic
    ├── digitizer/                 the GUI, plus the bridge to the pipeline
    │   ├── curve_digitizer_gui.py     the window (run this)
    │   ├── agent_bridge.py            starts the pipeline and converts its result for the GUI
    │   └── gui_worker.py              runs inside the pipeline's environment
    └── ramses_thesis/Code/        Ramses' thesis pipeline (agents, skills, trained models)
```

## Quick start

### Basic OCR version
```bash
cd basic_ocr_gui
pip install -r requirements.txt
python curve_digitizer_gui.py
```

### Agentic version
The thesis pipeline runs in its own environment, so its pinned packages don't clash with the GUI's.
The GUI finds it automatically at `ramses_thesis/Code/.venv`.

```bash
# 1. Pipeline environment (one-time setup)
cd agentic_gui/ramses_thesis/Code
python -m venv .venv
.venv/bin/pip install torch torchvision      # Windows: .venv\Scripts\pip
.venv/bin/pip install -r requirements.txt

# 2. Run the GUI
cd ../../digitizer
pip install numpy pillow pdfplumber openpyxl
python curve_digitizer_gui.py
```

If you move the pipeline somewhere else, set `TESIS_CODE` to its `Code` folder and `TESIS_PYTHON` to
its Python.

## Output format

Both versions save the same calibration layout: min-x / min-y / max-x / max-y as values plus pixel
positions, physical units, pixel units, and each group of data points in pixels and converted units.
See `basic_ocr_gui/storage_example.json`.

## Credits

The agentic version uses the figure-to-data pipeline from Ramses' thesis (`agentic_gui/ramses_thesis/`).
That code is his work; the GUI only calls it and does not change it.
