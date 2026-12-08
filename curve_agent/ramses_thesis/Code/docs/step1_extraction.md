# Agentic AI System for Scientific Document Understanding: Figure Extraction & Classification

## 1. Project Context & Objectives
This project constitutes the foundational phase of an overarching Master of Science in Artificial Intelligence thesis. The primary objective is to develop an autonomous, agentic AI pipeline capable of parsing unstructured scientific documents (PDFs), detecting visual components, extracting them, and categorizing them by modality. 

This extraction acts as a crucial pre-processing pipeline for downstream tasks, specifically aimed at feeding complex structural data, diagrams, and curves into Large Language Models (LLMs) to enhance their contextual comprehension of scientific literature. Guided by current research objectives in computer vision and machine learning, this system operates entirely locally, avoiding reliance on paid APIs.

## 2. Technical Stack & Hardware Environment
The pipeline is optimized for local execution on Windows PowerShell, leveraging an NVIDIA GeForce RTX 4070 GPU and 96GB of RAM to ensure rapid inference times without out-of-memory bottlenecks. 

### Core Libraries
* **`pymupdf`**: Serves as the rasterization engine. Selected for its ability to natively read PDF files and render them into high-resolution pixel maps (NumPy arrays/PIL Images) without requiring external system dependencies like Poppler.
* **`surya-ocr` (v0.6.0)**: The core document layout and text detection model. Version 0.6.0 was explicitly selected to run natively via PyTorch, bypassing the Docker/vLLM containerization requirements of later versions that cause execution failures on native Windows environments.
* **`transformers`**: Hugging Face's library is utilized to interface with advanced vision-language models, specifically OpenAI's CLIP (for zero-shot classification) and Naver's Donut (for downstream Document Visual Question Answering).
* **`torch` & `torchvision`**: Compiled with CUDA 11.8 support to bind the neural network operations directly to the local GPU hardware.

## 3. Pipeline Architecture
The system is divided into sequential tasks handling everything from ingestion to classification.

* **Task A: Ingestion & Rasterization**
  The system loads a PDF document and iterates through each page, converting it into a 200 DPI RGB image to ensure sufficient resolution for small text detection.
* **Task B: Multi-Stage Layout Detection**
  Instead of utilizing a single object detector, the agent employs a two-step approach:
  1. *Text Line Detection*: Maps the coordinates of every individual string of text on the page.
  2. *Layout Detection*: Identifies the primary spatial blocks of figures, pictures, and diagrams.
* **Task C: Dynamic Framing & Extraction**
  The layout bounding boxes and text bounding boxes are computationally compared. Figures are dynamically cropped out of the page and stored in a raw dataset directory.
* **Task D: Modality Classification**
  Extracted figures are passed through a zero-shot classifier to be sorted into explicit subdirectories (`curves`, `images` and `diagrams`), adhering to specific research requirements for analyzing data plots separately from photographs and from flowcharts or schematics. The classes are defined in one `CLASSES` table in `src/step1_extraction/classify_figures.py`, so adding a class means adding one entry with its prompts.

*Layout note:* since the corpus restructure, the scripts live under `src/step1_extraction/`, run per paper (`--paper <id>` or `--all`), and write to `data/figures/<paper_id>/` with a `figures.json` recording each crop's page, box and class. See the root README for commands.

## 4. Algorithmic Solutions & Challenges

### The Clipping Problem: Semantic Text-Line Merging
**Challenge:** Standard layout models successfully identify the dense visual core of a graph or diagram but consistently draw bounding boxes that shear through peripheral information like $x/y$ axis values, tick marks, and internal scale labels. Using hard-coded pixel padding (e.g., expanding by 50 pixels) is mathematically fragile and causes the bounding box to improperly swallow unrelated paragraph text or figure captions.

**Implementation:** A "Semantic Text-Line Merging" algorithm was developed to dynamically resize bounding boxes based on contextual collisions.
* The algorithm checks if any detected text line geometrically intersects or touches the boundary of a figure.
* If a collision occurs, the figure's bounding box expands just enough to absorb the full text line.
* **The Guardrail:** To prevent over-expansion, the algorithm cross-references the text lines against layout blocks labeled `Caption` or `Text`. If an intersecting text line belongs to a forbidden layout block, the expansion is halted, perfectly isolating the figure from the manuscript's prose.

### Zero-Shot Classification: Curve vs. Image
**Challenge:** Sorting the extracted figures into quantitative plots (curves, line graphs) versus qualitative images (microscopy, CT scans, hardware setups) normally requires thousands of labeled images to train a custom CNN.

**Implementation:** The system utilizes **CLIP** (`clip-vit-base-patch32`), a vision-language model trained on massive image-text pairs. By providing the model with candidate text prompts per class—*"a plot, line chart, or curve graph with numeric axes and coordinates"*, *"a photograph, microscopy image, X-ray scan, or specimen picture"* and *"a flowchart or block diagram with boxes, arrows and text labels"* (plus a schematic/workflow prompt)—the algorithm computes the similarity between the image features and the text embeddings, averages prompts within a class, and applies a softmax across classes. The highest probability dictates the routing of the file, allowing accurate classification without any supervised training.