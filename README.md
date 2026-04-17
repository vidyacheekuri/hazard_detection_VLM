# Hazard detection with VLM, grounding, segmentation, and metric3D

This repository implements an **end-to-end perception stack** for construction / workplace safety: a **vision–language model (VLM)** proposes hazard descriptions, **open-vocabulary detection** localizes them in the image, **SAM** refines pixel masks, **monocular depth** lifts the scene to **3D** with a simple metric calibration, and **proximity analytics** flag pairs of objects that are unusually close in 3D.

The runnable artifact is **[`vlm_hazard_detection.ipynb`](vlm_hazard_detection.ipynb)** (single-image pipeline). A separate generator script in [`notebooks/build_full_methodology_nb.py`](notebooks/build_full_methodology_nb.py) can build a longer methodology notebook aligned with the LaTeX paper under [`paper_latex/`](paper_latex/).

---

## What the pipeline does

```mermaid
flowchart LR
  A[RGB image] --> B[Qwen3-VL API]
  B --> C[Hazard labels JSON]
  C --> D[Grounding DINO]
  D --> E[Boxes + scores]
  E --> F[SAM]
  F --> G[Per-hazard masks]
  G --> H[Depth Anything V2]
  H --> I[Metric depth + 3D centroids]
  I --> J[Proximity table + alerts]
  I --> K[Visual summary + JSON]
```

| Stage | Step | Component | Role |
|-------|------|-----------|------|
| Semantic | 1 | **Qwen3-VL** (`qwen3-vl-flash`) via **DashScope OpenAI-compatible API** | Inspect the image; return **only** a JSON array of short hazard strings (no boxes). |
| Spatial | 2–3 | **Grounding DINO** [`IDEA-Research/grounding-dino-tiny`](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | For each label, predict a **bounding box** and confidence in image space. |
| Visualization | 4 | Matplotlib / PIL | Draw boxes on the RGB image; save `hazard_detection_output.png`. |
| Crops | 5 | PIL | Crop each hazard region for inspection; crops are sized for SAM-style refinement. |
| Segmentation | 6 | **SAM** [`facebook/sam-vit-base`](https://huggingface.co/facebook/sam-vit-base) | Turn each box into a **boolean mask** over the full image. |
| Depth | 7 | **Depth Anything V2** [`depth-anything/Depth-Anything-V2-Small-hf`](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | Dense **relative** depth map \(Z_{\mathrm{rel}}\) via Hugging Face `pipeline(task="depth-estimation")`. |
| 3D | 8 | Geometry + calibration | Default **pinhole intrinsics** from image size and assumed FOV (~60°); pick the **largest** localized box as a scale reference with assumed width `RHO_X` (metres). Rescale \(Z_{\mathrm{rel}}\) to **metric** depth; **back-project** mask pixels and take **median depth** for a **3D centroid** per hazard. |
| Analytics | 9 | Pandas | **Pairwise** 3D and horizontal distances; `PROXIMITY_FLAG` when distance is below `PROXIMITY_THRESH_M` (default **2.0 m**). Simple **keyword** entity types: worker / machinery / hazard_object. |
| Output | 10 | Matplotlib + JSON | Three-panel figure (`pipeline_output.png`): RGB+boxes+masks, mask blend, metric depth with centroids; **summary table**; **`pipeline_results.json`** with calibration, per-hazard metadata, and proximity pairs; **printed safety alerts** (keyword-based risk buckets). |

---

## VLM contract (Step 1)

The notebook sends the image as a **data URL** and uses a fixed **inspector-style prompt**: list every visible safety hazard as **short, concrete** phrases (e.g. “cable on floor near desk”), and respond with **only** a JSON array of strings—no markdown or explanation.

The parser strips optional model artifacts (e.g. fenced code blocks, certain tags), finds the outermost `[` … `]`, and `json.loads` the result. If parsing fails, you get an empty label list—check the printed raw VLM output in that case.

---

## Hardware and runtime

- **GPU strongly recommended** for Grounding DINO, SAM, and Depth Anything (the notebook selects `cuda` when available, otherwise `cpu`).
- **Qwen3-VL** runs **remotely**; you only need network access and a valid API key.
- First runs download Hugging Face weights for DINO, SAM, and depth (ensure enough disk and a stable connection).

---

## Environment setup

### Using `requirements.txt` (local / Cursor)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install openai jupyter
```

[`requirements.txt`](requirements.txt) pins core numerics and the `torch` / `transformers` stack; install **matching** `torch` and `torchvision` builds from [PyTorch](https://pytorch.org/get-started/locally/) if your platform needs a specific CUDA wheel.

### Notebook’s quick install cell

The first code cell uses a minimal `pip` line (`openai`, `pillow`, `matplotlib`, `transformers`, `torch`, `torchvision`, `scipy`, `pandas`). For a reproducible environment, prefer **`requirements.txt`** plus any extra packages the depth pipeline needs in your setup (often already pulled in via `transformers`).

---

## API configuration (DashScope / Qwen3-VL)

Do **not** commit API keys. Use an environment variable and construct the client in code, for example:

```bash
export DASHSCOPE_API_KEY="your-key-here"
```

In Python (pattern only—match this in the notebook):

```python
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
```

Default model id in the notebook: **`qwen3-vl-flash`**. Replace if your project uses another compatible model name.

If a key was ever committed to git, **revoke and rotate** it in the provider console before publishing the repository.

---

## Data: Google Colab vs local

The notebook’s **data-loading cell** is written for **Colab**:

- Mounts Google Drive.
- Expects a zip at a path like  
  `ZIP_PATH = "/content/drive/MyDrive/Safety_Robot_Test/robot_pictures.zip"`.
- Extracts to `EXTRACT_DIR` (e.g. `/content/robot_pictures_unzipped`).
- Sets `img_name` (e.g. `img-10.jpeg`) and builds `IMAGE_PATH`.

**On your machine**, replace that cell with a local path, for example:

```python
IMAGE_PATH = "/path/to/your/image.jpg"
image = Image.open(IMAGE_PATH).convert("RGB")
```

The rest of the pipeline is path-agnostic once `image` is an RGB `PIL.Image`.

---

## Outputs (artifacts)

| Artifact | Description |
|----------|-------------|
| `hazard_detection_output.png` | RGB with Grounding DINO boxes and labels. |
| `pipeline_output.png` | Three-panel summary: RGB+boxes+SAM overlays, SAM-only blend, metric depth + centroid markers. |
| `pipeline_results.json` | Image size, calibration (`reference_box`, `scale_factor`, `rho_x_m`), list of hazards (label, box, DINO score, mask pixel count, 3D centroid, entity type), optional `proximity_pairs`. |

Console output includes a **hazard summary table**, a **proximity DataFrame** (in environments that support `display`), **keyword-based “safety alerts”**, and counts of hazard vs proximity warnings.

---

## Methodology notebook and paper

- **`paper_latex/`** — LaTeX sources (`templateArxiv.tex`, `references.bib`, styles, figures). Build locally with your usual LaTeX toolchain; generated aux/log/pdf files are gitignored.
- **`notebooks/build_full_methodology_nb.py`** — Programmatically builds a **dual-stream / fusion** narrative notebook (semantic + depth + 3D fusion, downstream metrics) consistent with the paper’s methodology section. Outputs mentioned in that script include paths such as `results/metrics_summary.csv` when that full notebook is run end-to-end.

---

## Limitations and assumptions (important for interpretation)

- **Single image** — No temporal tracking; video would require looping or a separate tracker.
- **Metric depth** is **approximate**: scale comes from one reference box and an assumed real width **`RHO_X`** (metres). For serious metrology, use **calibrated intrinsics** and measured reference sizes.
- **Entity typing** and **risk labels** in Step 9–10 are **heuristic** (keyword rules), not a certified safety engine.
- **VLM labels** can be noisy or incomplete; Grounding DINO may miss or mis-localize rare phrasings.
- The notebook may contain **Colab-only** imports (e.g. `google.colab`); comment or guard those cells when running locally.

---

## Repository layout

| Path | Purpose |
|------|---------|
| `vlm_hazard_detection.ipynb` | Main end-to-end demo (10 steps). |
| `requirements.txt` | Pinned Python dependencies for local work. |
| `notebooks/` | Notebook generation / utilities. |
| `paper_latex/` | Paper source and figures. |
| `results/` | Example result images (as checked in). |

---

## License

Add a `LICENSE` file if you want to specify terms for this project.
