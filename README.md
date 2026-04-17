# Hazard detection (VLM + grounding + segmentation)

Pipeline for **workplace / scene hazard detection**: a vision-language model proposes hazard labels, **Grounding DINO** turns those labels into bounding boxes, and **Segment Anything (SAM)** refines masks from those boxes.

| Step | Model | Role |
|------|--------|------|
| 1 | **Qwen3-VL** (API) | Hazard identification as text (no boxes) |
| 2 | **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`, local GPU) | Text → boxes |
| 3 | **SAM** (`facebook/sam-vit-base`, local GPU) | Box → segmentation masks |

Main notebook: [`vlm_hazard_detection.ipynb`](vlm_hazard_detection.ipynb).

Optional LaTeX write-up lives under [`paper_latex/`](paper_latex/).

## Requirements

- **Python** 3.10+ recommended  
- **NVIDIA GPU** with CUDA for Grounding DINO and SAM (CPU may be impractical for interactive use)  
- **DashScope / Alibaba Cloud** account and API access for Qwen3-VL (OpenAI-compatible endpoint)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install openai            # used by the notebook for the API client
```

For Jupyter:

```bash
pip install jupyter
jupyter notebook vlm_hazard_detection.ipynb
```

## Configuration

Set your VLM API key via environment variables (do **not** commit keys):

```bash
export DASHSCOPE_API_KEY="your-key-here"
```

In the notebook, point the OpenAI client at the DashScope compatible base URL and read the key from `os.environ` (replace any hardcoded credentials before pushing to GitHub). If a key was ever committed, **rotate it** in the provider console.

Default API model name used in the notebook: `qwen3-vl-flash` (adjust if your account exposes a different id).

## Repository layout

| Path | Description |
|------|-------------|
| `vlm_hazard_detection.ipynb` | End-to-end hazard detection notebook |
| `requirements.txt` | Python dependencies |
| `notebooks/` | Helper scripts (e.g. notebook build utilities) |
| `paper_latex/` | Paper sources and figures |
| `results/` | Example outputs / figures |

## License

Add a `LICENSE` file if you want to specify terms for this project.
