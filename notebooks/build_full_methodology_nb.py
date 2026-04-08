#!/usr/bin/env python3
"""Generate Safety_Robot_full_methodology.ipynb — full dual-stream pipeline per templateArxiv.tex."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "Safety_Robot_full_methodology.ipynb"

def cell(typ, src, meta=None):
    c = {"cell_type": typ, "metadata": meta or {}, "source": [ln + "\n" for ln in src.splitlines()]}
    if typ == "code":
        c["execution_count"] = None
        c["outputs"] = []
    return c

cells = []

cells.append(cell("markdown", r"""# Dual-stream fusion for construction safety (full methodology)

This notebook implements the pipeline described in **templateArxiv.tex** (`Methodology`, §§semantic stream, depth, fusion, downstream):

| Stage | Implementation |
|-------|------------------|
| **Semantic–spatial** | Vision–language model (VLM) for hazard/object reasoning + coarse boxes; **SAM** (Segment Anything family; paper: SAM3 / SAM2) for mask refinement |
| **Metric depth** | Monocular depth (**Depth Anything V2–class** model on HF); scale via Eq. (paper): \(Z_{\mathrm{metric}} = Z_{\mathrm{ref}}\, Z_{\mathrm{rel}}/Z_{\mathrm{rel}}(u_r,v_r)\) with \(Z_{\mathrm{ref}} = L_{\mathrm{ref}}\, f_x / (p \,\rho_x)\) |
| **Fusion** | Back-projection \(\mathbf{X} = Z \mathbf{K}^{-1}[u,v,1]^\top\); mask centroids \(\mathbf{p}_i\) |
| **Downstream** | \(d_{3D}\), \(d_{\mathrm{horiz}}\), \(d_{\mathrm{plane}}\); proximity flags; simplified geofence (sphere); HMI distance table |

**Assumptions for publication:** (1) Camera intrinsics \(\mathbf{K}\): supply real \(f_x,f_y,c_x,c_y\) from calibration or EXIF when available; defaults below are **approximate** wide-angle estimates. (2) **Single image** — trajectories in the paper are noted; this notebook evaluates **one frame** (extend with video for spatiotemporal). (3) SAM3 public weights may differ; we use **`facebook/sam-vit-base`** (SAM ViT) as the mask refiner aligned with Kirillov et al. / Ravi et al.

**Outputs for Results:** `results/metrics_summary.csv`, per-image JSON under `results/`.

**Running in Cursor:** choose a kernel whose Python already has `torch`, `transformers`, etc. If so, set environment variable `SKIP_PIP=1` (or in the first cell set `SKIP_PIP = True`) to skip the pip-install cell and run faster offline.
"""))

cells.append(cell("code", r'''# --- Dependencies (Colab / local GPU recommended) ---
# Set SKIP_PIP=1 in the environment, or SKIP_PIP=True below, to skip when running in Cursor with deps already installed.
import os
SKIP_PIP = os.environ.get('SKIP_PIP', '0') == '1'
# SKIP_PIP = True  # uncomment to always skip pip in this notebook only

# Python 3.12+ needs numpy>=1.26 (do NOT pin numpy==1.23.x — no wheels for 3.12).
# Pandas 2.x on Py3.13 wants numexpr>=2.10.2.
# torch + torchvision MUST be the same build (mixed conda/pip installs → "torchvision::nms does not exist").
import sys, subprocess

def pip_install(*pkgs):
    cmd = [sys.executable, '-m', 'pip', 'install', '-U'] + list(pkgs)
    print(' '.join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise RuntimeError(
            'pip install failed. For PyTorch on GPU see https://pytorch.org/get-started/locally/ '
            '(install torch+torchvision from the same wheel index). On Anaconda, prefer: '
            'conda install -c pytorch pytorch torchvision'
        )

if SKIP_PIP:
    print('SKIP_PIP: skipped pip install.')
else:
    # Pins avoid breaking common conda extras (streamlit/gradio want pandas<3, pillow<12; numba/opencv want numpy<2.3).
    pip_install(
        'transformers>=4.48.0', 'accelerate>=0.33.0', 'safetensors>=0.4.3',
        'pillow>=10.0.0,<12', 'matplotlib>=3.8.0', 'pandas>=2.0.0,<3',
        'numpy>=1.26.0,<2.3', 'scipy>=1.14.0',
        'numexpr>=2.10.2',
    )
    # Install torch+torchvision in a second step so torchvision is always upgraded to match torch
    # (one pip line can upgrade torch only and leave old torchvision → torchvision::nms errors).
    pip_install('torch', 'torchvision')
    # Colab often ships scipy built against a different numpy; re-pair after torch stack
    try:
        import google.colab  # noqa: F401
        pip_install('numpy', 'scipy')
    except ImportError:
        pass
    print('pip OK')
'''))

cells.append(cell("code", r'''import os, re, json, math
import sys, subprocess
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# Colab: avoid numpy↔scipy mismatch (ImportError: _center from numpy._core.umath) before transformers pulls scipy
try:
    import scipy.linalg  # noqa: F401
except Exception as e:
    print('Repairing numpy/scipy:', e)
    subprocess.check_call(
        [sys.executable, '-m', 'pip', 'install', '-U', '--no-cache-dir', 'numpy>=1.26,<2.3', 'scipy>=1.14.0']
    )
    raise RuntimeError(
        'numpy/scipy were reinstalled. In Colab: Runtime → Restart session, then Run all from the top.'
    ) from e

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageOps
import matplotlib.pyplot as plt

from transformers import AutoProcessor, pipeline
try:
    from transformers import Qwen2_5_VLForConditionalGeneration as QwenVLModel
except Exception:
    QwenVLModel = None
from transformers import AutoModelForCausalLM, SamModel, SamProcessor

# ---------------------------------------------------------------------------
# Paths & reproducibility
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path('.').resolve()
IMAGES_DIR = PROJECT_ROOT / 'images'
RESULTS_DIR = PROJECT_ROOT / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.float16 if DEVICE == 'cuda' else torch.float32

# Models (swap for stronger results / paper ablation)
VLM_MODEL_ID = os.environ.get('VLM_MODEL_ID', 'Qwen/Qwen2.5-VL-3B-Instruct')
SAM_MODEL_ID = os.environ.get('SAM_MODEL_ID', 'facebook/sam-vit-base')
DEPTH_MODEL_ID = os.environ.get('DEPTH_MODEL_ID', 'depth-anything/Depth-Anything-V2-Small-hf')

# Paper downstream thresholds (meters)
TAU_EXCAVATION_M = 1.5
TAU_MACHINERY_M = 2.0

# Intrinsics: OVERRIDE with calibrated values for journal experiments
# Default: approximate fx,fy in pixels for a medium-wide FOV (NOT field-calibrated)
def default_intrinsics(W: int, H: int, fov_deg: float = 55.0) -> np.ndarray:
    """Pinhole K from image size and horizontal FOV assumption."""
    fx = (W / 2.0) / math.tan(math.radians(fov_deg / 2.0))
    fy = fx  # square pixels assumption; set separately if known
    cx, cy = W / 2.0, H / 2.0
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

# Metric calibration (paper): L_ref known size (m), p pixel span, rho_x (m/px at sensor).
# If rho unknown, use Z_ref ≈ L_ref * fx / p  (fx in px), consistent with similar triangles in pixel space.
RHO_X = 1.0  # set to measured physical pixel pitch (m/px) when available from sensor + focal length
L_REF_M = float(os.environ.get('L_REF_M', '2.1'))  # e.g. door height (paper example)
# Auto: if True, use first "person/worker" bbox height as p with L_REF_M = average person height (m)
AUTO_REF_FROM_PERSON = os.environ.get('AUTO_REF', '1') == '1'
PERSON_HEIGHT_PRIOR_M = float(os.environ.get('PERSON_HEIGHT_M', '1.7'))

# SAM: expand VLM box before prompting (reduces truncated objects; tune 0.05–0.12)
SAM_BOX_PAD_FRAC = float(os.environ.get('SAM_BOX_PAD', '0.08'))
# Depth figure: robust percentile range on an interior crop (hides typical monocular edge artifacts)
DEPTH_VIZ_MARGIN_FRAC = float(os.environ.get('DEPTH_VIZ_MARGIN', '0.04'))
DEPTH_VIZ_PCT_LO = float(os.environ.get('DEPTH_VIZ_PCT_LO', '2'))
DEPTH_VIZ_PCT_HI = float(os.environ.get('DEPTH_VIZ_PCT_HI', '98'))

print('DEVICE:', DEVICE, '| RESULTS_DIR:', RESULTS_DIR)
'''))

cells.append(cell("markdown", "## 1. Taxonomy & VLM prompts (semantic stream, Stage 1)\n"))

cells.append(cell("code", r'''TAXONOMY_TEXT = """
Fall:
- Falls from roofs
- Falls from ladders
- Falls from scaffolding
- Falls through openings & weak surfaces
- Falls from elevated equipment

Struck-by:
- Struck-by falling objects
- Struck-by moving vehicles & equipment
- Struck-by swinging objects
- Struck-by flying objects
- Struck-by collapsing structures

Caught-in/between:
- Trench & excavation collapses
- Caught-in machinery & equipment
- Caught between heavy equipment & fixed objects
- Structure collapse entrapment
- Caught Under overturned equipment

Electrical:
- Contact with overhead power lines
- Direct Contact with energized electrical equipment
- Electrical explosions & arc flash
- Improper grounding & faulty wiring
- Water & electricity hazards

Structure failures:
- Scaffold collapse
- Building or roof collapse
- Excavation or tunnel collapse
- Bridge or crane failure

Vehicle and heavy equipment accidents:
- Forklift & equipment tip-overs
- Cranes & boom equipment failures
- Vehicle backing accidents
- Run-over by construction vehicles
- Struck in Work zone traffic

Explosion and chemical exposure:
- Gas leaks leading to explosions
- Flammable liquids or vapors igniting
- Chemical spills & hazardous material exposure
- Oxygen deficiency in confined spaces
- Hot work accidents (welding, cutting, grinding)

Confined space and oxygen deficiency:
- Toxic gas exposure
- Entrapment in confined spaces
- Suffocation due to lack of oxygen
- Explosion risks in confined spaces

Environmental & weather:
- Heat stress & heat stroke
- Cold stress & hypothermia
- Lightning strikes
- Wind-related accidents
""".strip()

def taxonomy_leaf_list(tax_text: str):
    leaves = []
    for line in tax_text.splitlines():
        line = line.strip()
        if line.startswith('- '):
            leaves.append(line[2:].strip())
    return leaves

TAXONOMY_LEAVES = taxonomy_leaf_list(TAXONOMY_TEXT)

PROMPT_A_SCENE = (
    "You are an expert construction and workplace safety inspector. "
    "Analyze this PHOTO. Describe visible people, PPE, cables, openings, equipment, materials, "
    "electrical items, and trip hazards with spatial relationships."
)

PROMPT_B_SCENARIO = (
    "You are an expert safety manager. From the DESCRIPTION below (you do not see the image), "
    "list plausible taxonomy categories.\n\n"
    "RULES:\n1) Only taxonomy bullets (exact text).\n2) Return 2–6 categories.\n3) Be conservative.\n\n"
    "SITE DESCRIPTION:\n{scene}\n\nTAXONOMY:\n{taxonomy}\n\n"
    "OUTPUT:\nSelected categories:\n- <exact bullet>\n\nJustifications:\n- <bullet>: <short reason>\n"
)

PROMPT_C_FILTER = (
    "You CAN see the image. Output only visible Object/Hazard pairs.\n"
    "Format:\nObject: ...\nHazard: ...\n"
    "If no hazard, output nothing.\n\n"
    "CANDIDATE SCENARIOS (verify visually):\n{scenario}\n"
)

PROMPT_D_OBJECT = (
    "TASK: locate object: {object_name}\n"
    "Draw a TIGHT axis-aligned box around ONLY this object. Exclude unrelated furniture, walls, and floor.\n"
    "Return ONE box (ratios 0–1).\n"
    "Final [{object_name}] ratio center: (x = ..., y = ...) | Box size: width = ..., height = ...\n"
)
PROMPT_D_HUMAN_OBJECT = (
    "TASK: interaction zone for: {object_name}\n"
    "Tight box around the worker AND the named hazard/object they interact with (contact region).\n"
    "Exclude unrelated background.\n"
    "Final [{object_name}] ratio center: (x = ..., y = ...) | Box size: width = ..., height = ...\n"
)
PROMPT_D_PINCH_ZONE = (
    "TASK: pinch/entrapment zone for: {object_name}\n"
    "Tight box on the pinch/entrapment region only.\n"
    "Final pinch-zone ratio center: (x = ..., y = ...) | Box size: width = ..., height = ...\n"
)

HAZARD_LOCALIZATION_MODE = {
    "Direct Contact with energized electrical equipment": "human_object",
    "Contact with overhead power lines": "human_object",
    "Water & electricity hazards": "human_object",
    "Improper grounding & faulty wiring": "object",
    "Electrical explosions & arc flash": "object",
    "Falls from ladders": "object",
    "Falls from scaffolding": "object",
    "Falls from roofs": "object",
    "Falls through openings & weak surfaces": "object",
    "Falls from elevated equipment": "object",
    "Struck-by moving vehicles & equipment": "human_object",
    "Struck-by swinging objects": "human_object",
    "Struck-by flying objects": "human_object",
    "Struck-by falling objects": "human_object",
    "Struck-by collapsing structures": "human_object",
    "Caught between heavy equipment & fixed objects": "pinch_zone",
    "Caught-in machinery & equipment": "pinch_zone",
    "Structure collapse entrapment": "pinch_zone",
    "Trench & excavation collapses": "pinch_zone",
    "Caught Under overturned equipment": "pinch_zone",
    "Suffocation due to lack of oxygen": "human_object",
    "Toxic gas exposure": "human_object",
    "Explosion risks in confined spaces": "human_object",
    "Entrapment in confined spaces": "pinch_zone",
    "Gas leaks leading to explosions": "object",
    "Flammable liquids or vapors igniting": "object",
    "Chemical spills & hazardous material exposure": "object",
    "Oxygen deficiency in confined spaces": "human_object",
    "Hot work accidents (welding, cutting, grinding)": "human_object",
    "Heat stress & heat stroke": "human_object",
    "Cold stress & hypothermia": "human_object",
    "Lightning strikes": "object",
    "Wind-related accidents": "object",
    "Forklift & equipment tip-overs": "human_object",
    "Cranes & boom equipment failures": "human_object",
    "Vehicle backing accidents": "human_object",
    "Run-over by construction vehicles": "human_object",
    "Struck in Work zone traffic": "human_object",
    "Scaffold collapse": "human_object",
    "Building or roof collapse": "human_object",
    "Excavation or tunnel collapse": "human_object",
    "Bridge or crane failure": "human_object",
}

def choose_localization_prompt(selected_bullets, object_name):
    modes = [HAZARD_LOCALIZATION_MODE.get(b, "object") for b in selected_bullets]
    priority = {"pinch_zone": 3, "human_object": 2, "object": 1}
    best = "object"
    for m in modes:
        if priority.get(m, 1) > priority.get(best, 1):
            best = m
    if best == "pinch_zone":
        return PROMPT_D_PINCH_ZONE.format(object_name=object_name), best
    if best == "human_object":
        return PROMPT_D_HUMAN_OBJECT.format(object_name=object_name), best
    return PROMPT_D_OBJECT.format(object_name=object_name), best
'''))

cells.append(cell("markdown", "## 2. VLM inference helpers\n"))

cells.append(cell("code", r'''vlm_processor = AutoProcessor.from_pretrained(VLM_MODEL_ID, trust_remote_code=True)
if QwenVLModel is not None:
    vlm_model = QwenVLModel.from_pretrained(VLM_MODEL_ID, trust_remote_code=True, torch_dtype=DTYPE).to(DEVICE)
else:
    vlm_model = AutoModelForCausalLM.from_pretrained(VLM_MODEL_ID, trust_remote_code=True, torch_dtype=DTYPE).to(DEVICE)
vlm_model.eval()

def run_vlm(image: Image.Image, text: str, max_new_tokens: int = 512) -> str:
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]
    prompt = vlm_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = vlm_processor(text=[prompt], images=[image], return_tensors="pt")
    inputs = {k: v.to(DEVICE) if hasattr(v, "to") else v for k, v in inputs.items()}
    gen_kw = dict(max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.08)
    with torch.no_grad():
        try:
            out = vlm_model.generate(**inputs, **gen_kw)
        except TypeError:
            out = vlm_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    decoded = vlm_processor.batch_decode(out, skip_special_tokens=True)[0]
    if "assistant" in decoded:
        decoded = decoded.rsplit("assistant", 1)[-1]
    return decoded.strip()

def parse_object_hazard_lines(text: str):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    pairs, cur_obj = [], None
    for l in lines:
        l2 = re.sub(r'^[-*•]\s*', '', l).strip()
        if re.match(r'(?i)^object\s*:', l2):
            cur_obj = l2.split(':', 1)[1].strip()
        elif re.match(r'(?i)^hazard\s*:', l2) and cur_obj:
            pairs.append({"object": cur_obj, "hazard": l2.split(':', 1)[1].strip()})
            cur_obj = None
    return pairs

def extract_selected_bullets(scenario_text: str, valid_leaves):
    m = re.search(r'Selected categories:\s*(.*?)(?:Justifications:|$)', scenario_text, flags=re.S | re.I)
    if not m:
        return []
    block = m.group(1)
    lines = [re.sub(r'^[-*•]\s*', '', l.strip()) for l in block.splitlines() if l.strip()]
    valid = set(valid_leaves)
    out, seen = [], set()
    for l in lines:
        if l in valid and l not in seen:
            out.append(l)
            seen.add(l)
    return out

def parse_bbox_ratio(text: str):
    """Parse (cx, cy, bw, bh) in [0,1] from VLM text; prefer labeled x,y,width,height over arbitrary trailing numbers."""
    if not (text or "").strip():
        return None
    flat = re.sub(r'\s+', ' ', text.strip())
    for pat in (
        r'(?i)x\s*=\s*([\d.]+)\s*[|,]?\s*y\s*=\s*([\d.]+).*?(?:width|w)\s*=\s*([\d.]+).*?(?:height|h)\s*=\s*([\d.]+)',
        r'(?i)center.*?x\s*=\s*([\d.]+).*?y\s*=\s*([\d.]+).*?(?:width|w)\s*=\s*([\d.]+).*?(?:height|h)\s*=\s*([\d.]+)',
    ):
        m = re.search(pat, flat)
        if m:
            x, y, w, h = map(float, m.groups())
            if all(0 <= v <= 1.001 for v in (x, y, w, h)):
                return max(0, min(1, x)), max(0, min(1, y)), max(0, min(1, w)), max(0, min(1, h))
    for line in reversed(text.strip().splitlines()):
        nums = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', line)
        if len(nums) >= 4:
            quad = [float(nums[i]) for i in range(-4, 0)]
            if all(0 <= v <= 1.01 for v in quad):
                x, y, w, h = quad
                return max(0, min(1, x)), max(0, min(1, y)), max(0, min(1, w)), max(0, min(1, h))
    nums = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', text)
    if len(nums) < 4:
        return None
    x, y, w, h = map(float, nums[-4:])
    return max(0, min(1, x)), max(0, min(1, y)), max(0, min(1, w)), max(0, min(1, h))

def ratio_to_xyxy(img_w, img_h, cx, cy, bw, bh):
    box_w, box_h = bw * img_w, bh * img_h
    x1 = cx * img_w - box_w / 2
    y1 = cy * img_h - box_h / 2
    x2 = cx * img_w + box_w / 2
    y2 = cy * img_h + box_h / 2
    return (
        int(max(0, min(img_w - 1, x1))),
        int(max(0, min(img_h - 1, y1))),
        int(max(0, min(img_w - 1, x2))),
        int(max(0, min(img_h - 1, y2))),
    )

def expand_crop_xyxy(img_w, img_h, x1, y1, x2, y2, pad=0.30):
    bw, bh = x2 - x1, y2 - y1
    px, py = int(bw * pad), int(bh * pad)
    return max(0, x1 - px), max(0, y1 - py), min(img_w - 1, x2 + px), min(img_h - 1, y2 + py)

def expand_xyxy_frac(img_w: int, img_h: int, box: Tuple[int, int, int, int], pad_frac: float) -> Tuple[int, int, int, int]:
    """Expand a pixel box by pad_frac of image size (for SAM prompts)."""
    x1, y1, x2, y2 = box
    px = int(max(2, pad_frac * img_w))
    py = int(max(2, pad_frac * img_h))
    return (
        max(0, x1 - px), max(0, y1 - py),
        min(img_w - 1, x2 + px), min(img_h - 1, y2 + py),
    )

print('VLM loaded:', VLM_MODEL_ID)
'''))

cells.append(cell("markdown", "## 3. SAM — Stage 2 mask refinement (Segment Anything family)\n"))

cells.append(cell("code", r'''sam_processor = SamProcessor.from_pretrained(SAM_MODEL_ID)
sam_model = SamModel.from_pretrained(SAM_MODEL_ID).to(DEVICE)
sam_model.eval()

def sam_mask_from_box(image_rgb: Image.Image, box_xyxy: Tuple[int, int, int, int]) -> np.ndarray:
    """Return boolean HxW mask; box in pixel xyxy on full image.

    Uses ``multimask_output=False`` so the mask decoder returns the single-mask head (SAM paper / HF default for
    box prompts). The previous code always took mask index 0 of three multimasks, which is often not the best cutout.
    """
    x1, y1, x2, y2 = box_xyxy
    W, H = image_rgb.size
    box_xyxy = (
        max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)
    )
    if box_xyxy[2] <= box_xyxy[0] or box_xyxy[3] <= box_xyxy[1]:
        return np.zeros((H, W), dtype=bool)
    input_boxes = [[[float(box_xyxy[0]), float(box_xyxy[1]), float(box_xyxy[2]), float(box_xyxy[3])]]]
    inputs = sam_processor(image_rgb, input_boxes=input_boxes, return_tensors='pt')
    inputs = {k: v.to(DEVICE) if hasattr(v, 'to') else v for k, v in inputs.items()}
    with torch.no_grad():
        out = sam_model(**inputs, multimask_output=False)
    ip = getattr(sam_processor, 'image_processor', None) or sam_processor
    try:
        masks = ip.post_process_masks(
            out.pred_masks.cpu(),
            inputs['original_sizes'].cpu(),
            inputs['reshaped_input_sizes'].cpu(),
        )
    except Exception:
        masks = sam_processor.post_process_masks(
            out.pred_masks,
            inputs['original_sizes'],
            inputs['reshaped_input_sizes'],
        )
    m = masks[0]
    if hasattr(m, 'numpy'):
        m = m.numpy()
    if m.ndim == 4:
        m = m[0, 0]
    elif m.ndim == 3:
        m = m[0]
    mh, mw = m.shape[-2], m.shape[-1]
    if (mw, mh) != (W, H):
        mi = Image.fromarray((m > 0.5).astype(np.uint8) * 255)
        mi = mi.resize((W, H), Image.NEAREST)
        m = np.array(mi) > 127
    else:
        m = m > 0.5
    return m.astype(bool)

print('SAM loaded:', SAM_MODEL_ID)
'''))

cells.append(cell("markdown", r"## 4. Monocular depth — relative \(Z_{\mathrm{rel}}\) (Depth Anything–class)\n"))

cells.append(cell("code", r'''depth_pipe = pipeline(
    task='depth-estimation',
    model=DEPTH_MODEL_ID,
    device=0 if DEVICE == 'cuda' else -1,
)

def relative_depth_map(image_rgb: Image.Image) -> np.ndarray:
    """HxW positive map; treat as Z_rel proportional to scene depth along optical ray."""
    out = depth_pipe(image_rgb)
    if isinstance(out, list):
        out = out[0]
    d = out['predicted_depth']
    if hasattr(d, 'numpy'):
        z = d.numpy()
    else:
        z = np.array(d, dtype=np.float32)
    if z.ndim > 2:
        z = z.squeeze()
    W, H = image_rgb.size
    if z.shape != (H, W):
        z_img = Image.fromarray(z.astype(np.float32), mode='F')
        z_img = z_img.resize((W, H), Image.BILINEAR)
        z = np.array(z_img, dtype=np.float32)
    z = np.maximum(z, 1e-6)
    return z

print('Depth pipe:', DEPTH_MODEL_ID)
'''))

cells.append(cell("markdown", "## 5. Metric calibration (paper Eqs.) and fusion\n"))

cells.append(cell("code", r'''def sample_z(Z: np.ndarray, u: float, v: float) -> float:
    H, W = Z.shape
    ui = int(np.clip(round(u), 0, W - 1))
    vi = int(np.clip(round(v), 0, H - 1))
    return float(Z[vi, ui])


def metric_depth_map(Z_rel: np.ndarray, ur: int, vr: int, L_ref_m: float, p_px: float,
                     fx: float, rho_x: float) -> Tuple[np.ndarray, float, float]:
    """Paper: Z_ref = L_ref * fx / (p * rho_x); s = Z_ref / Z_rel(ur,vr); Z_metric = s * Z_rel."""
    zrv = sample_z(Z_rel, ur, vr)
    Z_ref = (L_ref_m * fx) / max(p_px * rho_x, 1e-6)
    s = Z_ref / max(zrv, 1e-9)
    Z_metric = s * Z_rel
    return Z_metric.astype(np.float64), float(s), float(Z_ref)


def backproject_point(u: float, v: float, Z: float, K: np.ndarray) -> np.ndarray:
    """X = Z * K^{-1} [u,v,1]^T (paper)."""
    Kinv = np.linalg.inv(K)
    vec = np.array([u, v, 1.0], dtype=np.float64)
    return Z * (Kinv @ vec)


def mask_centroid_3d(mask: np.ndarray, Z_metric: np.ndarray, K: np.ndarray) -> np.ndarray:
    """p_i = (1/|M|) sum Z_metric(u,v) * K^{-1}[u,v,1]^T over mask pixels."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.array([np.nan, np.nan, np.nan])
    Kinv = np.linalg.inv(K)
    acc = np.zeros(3, dtype=np.float64)
    for u, v in zip(xs.astype(np.float64), ys.astype(np.float64)):
        Z = Z_metric[int(v), int(u)]
        acc += Z * (Kinv @ np.array([u, v, 1.0]))
    return acc / len(xs)
'''))

cells.append(cell("markdown", "## 6. Downstream safety analytics (paper §Downstream)\n"))

cells.append(cell("code", r'''def d_3d(p_i: np.ndarray, p_j: np.ndarray) -> float:
    if np.any(np.isnan(p_i)) or np.any(np.isnan(p_j)):
        return float('nan')
    return float(np.linalg.norm(p_i - p_j))


def d_horiz(p_i: np.ndarray, p_j: np.ndarray) -> float:
    if np.any(np.isnan(p_i)) or np.any(np.isnan(p_j)):
        return float('nan')
    return float(np.sqrt((p_i[0] - p_j[0]) ** 2 + (p_i[1] - p_j[1]) ** 2))


def d_plane(p_w: np.ndarray, n: np.ndarray, q: np.ndarray) -> float:
    """|n^T (p_w - q)| / ||n||_2"""
    if np.any(np.isnan(p_w)):
        return float('nan')
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        return float('nan')
    return float(abs(np.dot(n, p_w - q)) / nn)


def classify_entity(object_name: str) -> str:
    o = object_name.lower()
    if any(k in o for k in ('person', 'worker', 'human', 'man', 'woman')):
        return 'worker'
    if any(k in o for k in ('forklift', 'vehicle', 'machine', 'crane', 'equipment')):
        return 'machinery'
    if any(k in o for k in ('opening', 'hole', 'edge', 'excavat', 'trench')):
        return 'opening_zone'
    return 'hazard_object'


def proximity_report(nodes: List[Dict]) -> pd.DataFrame:
    rows = []
    workers = [n for n in nodes if n['etype'] == 'worker']
    hazards = [n for n in nodes if n['etype'] != 'worker']
    for w in workers:
        for h in hazards:
            tau = TAU_MACHINERY_M if h['etype'] == 'machinery' else TAU_EXCAVATION_M
            d3 = d_3d(w['p'], h['p'])
            dh = d_horiz(w['p'], h['p'])
            rows.append({
                'worker': w['name'], 'hazard': h['name'],
                'd_3d_m': d3, 'd_horiz_m': dh,
                'tau_m': tau,
                'proximity_3d_flag': bool(np.isfinite(d3) and d3 < tau),
                'proximity_horiz_flag': bool(np.isfinite(dh) and dh < tau),
            })
    if not rows and len(nodes) > 1:
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                d3 = d_3d(nodes[i]['p'], nodes[j]['p'])
                dh = d_horiz(nodes[i]['p'], nodes[j]['p'])
                tau = TAU_EXCAVATION_M
                rows.append({
                    'worker': nodes[i]['name'], 'hazard': nodes[j]['name'],
                    'd_3d_m': d3, 'd_horiz_m': dh, 'tau_m': tau,
                    'proximity_3d_flag': bool(np.isfinite(d3) and d3 < tau),
                    'proximity_horiz_flag': bool(np.isfinite(dh) and dh < tau),
                })
    return pd.DataFrame(rows)


def geofence_sphere_intrusion(center: np.ndarray, radius: float, point: np.ndarray) -> bool:
    if np.any(np.isnan(point)) or np.any(np.isnan(center)):
        return False
    return d_3d(center, point) <= radius


def opening_plane_distance_worker(worker_p: np.ndarray, opening_centroid: np.ndarray) -> float:
    """Horizontal floor plane: n = e_z, q = opening point projected."""
    n = np.array([0.0, 0.0, 1.0])
    q = opening_centroid.copy()
    return d_plane(worker_p, n, q)
'''))

cells.append(cell("markdown", "## 7. End-to-end pipeline (one image)\n"))

cells.append(cell("code", r'''def vlm_localize_box(image: Image.Image, object_name: str, selected_bullets: List[str],
                     W: int, H: int) -> Optional[Tuple[int, int, int, int]]:
    loc_prompt, _ = choose_localization_prompt(selected_bullets, object_name)
    loc_text = run_vlm(image, loc_prompt, max_new_tokens=320)
    parsed = parse_bbox_ratio(loc_text)
    if parsed is None:
        return None
    cx, cy, bw, bh = parsed
    return ratio_to_xyxy(W, H, cx, cy, bw, bh)


def run_full_pipeline(image_path: Path, fov_deg: float = 55.0,
                      save_vis: bool = True) -> Dict[str, Any]:
    """Dual-stream + fusion + analytics; returns dict for JSON/CSV."""
    image_path = Path(image_path)
    im0 = ImageOps.exif_transpose(Image.open(image_path)).convert('RGB')
    W, H = im0.size
    K = default_intrinsics(W, H, fov_deg=fov_deg)

    # --- Semantic stream (VLM) ---
    scene_text = run_vlm(im0, PROMPT_A_SCENE, max_new_tokens=650)
    scenario_text = run_vlm(im0, PROMPT_B_SCENARIO.format(scene=scene_text, taxonomy=TAXONOMY_TEXT), max_new_tokens=650)
    selected = extract_selected_bullets(scenario_text, TAXONOMY_LEAVES)
    objhaz = run_vlm(im0, PROMPT_C_FILTER.format(scenario=scenario_text), max_new_tokens=550)
    pairs = parse_object_hazard_lines(objhaz)

    entities: List[Dict] = []
    for idx, pair in enumerate(pairs):
        name = pair['object']
        box = vlm_localize_box(im0, name, selected, W, H)
        if box is None:
            continue
        mask = sam_mask_from_box(im0, box)
        entities.append({
            'id': idx, 'name': name, 'hazard': pair['hazard'],
            'bbox': list(box), 'mask': mask, 'etype': classify_entity(name),
        })

    # Depth stream
    Z_rel = relative_depth_map(im0)

    # Calibration reference (paper): person height prior or largest box / center
    p_px = 100.0
    ur, vr = W // 2, H // 2
    L_use = L_REF_M
    person_boxes = [e['bbox'] for e in entities if e['etype'] == 'worker'] if entities else []
    if entities and AUTO_REF_FROM_PERSON and person_boxes:
        x1, y1, x2, y2 = person_boxes[0]
        p_px = max(float(y2 - y1), 1.0)
        ur = int((x1 + x2) / 2)
        vr = int((y1 + y2) / 2)
        L_use = PERSON_HEIGHT_PRIOR_M
    elif entities:
        bb = max(entities, key=lambda e: e['bbox'][3] - e['bbox'][1])
        x1, y1, x2, y2 = bb['bbox']
        p_px = max(float(y2 - y1), 1.0)
        ur = int((x1 + x2) / 2)
        vr = int((y1 + y2) / 2)
        L_use = L_REF_M

    Z_metric, scale_s, Z_ref = metric_depth_map(Z_rel, ur, vr, L_use, p_px, K[0, 0], RHO_X)

    nodes = []
    for e in entities:
        p_vec = mask_centroid_3d(e['mask'], Z_metric, K)
        nodes.append({'name': e['name'], 'hazard': e['hazard'], 'etype': e['etype'], 'p': p_vec, 'id': e['id']})

    df_prox = proximity_report(nodes)
    out = {
        'image': str(image_path.name),
        'n_hazards': len(pairs),
        'n_segmented': len(entities),
        'selected_categories': selected,
        'calibration': {'Z_ref_m': Z_ref, 'scale_s': scale_s, 'ur': ur, 'vr': vr, 'p_px': p_px, 'L_ref_m': L_use, 'rho_x': RHO_X},
        'nodes': [{k: v for k, v in n.items() if k != 'p'} | {'p_m': n['p'].tolist()} for n in nodes],
        'proximity_table': df_prox.to_dict('records') if len(df_prox) else [],
    }

    if save_vis and entities:
        fig, ax = plt.subplots(1, 3, figsize=(14, 5))
        ax[0].imshow(im0)
        ax[0].set_title('RGB + SAM overlays')
        overlay = np.array(im0).copy()
        for e in entities:
            c = np.zeros_like(overlay); c[e['mask']] = [255, 0, 0]
            overlay = np.clip(overlay.astype(np.float32) * 0.6 + c.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)
        ax[1].imshow(overlay)
        ax[1].set_title('SAM masks (red)')
        imd = ax[2].imshow(Z_metric, cmap='magma')
        ax[2].set_title('Z_metric (calibrated)')
        plt.colorbar(imd, ax=ax[2], fraction=0.046)
        for a in ax:
            a.axis('off')
        fig.suptitle(f"{image_path.name} | hazards={len(pairs)} segmented={len(entities)}")
        plt.tight_layout()
        outp = RESULTS_DIR / f"viz_{image_path.stem}.png"
        plt.savefig(outp, dpi=150, bbox_inches='tight')
        plt.show()
        out['viz_path'] = str(outp)

    # JSON (no masks)
    js_path = RESULTS_DIR / f"metrics_{image_path.stem}.json"
    with open(js_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    out['json_path'] = str(js_path)
    return out
'''))

cells.append(cell("markdown", "## 8. Batch run (Results tables)\n"))

cells.append(cell("code", r'''def batch_images(pattern: str = '*', extensions=('.jpg', '.jpeg', '.png', '.webp')):
    rows = []
    for p in sorted(IMAGES_DIR.glob(pattern)):
        if p.suffix.lower() not in extensions:
            continue
        try:
            r = run_full_pipeline(p, save_vis=True)
            rows.append({
                'image': r['image'], 'n_hazards': r['n_hazards'], 'n_segmented': r['n_segmented'],
                'Z_ref_m': r['calibration']['Z_ref_m'], 'scale_s': r['calibration']['scale_s'],
                'n_proximity_flags': sum(1 for x in r['proximity_table'] if x.get('proximity_3d_flag')),
            })
        except Exception as ex:
            rows.append({'image': p.name, 'error': str(ex)})

    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / 'metrics_summary.csv'
    df.to_csv(csv_path, index=False)
    print('Wrote', csv_path)
    return df

# --- Run one example (edit path) ---
# EXAMPLES_DIR = PROJECT_ROOT / 'paper_latex' / 'images'
# if EXAMPLES_DIR.is_dir():
#     IMAGES_DIR = EXAMPLES_DIR

test_name = os.environ.get('TEST_IMAGE', '')
if test_name:
    p = IMAGES_DIR / test_name
    if p.is_file():
        print(run_full_pipeline(p))
    else:
        print('Skip TEST_IMAGE, not found:', p)
else:
    print('Set TEST_IMAGE=foo.jpg or call run_full_pipeline(Path(...)) / batch_images()')
'''))

cells.append(cell("markdown", r"""## 9. Google Drive — test images from `robot_pictures.zip`

Default path matches **My Drive → `Safety_Robot_Test` → `robot_pictures.zip`**. On Colab, Drive is mounted if needed; the zip is extracted to `robot_pictures_unzipped/` under the project root.

**Override path:** set env `ROBOT_PICTURES_ZIP` to a full path of your zip.

Run the next cell and **enter the image file name** when prompted (e.g. `testimg10.jpg`). Names in subfolders inside the zip are found automatically.
"""))

cells.append(cell("code", r'''# --- Google Drive / Colab: pick one image from robot_pictures.zip ---
import zipfile
import shutil

# Default: My Drive / Safety_Robot_Test / robot_pictures.zip
ROBOT_ZIP = Path(os.environ.get('ROBOT_PICTURES_ZIP', '/content/drive/MyDrive/Safety_Robot_Test/robot_pictures.zip'))
EXTRACT_DIR = PROJECT_ROOT / 'robot_pictures_unzipped'


def _ensure_drive_mounted():
    if Path('/content/drive/MyDrive').is_dir():
        return True
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=False)
        return True
    except ImportError:
        return False


def ensure_robot_zip_extracted() -> Optional[Path]:
    zpath = Path(ROBOT_ZIP)
    if not zpath.is_file():
        if not _ensure_drive_mounted():
            print('Not on Colab or Drive not available. Set ROBOT_PICTURES_ZIP to a local zip path.')
            return None
    if not zpath.is_file():
        print('Zip not found:', zpath)
        return None
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = EXTRACT_DIR / '.zip_mtime'
    mtime = str(zpath.stat().st_mtime)
    if not (stamp.is_file() and stamp.read_text() == mtime):
        shutil.rmtree(EXTRACT_DIR, ignore_errors=True)
        EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, 'r') as zf:
            zf.extractall(EXTRACT_DIR)
        stamp.write_text(mtime)
    return EXTRACT_DIR


def find_image_in_tree(root: Path, name: str) -> Optional[Path]:
    name = Path(name).name
    if not name:
        return None
    if (root / name).is_file():
        return root / name
    for p in root.rglob(name):
        if p.is_file():
            return p
    return None


root = ensure_robot_zip_extracted()
if root is None:
    print('Skipping: could not extract robot pictures zip.')
else:
    fname = input('Image filename inside the zip (e.g. testimg10.jpg): ').strip()
    pic = find_image_in_tree(root, fname)
    if pic is None:
        print('Not found:', repr(fname))
        files = sorted({p.name for p in root.rglob('*') if p.is_file()})[:40]
        print('Example names in zip:', files)
    else:
        print('Running pipeline on:', pic)
        print(run_full_pipeline(pic, save_vis=True))
'''))

nb = {
    'nbformat': 4,
    'nbformat_minor': 0,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
    },
    'cells': cells,
}

OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
print('Wrote', OUT)
