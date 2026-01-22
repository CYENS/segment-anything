# AGENTS.md

This repo contains the Segment Anything Model (SAM) codebase, plus a small web demo under `demo/`. It supports promptable segmentation (points/boxes) and automatic mask generation for images, with optional ONNX export for browser use.

## Quick Orientation
- `segment_anything/`: Python package with SAM models, predictors, and mask generators.
- `scripts/amg.py`: CLI for automatic mask generation on images/folders.
- `notebooks/`: Example notebooks for predictors, automatic mask generation, and ONNX export.
- `demo/`: React + ONNX web demo (frontend-only).

## Common Tasks

### Install (Python)
- Requires `python>=3.8`, `pytorch>=1.7`, `torchvision>=0.8`.
- From repo root:
  - `pip install -e .`
  - Optional: `pip install opencv-python pycocotools matplotlib onnxruntime onnx`

### Download a Checkpoint
- `vit_h`: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
- `vit_l`: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth
- `vit_b`: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

### Automatic Mask Generation (CLI)
```
python scripts/amg.py \
  --checkpoint /path/to/checkpoint.pth \
  --model-type vit_h \
  --input /path/to/image_or_folder \
  --output /path/to/output_dir
```

### Prompt-Based Segmentation (Python)
```
from segment_anything import SamPredictor, sam_model_registry
sam = sam_model_registry["vit_h"](checkpoint="/path/to/checkpoint.pth")
predictor = SamPredictor(sam)
predictor.set_image(image)
masks, _, _ = predictor.predict(point_coords=..., point_labels=...)
```

## Web Demo (demo/)
- Install: `npm install --g yarn`
- Run: `yarn && yarn start`
- Open: `http://localhost:8081/`
- Update paths in `demo/src/App.tsx` for image, embedding, and ONNX model.

## Notes for Building an Easy Image Segmentation Flow
- Start with `scripts/amg.py` for batch segmentation of a folder.
- For interactive prompts, use `SamPredictor` in a small wrapper script or notebook.
- If you want a browser UI, export an ONNX model and an image embedding, then plug them into the `demo/` app.

## Where to Look First
- Usage details: `README.md`
- Web demo: `demo/README.md`
