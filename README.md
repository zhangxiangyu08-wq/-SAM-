# SAM Background Replacement

A minimal, ready-to-run project that uses **Segment Anything (SAM)** to automatically segment a foreground in an image and composite it over a new background.

## 1) Environment (CUDA recommended)

```bash
# inside your (conda) env with PyTorch + CUDA
pip install opencv-python pillow numpy matplotlib
pip install segment-anything
# or: pip install segment-anything-py
```

> Install PyTorch with the right CUDA wheel for your server (e.g. cu124).

## 2) Download a SAM checkpoint

Official Meta weights (vit_h recommended):

- `sam_vit_h_4b8939.pth`
- `sam_vit_l_0b3195.pth`
- `sam_vit_b_01ec64.pth`

Place the file in `checkpoints/`:

```bash
# example (vit_h)
wget -O checkpoints/sam_vit_h_4b8939.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

## 3) Run

```bash
python sam_bg_replace/main.py \
  --image samples/input.jpg \
  --background samples/bg.jpg \
  --checkpoint checkpoints/sam_vit_h_4b8939.pth \
  --model vit_h \
  --out outputs/result.jpg \
  --pick largest --matte 5 --alpha
```

Outputs:
- `outputs/result.jpg` : composited result
- `outputs/result_masks.jpg` : mask visualization
- `outputs/result_cutout.png` : RGBA cutout (if `--alpha` given)

## Tips
- If the chosen mask is not the desired object, try `--pick index:1` (or 2, 3…). Masks are sorted by area.
- Increase `--matte` for softer edges; set `--matte 0` for hard edges.
- SAM runs much faster on CUDA. CPU will work but is slow.
