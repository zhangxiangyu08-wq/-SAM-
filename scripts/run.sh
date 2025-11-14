#!/usr/bin/env bash
# Example run script
python sam_bg_replace/main.py \
  --image samples/input.jpg \
  --background samples/bg.jpg \
  --checkpoint checkpoints/sam_vit_h_4b8939.pth \
  --model vit_h \
  --out outputs/result.jpg \
  --pick largest --matte 5 --alpha
