#!/usr/bin/env python3
import argparse, os, cv2, numpy as np, torch
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

def load_img(p):
    img = cv2.imread(p, cv2.IMREAD_COLOR)
    if img is None: raise FileNotFoundError(f"read fail: {p}")
    return img

def resize_bg(bg, w, h): return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)

def soft_matte(mask_u8, radius):
    if radius <= 0: return (mask_u8/255.0).astype(np.float32)
    k = int(max(1, 2*radius+1))
    blur = cv2.GaussianBlur(mask_u8.astype(np.float32), (k,k), radius)
    m = blur / max(1e-6, blur.max())
    return np.clip(m, 0., 1.).astype(np.float32)

def vis_masks(img, masks, out):
    vis = img.copy(); ov = np.zeros_like(img)
    for m in masks[:20]:
        seg = (m['segmentation'].astype(np.uint8))*255
        cnts,_ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = np.random.randint(0,255,(3,),dtype=np.uint8).tolist()
        cv2.drawContours(ov, cnts, -1, color, thickness=cv2.FILLED)
    vis = cv2.addWeighted(img, 0.6, ov, 0.4, 0)
    cv2.imwrite(out, vis)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--background", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model", default="vit_h", choices=["vit_h","vit_l","vit_b"])
    ap.add_argument("--out", default="outputs/result.jpg")
    ap.add_argument("--pick", default="largest")  # largest 或 index:K
    ap.add_argument("--matte", type=int, default=5)
    ap.add_argument("--device", default="auto")   # cuda|cpu|auto
    ap.add_argument("--alpha", action="store_true")
    args = ap.parse_args()

    device = "cuda" if (args.device=="auto" and torch.cuda.is_available()) else ("cpu" if args.device=="cpu" else args.device)

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError("SAM checkpoint missing: " + args.checkpoint)

    sam = sam_model_registry[args.model](checkpoint=args.checkpoint).to(device)
    gen = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=64,
    )

    img = load_img(args.image); H,W = img.shape[:2]
    bg  = resize_bg(load_img(args.background), W, H)

    masks = gen.generate(img)
    if not masks: raise RuntimeError("No masks generated")

    masks = sorted(masks, key=lambda m: m['area'], reverse=True)
    chosen = masks[0] if args.pick=="largest" else masks[int(args.pick.split(":")[1])]

    seg = chosen['segmentation'].astype(np.uint8)*255
    matte = soft_matte(seg, args.matte)
    matte3 = np.dstack([matte]*3)

    fg = img.astype(np.float32)*matte3
    bgp = bg.astype(np.float32)*(1.0-matte3)
    comp = np.clip(fg+bgp,0,255).astype(np.uint8)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, comp)
    vis_path = os.path.splitext(args.out)[0] + "_masks.jpg"
    vis_masks(img, masks, vis_path)
    if args.alpha:
        rgba = np.dstack([img, (matte*255).astype(np.uint8)])
        cut_path = os.path.splitext(args.out)[0] + "_cutout.png"
        cv2.imwrite(cut_path, rgba)
    print("[OK] Saved:", args.out)
    print("[OK] Saved:", vis_path)

if __name__ == "__main__":
    main()
