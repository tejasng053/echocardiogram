import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from echo_research.config import load_config
from echo_research.factory import build_model
from echo_research.engine.checkpoint import load_checkpoint
from echo_research.inference import binary_masks_from_logits

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to input image (PNG/JPG)")
    ap.add_argument("--config", required=True, help="Config file used for training")
    ap.add_argument("--checkpoint", required=True, help="Path to best.pt")
    ap.add_argument("--policy", required=True, help="Path to threshold_calibration.json")
    ap.add_argument("--output", default="prediction.png", help="Path to save the output mask/overlay")
    args = ap.parse_args()

    # Load calibration policy
    with open(args.policy) as f:
        policy = json.load(f)
    threshold = policy["best_threshold"]
    keep_largest = policy.get("keep_largest_component", True)
    fill_holes = policy.get("fill_holes", True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    cfg = load_config(args.config)
    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.to(device).eval()

    # Read image
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {args.image}")
    
    # Preprocess
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Convert to tensor [1, 1, H, W]
    tensor = torch.from_numpy(img_gray).float().unsqueeze(0).unsqueeze(0)
    
    # Resize to 256x256
    tensor = F.interpolate(tensor, size=(256, 256), mode="bilinear", align_corners=False)
    
    # Normalize with percentiles to [0, 1] as done during training
    arr = tensor.detach().cpu().numpy()
    lo, hi = np.percentile(arr, [1.0, 99.0])
    if hi > lo:
        tensor = tensor.clamp(float(lo), float(hi))
    mn, mx = tensor.amin(), tensor.amax()
    if (mx - mn) > 1e-8:
        tensor = (tensor - mn) / (mx - mn)
    else:
        tensor = torch.zeros_like(tensor)
        
    tensor = tensor.to(device)
    
    # Predict
    with torch.no_grad():
        logits = model.generator(tensor)
        
        pred_mask = binary_masks_from_logits(
            logits, 
            threshold=threshold, 
            keep_largest_component=keep_largest, 
            fill_holes=fill_holes
        )[0]
        
    # Convert mask to uint8 image
    mask_np = (np.asarray(pred_mask) * 255).astype(np.uint8)
    
    # Resize mask back to original image size
    h, w = img_bgr.shape[:2]
    mask_resized = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)
    
    # Create overlay (green tint for segmented area)
    overlay = img_bgr.copy()
    overlay[mask_resized > 0] = overlay[mask_resized > 0] * 0.5 + np.array([0, 255, 0]) * 0.5
    
    cv2.imwrite(args.output, overlay)
    print(f"Prediction successfully saved to: {args.output}")

if __name__ == "__main__":
    main()
