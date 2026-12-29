import os
import glob
import json
import torch
import torch.nn.functional as F
import numpy as np
import nibabel as nib
import cv2
from tqdm import tqdm

from echo_research.config import load_config
from echo_research.factory import build_model
from echo_research.engine.checkpoint import load_checkpoint
from echo_research.inference import binary_masks_from_logits

def main():
    # 1. Setup paths
    input_dir = "dataset/CAMUS_public/database_nifti"
    output_dir = "all_dataset_predictions"
    os.makedirs(output_dir, exist_ok=True)
    
    config_path = "configs/high_dice_region_only.yaml"
    checkpoint_path = "runs/high_dice_region_only_lv/seed_2026/best.pt"
    policy_path = "runs/high_dice_region_only_lv/seed_2026/threshold_calibration.json"

    # 2. Load Policy
    with open(policy_path) as f:
        policy = json.load(f)
    threshold = policy["best_threshold"]
    keep_largest = policy.get("keep_largest_component", True)
    fill_holes = policy.get("fill_holes", True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 3. Load Model
    print("Loading AI Model...")
    cfg = load_config(config_path)
    model = build_model(cfg)
    load_checkpoint(checkpoint_path, model, map_location=device)
    model.to(device).eval()

    # 4. Find all images
    all_files = glob.glob(os.path.join(input_dir, "patient*", "*.nii.gz"))
    # Filter out _gt files (we only want the actual ultrasound images)
    image_files = [f for f in all_files if not f.endswith("_gt.nii.gz") and not f.endswith("_half_sequence.nii.gz")]
    
    print(f"Found {len(image_files)} total images to process. Starting batch prediction...")

    # 5. Process images one by one
    for file_path in tqdm(image_files, desc="Processing Images"):
        file_name = os.path.basename(file_path).replace(".nii.gz", "")
        
        try:
            # Read NIFTI image
            nii = nib.load(file_path)
            data = nii.get_fdata().squeeze()
            if data.ndim == 3: 
                data = data[..., 0]
                
            # Keep a copy for the final visual overlay (uint8)
            img_vis = ((data - data.min()) / (data.max() - data.min() + 1e-8) * 255).astype(np.uint8)
            # Convert grayscale to BGR for colored overlay
            img_bgr = cv2.cvtColor(img_vis, cv2.COLOR_GRAY2BGR)

            # Preprocess for model (Tensor [1, 1, 256, 256])
            tensor = torch.from_numpy(data).float().unsqueeze(0).unsqueeze(0)
            tensor = F.interpolate(tensor, size=(256, 256), mode="bilinear", align_corners=False)
            
            # Normalize with percentiles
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

            # Post-process mask
            mask_np = (np.asarray(pred_mask) * 255).astype(np.uint8)
            h, w = img_bgr.shape[:2]
            mask_resized = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)
            
            # Create overlay (green tint)
            overlay = img_bgr.copy()
            overlay[mask_resized > 0] = overlay[mask_resized > 0] * 0.5 + np.array([0, 255, 0]) * 0.5
            
            # Save output
            out_path = os.path.join(output_dir, f"{file_name}_overlay.png")
            cv2.imwrite(out_path, overlay)

        except Exception as e:
            print(f"Error processing {file_name}: {e}")

    print(f"✅ Finished! All predictions are saved in '{output_dir}/'")

if __name__ == "__main__":
    main()
