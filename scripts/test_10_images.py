import os
import glob
import random
import cv2
import nibabel as nib
import subprocess

def main():
    # Setup directories
    input_dir = "sample_10_images"
    output_dir = "sample_10_results"
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Grab 10 random patients from the test set
    nifti_path = "dataset/CAMUS_public/database_nifti"
    all_files = glob.glob(os.path.join(nifti_path, "patient*", "*_4CH_ED.nii.gz"))
    
    if len(all_files) == 0:
        print("Could not find dataset images. Make sure CAMUS_DIR is correct.")
        return
        
    random.shuffle(all_files)
    selected_files = all_files[:10]
    
    # 2. Convert them to PNGs and save in input_dir
    print(f"Extracting 10 images to '{input_dir}'...")
    png_paths = []
    for i, file_path in enumerate(selected_files):
        try:
            nii = nib.load(file_path)
            data = nii.get_fdata().squeeze()
            if data.ndim == 3: 
                data = data[..., 0]
            # Normalize to 0-255
            data = ((data - data.min()) / (data.max() - data.min()) * 255).astype("uint8")
            
            out_name = f"image_{i+1}.png"
            out_path = os.path.join(input_dir, out_name)
            cv2.imwrite(out_path, data)
            png_paths.append(out_path)
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            
    # 3. Run predict_image.py on all 10 images
    print(f"\nRunning AI model on the 10 images. Results will be saved to '{output_dir}'...")
    for img_path in png_paths:
        img_name = os.path.basename(img_path)
        out_path = os.path.join(output_dir, f"result_{img_name}")
        
        cmd = [
            "python", "scripts/predict_image.py",
            "--config", "configs/high_dice_region_only.yaml",
            "--checkpoint", "runs/high_dice_region_only_lv/seed_2026/best.pt",
            "--policy", "runs/high_dice_region_only_lv/seed_2026/threshold_calibration.json",
            "--image", img_path,
            "--output", out_path
        ]
        
        print(f"Processing {img_name} -> {out_path} ...")
        # Run silently
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
    print("\n✅ Done! Open the folder 'sample_10_results' to see all 10 AI predictions.")

if __name__ == "__main__":
    main()
