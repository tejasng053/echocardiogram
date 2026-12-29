import nibabel as nib
import numpy as np
import cv2
import sys

def main():
    if len(sys.argv) < 3:
        print("Usage: python extract_nifti_to_png.py <input.nii.gz> <output.png>")
        print("Example: python extract_nifti_to_png.py dataset/CAMUS_public/database_nifti/patient0001/patient0001_4CH_ED.nii.gz sample_echo.png")
        return

    nifti_path = sys.argv[1]
    output_image = sys.argv[2]

    print(f"Loading {nifti_path}...")
    nii = nib.load(nifti_path)
    data = nii.get_fdata().squeeze()

    # In case it has multiple channels or time frames, just take the first one
    if data.ndim == 3: 
        data = data[..., 0]

    # Normalize medical data to standard 8-bit image pixels (0 to 255)
    data = ((data - data.min()) / (data.max() - data.min()) * 255).astype(np.uint8)

    cv2.imwrite(output_image, data)
    print(f"Successfully saved as {output_image}!")

if __name__ == "__main__":
    main()
