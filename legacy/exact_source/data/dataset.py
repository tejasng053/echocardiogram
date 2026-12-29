"""
CAMUS dataset loader for echocardiography segmentation.

Loads NIfTI (.nii.gz) image pairs from the CAMUS_public dataset,
extracts binary masks per cardiac structure, and provides
train/test/val splits using the official CAMUS split text files.
"""

import os
import numpy as np

try:
    import nibabel as nib
except ImportError:
    nib = None
    print("WARNING: nibabel not installed. Install via: pip install nibabel")

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config


def load_nifti_image(filepath):
    """Load a .nii.gz NIfTI image file and return as a numpy array."""
    if nib is None:
        raise ImportError("nibabel is required to load NIfTI files. "
                          "Install via: pip install nibabel")
    img = nib.load(filepath)
    array = np.array(img.dataobj, dtype=np.float32)

    # CAMUS NIfTI images may be (H, W, 1) or (H, W); squeeze to 2-D
    array = np.squeeze(array)

    # If still 3-D, take the first slice
    if array.ndim == 3:
        array = array[:, :, 0]

    return array


def extract_binary_mask(gt_array, structure_label):
    """Extract a binary mask for a specific cardiac structure."""
    return (gt_array == structure_label).astype(np.float32)


def get_patient_ids(split="train"):
    """Return patient IDs for the given split using official CAMUS split files."""
    if split == "train":
        split_file = config.TRAIN_SPLIT_FILE
    elif split == "test":
        split_file = config.TEST_SPLIT_FILE
    elif split == "val":
        split_file = config.VAL_SPLIT_FILE
    else:
        raise ValueError(f"Unknown split: {split}. Use 'train', 'test', or 'val'.")

    if not os.path.exists(split_file):
        raise FileNotFoundError(f"Split file not found: {split_file}")

    with open(split_file, 'r') as f:
        patient_ids = [line.strip() for line in f.readlines() if line.strip()]

    return patient_ids


def get_image_path(patient_id, view, phase, gt=False):
    """Construct the file path for a CAMUS NIfTI image or ground truth."""
    suffix = "_gt" if gt else ""
    filename = f"{patient_id}_{view}_{phase}{suffix}.nii.gz"
    return os.path.join(config.DATA_DIR, patient_id, filename)


def load_dataset(view="2CH", phase="ED", structure="LVendo", split="train"):
    """Load all images and corresponding binary masks for a given configuration."""
    patient_ids = get_patient_ids(split)
    structure_label = config.STRUCTURE_LABELS[structure]

    images = []
    masks = []
    skipped = 0

    for pid in patient_ids:
        img_path = get_image_path(pid, view, phase, gt=False)
        gt_path = get_image_path(pid, view, phase, gt=True)

        if not os.path.exists(img_path) or not os.path.exists(gt_path):
            skipped += 1
            continue

        img = load_nifti_image(img_path)
        gt = load_nifti_image(gt_path)
        mask = extract_binary_mask(gt, structure_label)

        images.append(img)
        masks.append(mask)

    if skipped > 0:
        print(f"WARNING: Skipped {skipped} patients (files not found).")

    print(f"Loaded {len(images)} samples for {split} "
          f"[view={view}, phase={phase}, structure={structure}]")

    return images, masks


def load_train_test(view="2CH", structure="LVendo"):
    """Load combined ED+ES training and test data for a view and structure."""
    train_images, train_masks = [], []
    test_images, test_masks = [], []

    for phase in config.PHASES:
        # Training data
        imgs, msks = load_dataset(view, phase, structure, split="train")
        train_images.extend(imgs)
        train_masks.extend(msks)

        # Test data
        imgs, msks = load_dataset(view, phase, structure, split="test")
        test_images.extend(imgs)
        test_masks.extend(msks)

    print(f"\nTotal training samples: {len(train_images)}")
    print(f"Total test samples:     {len(test_images)}")

    return train_images, train_masks, test_images, test_masks
