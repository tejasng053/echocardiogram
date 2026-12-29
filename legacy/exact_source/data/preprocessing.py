"""
Preprocessing utilities for echocardiography images and masks — IMPROVED.

Handles resizing, normalization, and data augmentation
to prepare inputs for the Pix2Pix GAN.
"""

import numpy as np

try:
    from skimage.transform import resize as sk_resize, rotate as sk_rotate
except ImportError:
    sk_resize = None
    sk_rotate = None
    print("WARNING: scikit-image not installed.")

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import config


def resize_image(image, height=config.IMG_HEIGHT, width=config.IMG_WIDTH):
    """Resize a 2-D image to the target dimensions."""
    if sk_resize is None:
        raise ImportError("scikit-image is required for resizing.")
    return sk_resize(image, (height, width),
                     mode='reflect', anti_aliasing=True,
                     preserve_range=True).astype(np.float32)


def resize_mask(mask, height=config.IMG_HEIGHT, width=config.IMG_WIDTH):
    """Resize a binary mask using nearest-neighbor interpolation."""
    if sk_resize is None:
        raise ImportError("scikit-image is required for resizing.")
    resized = sk_resize(mask, (height, width),
                        order=0, mode='reflect',
                        anti_aliasing=False,
                        preserve_range=True).astype(np.float32)
    return (resized > 0.5).astype(np.float32)


def normalize_image(image):
    """Normalize image pixel values to [0, 1] range."""
    img_min = image.min()
    img_max = image.max()
    if img_max - img_min == 0:
        return np.zeros_like(image)
    return (image - img_min) / (img_max - img_min)


def normalize_mask(mask):
    return mask.astype(np.float32)


def add_channel_dim(array):
    return np.expand_dims(array, axis=-1)


def preprocess_image(image):
    """Full preprocessing pipeline for an input image."""
    image = resize_image(image)
    image = normalize_image(image)
    image = add_channel_dim(image)
    return image


def preprocess_mask(mask):
    """Full preprocessing pipeline for a ground truth mask."""
    mask = resize_mask(mask)
    mask = normalize_mask(mask)
    mask = add_channel_dim(mask)
    return mask


def preprocess_dataset(images, masks):
    """Preprocess a list of images and masks into numpy arrays."""
    proc_images = np.array([preprocess_image(img) for img in images])
    proc_masks = np.array([preprocess_mask(m) for m in masks])
    return proc_images, proc_masks


# ===========================================================================
# DATA AUGMENTATION (IMPROVED)
# ===========================================================================

def augment_pair(image, mask):
    """Apply data augmentation to an image-mask pair."""
    img = image.copy()
    msk = mask.copy()

    # 1. Random horizontal flip
    if config.AUG_FLIP_H and np.random.random() > 0.5:
        img = np.flip(img, axis=1).copy()
        msk = np.flip(msk, axis=1).copy()

    # 2. Random vertical flip
    if config.AUG_FLIP_V and np.random.random() > 0.5:
        img = np.flip(img, axis=0).copy()
        msk = np.flip(msk, axis=0).copy()

    # 3. Random rotation
    if config.AUG_ROTATE_MAX > 0 and sk_rotate is not None:
        angle = np.random.uniform(-config.AUG_ROTATE_MAX, config.AUG_ROTATE_MAX)
        img_2d = img[:, :, 0]
        msk_2d = msk[:, :, 0]
        img_2d = sk_rotate(img_2d, angle, mode='reflect',
                           preserve_range=True).astype(np.float32)
        msk_2d = sk_rotate(msk_2d, angle, order=0, mode='reflect',
                           preserve_range=True).astype(np.float32)
        msk_2d = (msk_2d > 0.5).astype(np.float32)
        img = img_2d[:, :, np.newaxis]
        msk = msk_2d[:, :, np.newaxis]

    # 4. Random brightness jitter
    if config.AUG_BRIGHTNESS > 0:
        delta = np.random.uniform(-config.AUG_BRIGHTNESS, config.AUG_BRIGHTNESS)
        img = np.clip(img + delta, 0.0, 1.0)

    # 5. Random contrast jitter
    if config.AUG_CONTRAST > 0:
        factor = 1.0 + np.random.uniform(-config.AUG_CONTRAST, config.AUG_CONTRAST)
        mean_val = np.mean(img)
        img = np.clip((img - mean_val) * factor + mean_val, 0.0, 1.0)

    return img.astype(np.float32), msk.astype(np.float32)


def augment_dataset(images, masks):
    """Apply augmentation to an entire dataset (one pass)."""
    aug_imgs = []
    aug_msks = []
    for i in range(len(images)):
        a_img, a_msk = augment_pair(images[i], masks[i])
        aug_imgs.append(a_img)
        aug_msks.append(a_msk)
    return np.array(aug_imgs), np.array(aug_msks)
