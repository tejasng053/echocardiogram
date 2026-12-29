from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


@dataclass
class AugmentState:
    flip_h: bool
    angle: float
    translate_x: int
    translate_y: int
    scale: float
    brightness: float
    contrast: float
    gamma: float


class EchoTransform:
    def __init__(
        self,
        image_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
        horizontal_flip_prob: float = 0.5,
        rotation_deg: float = 10.0,
        translation_fraction: float = 0.0,
        scale_jitter: float = 0.0,
        brightness: float = 0.10,
        contrast: float = 0.10,
        gamma_jitter: float = 0.0,
        percentile_normalization: bool = True,
    ) -> None:
        self.image_size = tuple(image_size)
        self.augment = augment
        self.horizontal_flip_prob = float(horizontal_flip_prob)
        self.rotation_deg = float(rotation_deg)
        self.translation_fraction = float(translation_fraction)
        self.scale_jitter = float(scale_jitter)
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.gamma_jitter = float(gamma_jitter)
        self.percentile_normalization = percentile_normalization
        values = np.asarray(
            [
                *self.image_size,
                self.horizontal_flip_prob,
                self.rotation_deg,
                self.translation_fraction,
                self.scale_jitter,
                self.brightness,
                self.contrast,
                self.gamma_jitter,
            ],
            dtype=float,
        )
        if not np.isfinite(values).all():
            raise ValueError("Transform parameters must be finite")
        if len(self.image_size) != 2 or any(int(size) <= 0 for size in self.image_size):
            raise ValueError(f"image_size must contain two positive dimensions, got {self.image_size}")
        if not 0.0 <= self.horizontal_flip_prob <= 1.0:
            raise ValueError("horizontal_flip_prob must be within [0, 1]")
        if self.rotation_deg < 0.0:
            raise ValueError("rotation_deg must be non-negative")
        if not 0.0 <= self.translation_fraction < 1.0:
            raise ValueError("translation_fraction must be within [0, 1)")
        if not 0.0 <= self.scale_jitter < 1.0:
            raise ValueError("scale_jitter must be within [0, 1) so scale stays positive")
        if min(self.brightness, self.contrast, self.gamma_jitter) < 0.0:
            raise ValueError("brightness, contrast, and gamma_jitter must be non-negative")
        if self.contrast > 1.0 or self.gamma_jitter >= 1.0:
            raise ValueError("contrast must be <= 1 and gamma_jitter must be < 1")

    def sample_state(self) -> AugmentState:
        return AugmentState(
            flip_h=bool(np.random.random() < self.horizontal_flip_prob),
            angle=float(np.random.uniform(-self.rotation_deg, self.rotation_deg)) if self.rotation_deg else 0.0,
            translate_x=int(round(np.random.uniform(-self.translation_fraction, self.translation_fraction) * self.image_size[1])) if self.translation_fraction else 0,
            translate_y=int(round(np.random.uniform(-self.translation_fraction, self.translation_fraction) * self.image_size[0])) if self.translation_fraction else 0,
            scale=float(np.random.uniform(1.0 - self.scale_jitter, 1.0 + self.scale_jitter)) if self.scale_jitter else 1.0,
            brightness=float(np.random.uniform(-self.brightness, self.brightness)) if self.brightness else 0.0,
            contrast=float(1.0 + np.random.uniform(-self.contrast, self.contrast)) if self.contrast else 1.0,
            gamma=float(np.random.uniform(1.0 - self.gamma_jitter, 1.0 + self.gamma_jitter)) if self.gamma_jitter else 1.0,
        )

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.percentile_normalization:
            arr = x.detach().cpu().numpy()
            lo, hi = np.percentile(arr, [1.0, 99.0])
            if hi > lo:
                x = x.clamp(float(lo), float(hi))
        mn, mx = x.amin(), x.amax()
        if (mx - mn) > 1e-8:
            x = (x - mn) / (mx - mn)
        else:
            x = torch.zeros_like(x)
        return x

    def __call__(self, image: np.ndarray, mask: np.ndarray, task: str, state: AugmentState | None = None):
        img = torch.from_numpy(np.ascontiguousarray(image)).float().unsqueeze(0)
        if task == "binary":
            m = torch.from_numpy(np.ascontiguousarray(mask)).float().unsqueeze(0)
        else:
            m = torch.from_numpy(np.ascontiguousarray(mask)).long().unsqueeze(0).float()

        img = F.interpolate(img.unsqueeze(0), size=self.image_size, mode="bilinear", align_corners=False).squeeze(0)
        m = F.interpolate(m.unsqueeze(0), size=self.image_size, mode="nearest").squeeze(0)
        img = self._normalize(img)

        if self.augment:
            state = state or self.sample_state()
            # Photometric changes precede affine transforms so artificial zero-filled
            # borders remain zero rather than being brightened by the brightness offset.
            img = torch.clamp((img - 0.5) * state.contrast + 0.5 + state.brightness, 0.0, 1.0)
            if abs(state.gamma - 1.0) > 1e-8:
                img = TF.adjust_gamma(img, gamma=state.gamma)
            if state.flip_h:
                img = TF.hflip(img)
                m = TF.hflip(m)
            if abs(state.angle) > 1e-8 or state.translate_x or state.translate_y or abs(state.scale - 1.0) > 1e-8:
                img = TF.affine(
                    img,
                    angle=state.angle,
                    translate=[state.translate_x, state.translate_y],
                    scale=state.scale,
                    shear=[0.0, 0.0],
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0.0,
                )
                m = TF.affine(
                    m,
                    angle=state.angle,
                    translate=[state.translate_x, state.translate_y],
                    scale=state.scale,
                    shear=[0.0, 0.0],
                    interpolation=InterpolationMode.NEAREST,
                    fill=0.0,
                )

        if task == "binary":
            m = (m > 0.5).float()
        else:
            m = m.squeeze(0).round().long()
        return img, m
