from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import nibabel as nib
except ImportError:  # pragma: no cover - explained at runtime
    nib = None

from .transforms import EchoTransform

LABELS = {"background": 0, "LVendo": 1, "LVmyo": 2, "LA": 3}


@dataclass(frozen=True)
class CAMUSSampleKey:
    patient_id: str
    view: str
    phase: str


def _require_nibabel() -> None:
    if nib is None:
        raise ImportError("nibabel is required for CAMUS NIfTI files. Install project requirements first.")


def resolve_data_dir(root: str | Path, nifti_dir: str = "database_nifti") -> Path:
    root = Path(root).expanduser().resolve()
    candidate = root / nifti_dir
    return candidate if candidate.exists() else root


def _read_ids(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def discover_patient_ids(data_dir: Path) -> List[str]:
    return sorted(p.name for p in data_dir.iterdir() if p.is_dir() and p.name.lower().startswith("patient"))


def _deterministic_split(ids: Sequence[str], val_fraction: float, seed: int) -> Tuple[List[str], List[str]]:
    ids = list(sorted(ids))
    rng = np.random.default_rng(seed)
    perm = np.array(ids, dtype=object)
    rng.shuffle(perm)
    n_val = max(1, int(round(len(perm) * val_fraction))) if len(perm) > 1 else 0
    return sorted(perm[n_val:].tolist()), sorted(perm[:n_val].tolist())


def load_split_ids(
    root: str | Path,
    split: str,
    nifti_dir: str = "database_nifti",
    split_dir: str = "database_split",
    train_file: str = "subgroup_training.txt",
    val_file: str = "subgroup_validation.txt",
    test_file: str = "subgroup_testing.txt",
    val_fraction: float = 0.15,
    seed: int = 2026,
) -> List[str]:
    """Resolve patient-level train/val/test splits with strict leakage protection.

    Explicit files always take precedence. If validation is absent, it is derived only
    from the non-test training pool. Any explicit test IDs are excluded from every
    fallback training/validation pool.
    """
    root = Path(root).expanduser().resolve()
    data_dir = resolve_data_dir(root, nifti_dir)
    dataset_root = data_dir.parent if data_dir.name == nifti_dir else root
    sdir = dataset_root / split_dir
    mapping = {"train": train_file, "val": val_file, "test": test_file}
    if split not in mapping:
        raise ValueError(f"split must be one of {tuple(mapping)}, got {split!r}")
    paths = {k: sdir / v for k, v in mapping.items()}
    explicit = {k: (_read_ids(p) if p.exists() else None) for k, p in paths.items()}
    all_ids = discover_patient_ids(data_dir)
    if not all_ids:
        raise FileNotFoundError(f"No CAMUS patient folders found under {data_dir}")
    all_set = set(all_ids)

    # Validate explicit files before using them.
    for name, ids in explicit.items():
        if ids is not None:
            unknown = set(ids) - all_set
            if unknown:
                raise RuntimeError(f"{name} split contains patient IDs not found in {data_dir}: {sorted(unknown)[:10]}")
    present = [set(v) for v in explicit.values() if v is not None]
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            overlap = present[i] & present[j]
            if overlap:
                raise RuntimeError(f"Explicit CAMUS split files overlap: {sorted(overlap)[:10]}")

    # Fully deterministic development split if no split files exist at all.
    # Publication experiments should still record and freeze this manifest before tuning.
    if all(v is None for v in explicit.values()):
        rng = np.random.default_rng(seed)
        perm = np.array(sorted(all_ids), dtype=object)
        rng.shuffle(perm)
        n_test = max(1, int(round(len(perm) * 0.10)))
        test_auto = sorted(perm[:n_test].tolist())
        train_pool = sorted(perm[n_test:].tolist())
        train_auto, val_auto = _deterministic_split(train_pool, val_fraction, seed)
        return {"train": train_auto, "val": val_auto, "test": test_auto}[split]

    if split == "test" and explicit["test"] is not None:
        return sorted(explicit["test"])
    if split == "val" and explicit["val"] is not None:
        return sorted(explicit["val"])
    if split == "train" and explicit["train"] is not None and explicit["val"] is not None:
        return sorted(explicit["train"])

    test_ids = set(explicit["test"] or [])
    val_ids_explicit = set(explicit["val"] or [])

    if split in {"train", "val"}:
        if explicit["train"] is not None:
            pool = sorted(set(explicit["train"]) - val_ids_explicit - test_ids)
        else:
            pool = sorted(all_set - test_ids - val_ids_explicit)
        if explicit["val"] is not None:
            return pool if split == "train" else sorted(explicit["val"])
        train_ids, val_ids = _deterministic_split(pool, val_fraction, seed)
        return train_ids if split == "train" else val_ids

    # Test file absent. Prefer patients not named by explicit train/val lists.
    if explicit["train"] is not None:
        used = set(explicit["train"]) | set(explicit["val"] or [])
        leftovers = sorted(all_set - used)
        if leftovers:
            return leftovers
    raise RuntimeError(
        "No independent test split can be inferred safely. Provide a test split file or use a fully declared deterministic split."
    )


def validate_split_safety(train_ids: Iterable[str], val_ids: Iterable[str], test_ids: Iterable[str]) -> None:
    tr, va, te = set(train_ids), set(val_ids), set(test_ids)
    collisions = {
        "train∩val": tr & va,
        "train∩test": tr & te,
        "val∩test": va & te,
    }
    bad = {k: sorted(v) for k, v in collisions.items() if v}
    if bad:
        raise RuntimeError(f"Patient leakage detected across splits: {bad}")


def _paths(data_dir: Path, key: CAMUSSampleKey) -> Tuple[Path, Path]:
    base = data_dir / key.patient_id
    stem = f"{key.patient_id}_{key.view}_{key.phase}"
    return base / f"{stem}.nii.gz", base / f"{stem}_gt.nii.gz"


def load_nifti(path: Path) -> Tuple[np.ndarray, Tuple[float, float]]:
    _require_nibabel()
    img = nib.load(str(path))
    arr = np.asarray(img.dataobj, dtype=np.float32).squeeze()
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image after squeeze, got {arr.shape} from {path}")
    zooms = img.header.get_zooms()
    spacing = (float(zooms[0]), float(zooms[1])) if len(zooms) >= 2 else (1.0, 1.0)
    return arr, spacing


def resized_spacing(spacing: Tuple[float, float], original_shape: Tuple[int, int], target_shape: Tuple[int, int]) -> Tuple[float, float]:
    """Physical spacing after resizing an image while preserving field of view."""
    return (
        float(spacing[0]) * float(original_shape[0]) / float(target_shape[0]),
        float(spacing[1]) * float(original_shape[1]) / float(target_shape[1]),
    )


def _target_from_gt(gt: np.ndarray, task: str, structure: str) -> np.ndarray:
    if task == "binary":
        if structure not in LABELS or structure == "background":
            raise ValueError(f"Unknown binary structure {structure!r}")
        return (gt == LABELS[structure]).astype(np.float32)
    if task == "multiclass":
        return gt.astype(np.int64)
    raise ValueError(f"task must be 'binary' or 'multiclass', got {task!r}")


class CAMUSFrameDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        patient_ids: Sequence[str],
        views: Sequence[str] = ("2CH", "4CH"),
        phases: Sequence[str] = ("ED", "ES"),
        task: str = "binary",
        structure: str = "LVendo",
        image_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
        augment_cfg: Dict | None = None,
        nifti_dir: str = "database_nifti",
    ) -> None:
        self.data_dir = resolve_data_dir(root, nifti_dir)
        self.task = task
        self.structure = structure
        self.transform = EchoTransform(image_size=image_size, augment=augment, **(augment_cfg or {}))
        self.keys: List[CAMUSSampleKey] = []
        for pid in patient_ids:
            for view in views:
                for phase in phases:
                    key = CAMUSSampleKey(pid, view, phase)
                    ip, gp = _paths(self.data_dir, key)
                    if ip.exists() and gp.exists():
                        self.keys.append(key)
        if not self.keys:
            raise FileNotFoundError("No valid CAMUS image/ground-truth pairs found for the requested split/views/phases.")

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, idx: int) -> Dict:
        key = self.keys[idx]
        ip, gp = _paths(self.data_dir, key)
        image, spacing = load_nifti(ip)
        gt, _ = load_nifti(gp)
        target = _target_from_gt(gt, self.task, self.structure)
        image_t, target_t = self.transform(image, target, task=self.task)
        out_spacing = resized_spacing(spacing, image.shape, self.transform.image_size)
        return {
            "image": image_t,
            "mask": target_t,
            "image_path": str(ip),
            "mask_path": str(gp),
            "patient_id": key.patient_id,
            "view": key.view,
            "phase": key.phase,
            "spacing": torch.tensor(out_spacing, dtype=torch.float32),
            "original_spacing": torch.tensor(spacing, dtype=torch.float32),
            "original_shape": torch.tensor(image.shape, dtype=torch.int64),
        }


class CAMUSPhasePairDataset(Dataset):
    """Patient/view paired ED+ES samples for functional-consistency training."""

    def __init__(
        self,
        root: str | Path,
        patient_ids: Sequence[str],
        views: Sequence[str] = ("2CH", "4CH"),
        task: str = "binary",
        structure: str = "LVendo",
        image_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
        augment_cfg: Dict | None = None,
        nifti_dir: str = "database_nifti",
    ) -> None:
        self.data_dir = resolve_data_dir(root, nifti_dir)
        self.task = task
        self.structure = structure
        self.transform = EchoTransform(image_size=image_size, augment=augment, **(augment_cfg or {}))
        self.keys: List[Tuple[str, str]] = []
        for pid in patient_ids:
            for view in views:
                ed = CAMUSSampleKey(pid, view, "ED")
                es = CAMUSSampleKey(pid, view, "ES")
                edp = _paths(self.data_dir, ed)
                esp = _paths(self.data_dir, es)
                if all(p.exists() for p in (*edp, *esp)):
                    self.keys.append((pid, view))
        if not self.keys:
            raise FileNotFoundError("No paired ED/ES CAMUS samples found.")

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, idx: int) -> Dict:
        pid, view = self.keys[idx]
        loaded = {}
        # Draw one geometric augmentation state and reuse it for ED and ES.
        state = self.transform.sample_state() if self.transform.augment else None
        for phase in ("ED", "ES"):
            key = CAMUSSampleKey(pid, view, phase)
            ip, gp = _paths(self.data_dir, key)
            image, spacing = load_nifti(ip)
            gt, _ = load_nifti(gp)
            target = _target_from_gt(gt, self.task, self.structure)
            image_t, target_t = self.transform(image, target, task=self.task, state=state)
            out_spacing = resized_spacing(spacing, image.shape, self.transform.image_size)
            loaded[phase.lower()] = {
                "image": image_t,
                "mask": target_t,
                "spacing": torch.tensor(out_spacing, dtype=torch.float32),
                "original_spacing": torch.tensor(spacing, dtype=torch.float32),
                "original_shape": torch.tensor(image.shape, dtype=torch.int64),
            }
        return {
            "image_ed": loaded["ed"]["image"],
            "mask_ed": loaded["ed"]["mask"],
            "image_es": loaded["es"]["image"],
            "mask_es": loaded["es"]["mask"],
            "spacing_ed": loaded["ed"]["spacing"],
            "spacing_es": loaded["es"]["spacing"],
            "original_spacing_ed": loaded["ed"]["original_spacing"],
            "original_spacing_es": loaded["es"]["original_spacing"],
            "original_shape_ed": loaded["ed"]["original_shape"],
            "original_shape_es": loaded["es"]["original_shape"],
            "patient_id": pid,
            "view": view,
        }
