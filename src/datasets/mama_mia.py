"""Versioned full-volume NPZ data with training-only patch sampling."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.data import CacheDataset, DataLoader, list_data_collate
from monai.transforms import (
    Compose, MapTransform, RandFlipd, RandRotate90d,
    RandScaleIntensityd, RandomizableTransform, SpatialPadd,
)

from src.preprocessing.full_volume import CONTRACT_VERSION
from .boundary import boundary_from_mask
from .context import CasePatches, collate_cases
from .metadata import DropTiming

IP_CHANNELS = {
    "IP1": [0], "IP2": [1], "IP3": [0, 1],
    "IP1_post1": [0], "IP2_sub": [1], "IP3_multi": [0, 1],
}


class LoadNPZd(MapTransform):
    def __init__(self, ip_mode, require_mask=True, boundary_radius=None, cache_dtype="float32"):
        super().__init__(["npz_path"])
        if ip_mode not in IP_CHANNELS:
            raise ValueError(f"Unknown ip_mode {ip_mode!r}")
        if cache_dtype not in {"float16", "float32"}:
            raise ValueError("cache_dtype must be float16 or float32")
        self.channels = IP_CHANNELS[ip_mode]
        self.require_mask = require_mask
        self.boundary_radius = boundary_radius
        self.cache_dtype = cache_dtype

    def __call__(self, item):
        result = dict(item)
        path = result.pop("npz_path")
        img_dtype = np.float16 if self.cache_dtype == "float16" else np.float32
        mask_dtype = np.uint8 if self.cache_dtype == "float16" else np.float32
        with np.load(path, allow_pickle=False) as data:
            if "contract_version" not in data or str(data["contract_version"]) != CONTRACT_VERSION:
                raise ValueError(f"{path}: regenerate this case using full-volume preprocessing")
            image = data["image"]
            if image.ndim != 4 or image.shape[0] != 2 or not np.isfinite(image).all():
                raise ValueError(f"{path}: expected a finite image (2,D,H,W)")
            result["image"] = torch.from_numpy(image[self.channels].astype(img_dtype))
            if self.require_mask:
                mask = data["mask"]
                if mask.shape != (1, *image.shape[1:]) or not ((mask == 0) | (mask == 1)).all():
                    raise ValueError(f"{path}: mask must be binary and aligned with the image")
                result["mask"] = torch.from_numpy(mask.astype(mask_dtype))
                if self.boundary_radius is not None:
                    boundary = boundary_from_mask(mask, self.boundary_radius)
                    result["boundary"] = torch.from_numpy(boundary.astype(mask_dtype))
        return result


class PrecomputeFgCoordsd(MapTransform):
    """Cache foreground coordinates once after SpatialPadd to avoid scanning 20M+ background voxels per epoch."""

    def __init__(self, label_key="mask"):
        super().__init__([label_key])
        self.label_key = label_key

    def __call__(self, item):
        result = dict(item)
        fg = torch.nonzero(result[self.label_key][0] > 0, as_tuple=False)
        result[f"{self.label_key}_fg_coords"] = fg.to(torch.int16)
        return result


class FastRandCropByPosNegLabeld(RandomizableTransform, MapTransform):
    """O(1) per-patch positive/negative 3D crop producing contiguous float32 patches."""

    def __init__(self, keys, label_key="mask", spatial_size=(96, 96, 96), pos=0.5, num_samples=1):
        RandomizableTransform.__init__(self, prob=1.0)
        MapTransform.__init__(self, keys)
        self.label_key = label_key
        self.spatial_size = tuple(int(s) for s in spatial_size)
        self.pos_prob = float(pos)
        self.num_samples = int(num_samples)
        self._fg_key = f"{label_key}_fg_coords"

    def __call__(self, item):
        shape = item[self.keys[0]].shape[1:]
        fg_coords = item.get(self._fg_key)
        has_fg = fg_coords is not None and fg_coords.numel() > 0
        patches = []
        for _ in range(self.num_samples):
            if has_fg and self.R.random() < self.pos_prob:
                idx = int(self.R.randint(0, fg_coords.shape[0]))
                center = fg_coords[idx].tolist()
                starts = [
                    int(self.R.randint(max(0, c - p + 1), min(dim - p, c) + 1))
                    for c, dim, p in zip(center, shape, self.spatial_size)
                ]
            else:
                starts = [
                    0 if dim == p else int(self.R.randint(0, dim - p + 1))
                    for dim, p in zip(shape, self.spatial_size)
                ]
            z0, y0, x0 = starts
            z1, y1, x1 = z0 + self.spatial_size[0], y0 + self.spatial_size[1], x0 + self.spatial_size[2]
            patch = {
                k: v for k, v in item.items()
                if k != self._fg_key and k not in self.keys
            }
            for key in self.keys:
                patch[key] = item[key][:, z0:z1, y0:y1, x0:x1].contiguous().to(torch.float32)
            patches.append(patch)
        return patches


class MAMA_MIA_Dataset(CacheDataset):
    """Training draws positive/background patches. Val/test keep the full scan."""

    def __init__(self, metadata_csv, npz_dir, split="train", ip_mode="IP3",
                 patch_size=(96, 96, 96), augment=True, cache_rate=0.0, seed=42,
                 positive_patch_probability=0.5, patches_per_case=2,
                 boundary_aux=False, boundary_radius=1, metadata_vectors=None, metadata_dropout=0.0,
                 spatial_transform_mode="patch_after_crop", context_max_dim=None, cache_dtype="float32", cache_num_workers=None):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val or test")
        if not 0 <= positive_patch_probability <= 1 or patches_per_case < 1:
            raise ValueError("Invalid patch sampling parameters")
        frame = pd.read_csv(metadata_csv)
        if not {"patient_id", "split"}.issubset(frame.columns):
            raise ValueError("Metadata requires patient_id and split")
        if frame.patient_id.isna().any() or frame.patient_id.duplicated().any():
            raise ValueError("patient_id must be present and unique across splits")
        if not frame.split.isin(["train", "val", "test"]).all():
            raise ValueError("Invalid split in metadata")
        frame = frame.loc[frame.split == split].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"No cases for split={split}")
        records = []
        for row in frame.to_dict("records"):
            path = Path(npz_dir) / f"{row['patient_id']}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            # Clinical columns may mix strings and missing values. The baseline
            # collates only identifiers, images and labels.
            records.append({"patient_id": str(row["patient_id"]),
                            "dataset": str(row.get("dataset", "unknown")),
                            "npz_path": str(path)})
            if metadata_vectors is not None:
                records[-1]["metadata"] = torch.tensor(metadata_vectors[str(row["patient_id"])], dtype=torch.float32)
        if spatial_transform_mode not in ("patch_after_crop", "case_before_crop"):
            raise ValueError("Invalid spatial_transform_mode")
        case_first = spatial_transform_mode == "case_before_crop"
        if context_max_dim is not None and not case_first:
            raise ValueError("Global context requires case_before_crop")
        use_boundary = boundary_aux and split == "train"
        transforms = [LoadNPZd(
            ip_mode,
            boundary_radius=boundary_radius if use_boundary else None,
            cache_dtype=cache_dtype,
        )]
        if split == "train":
            if patch_size is None or len(patch_size) != 3 or min(patch_size) < 1:
                raise ValueError("Training patch_size must contain three positive sizes")
            keys = ["image", "mask"]
            if use_boundary:
                keys.append("boundary")
            if metadata_dropout:
                transforms.append(DropTiming(metadata_dropout))
            patch_transforms = [
                SpatialPadd(keys, spatial_size=patch_size),
                PrecomputeFgCoordsd(label_key="mask"),
                FastRandCropByPosNegLabeld(
                    keys, label_key="mask", spatial_size=patch_size,
                    pos=positive_patch_probability, num_samples=patches_per_case,
                ),
            ]
            if not case_first:
                transforms += patch_transforms
            if augment:
                transforms += [RandFlipd(keys, prob=0.5, spatial_axis=axis) for axis in range(3)]
                planes = next(((a, b) for a, b in [(0, 1), (0, 2), (1, 2)]
                               if patch_size[a] == patch_size[b]), None)
                if planes is not None:
                    transforms.append(RandRotate90d(keys, prob=0.3, spatial_axes=planes))
                transforms.append(RandScaleIntensityd(["image"], factors=0.1, prob=0.5))
            if case_first:
                transforms.append(CasePatches(keys, patch_size, positive_patch_probability,
                                              patches_per_case, context_max_dim))
        transform = Compose(transforms)
        transform.set_random_state(seed=seed)
        c_workers = 1 if cache_num_workers is None else max(1, int(cache_num_workers))
        super().__init__(records, transform, cache_rate=cache_rate, num_workers=c_workers,
                         progress=False, copy_cache=False)
        self.metadata = frame


def build_loaders(metadata_csv, npz_dir, ip_mode="IP3", batch_size=2,
                  patch_size=(96, 96, 96), num_workers=0, cache_rate=0.0, seed=42,
                  positive_patch_probability=0.5, patches_per_case=2,
                  boundary_aux=False, boundary_radius=1, metadata_vectors=None, metadata_dropout=0.0,
                 spatial_transform_mode="patch_after_crop", context_max_dim=None, cache_dtype="float32", cache_num_workers=None, val_num_workers=0):
    c_workers = max(1, int(num_workers)) if cache_num_workers is None else max(1, int(cache_num_workers))
    datasets = {
        split: MAMA_MIA_Dataset(
            metadata_csv, npz_dir, split, ip_mode, patch_size=patch_size,
            cache_rate=cache_rate, seed=seed,
            positive_patch_probability=positive_patch_probability,
            patches_per_case=patches_per_case,
            boundary_aux=boundary_aux, boundary_radius=boundary_radius,
            metadata_vectors=metadata_vectors, metadata_dropout=metadata_dropout,
            spatial_transform_mode=spatial_transform_mode, context_max_dim=context_max_dim,
            cache_dtype=cache_dtype, cache_num_workers=c_workers,
        )
        for split in ("train", "val")
    }
    loaders = {}
    for split, dataset in datasets.items():
        split_workers = num_workers if split == "train" else max(0, int(val_num_workers))
        loaders[split] = DataLoader(
            dataset, batch_size=batch_size if split == "train" else 1,
            shuffle=split == "train", num_workers=split_workers,
            pin_memory=torch.cuda.is_available() and split == "train",
            persistent_workers=split_workers > 0,
            collate_fn=collate_cases if split == "train" and spatial_transform_mode == "case_before_crop" else list_data_collate,
            generator=torch.Generator().manual_seed(seed),
        )
    return loaders
