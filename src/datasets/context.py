"""Case-first augmentation and crop geometry in augmented scan voxel coordinates."""

import torch
from torch.nn import functional as F
from monai.data import MetaTensor, list_data_collate
from monai.transforms import RandomizableTransform


def resize_global(image, max_input_dim):
    full = tuple(image.shape[-3:])
    scale = min(1.0, max_input_dim / max(full))
    low = tuple(max(1, round(n * scale)) for n in full)
    image = torch.as_tensor(image)
    if isinstance(image, MetaTensor):
        image = image.as_tensor()
    small = F.interpolate(image.float().unsqueeze(0), size=low, mode="trilinear", align_corners=False)[0]
    return small, {"full_shape": full, "low_shape": low,
                   "pad_high": tuple(max(0, 4 - n) for n in low), "feature_stride": 4}


class CasePatches(RandomizableTransform):
    """The scan and mask have already received the same full-case transforms."""

    def __init__(self, keys, patch_size, probability, samples, max_input_dim):
        super().__init__(prob=1.0)
        self.keys = list(keys)
        self.patch_size = tuple(int(s) for s in patch_size)
        self.pos_prob = float(probability)
        self.num_samples = int(samples)
        self.max_input_dim = max_input_dim

    def __call__(self, item):
        tensors = {
            key: (item[key].as_tensor() if isinstance(item[key], MetaTensor) else torch.as_tensor(item[key]))
            for key in self.keys
        }
        orig_shape = tensors["image"].shape[1:]
        pad_before = [max(0, p - d) // 2 for d, p in zip(orig_shape, self.patch_size)]
        pad_after = [max(0, p - d) - b for d, p, b in zip(orig_shape, self.patch_size, pad_before)]
        pad_tuple = (pad_before[2], pad_after[2], pad_before[1], pad_after[1], pad_before[0], pad_after[0])
        if any(pad_tuple):
            padded = {k: F.pad(v, pad_tuple) for k, v in tensors.items()}
        else:
            padded = tensors
        padded_shape = padded["image"].shape[1:]
        fg_coords = torch.nonzero(padded["mask"][0] > 0, as_tuple=False)
        has_fg = fg_coords.numel() > 0
        patches = []
        base_meta = {key: value for key, value in item.items() if key not in self.keys}
        for _ in range(self.num_samples):
            if has_fg and self.R.random() < self.pos_prob:
                idx = int(self.R.randint(0, fg_coords.shape[0]))
                center = fg_coords[idx].tolist()
                starts = [
                    int(self.R.randint(max(0, c - p + 1), min(dim - p, c) + 1))
                    for c, dim, p in zip(center, padded_shape, self.patch_size)
                ]
            else:
                starts = [
                    0 if dim == p else int(self.R.randint(0, dim - p + 1))
                    for dim, p in zip(padded_shape, self.patch_size)
                ]
            z0, y0, x0 = starts
            z1, y1, x1 = z0 + self.patch_size[0], y0 + self.patch_size[1], x0 + self.patch_size[2]
            patch = dict(base_meta)
            for key in self.keys:
                patch[key] = padded[key][:, z0:z1, y0:y1, x0:x1].contiguous().to(torch.float32)
            affine = torch.eye(4, dtype=torch.float32)
            affine[:3, 3] = torch.tensor(
                [z0 - pad_before[0], y0 - pad_before[1], x0 - pad_before[2]],
                dtype=torch.float32,
            )
            patch["patch_to_full"] = affine
            patch["patch_start_zyx"] = affine[:3, 3].long()
            patches.append(patch)
        result = {"patches": patches}
        if self.max_input_dim is not None:
            result["global_image"], result["geometry"] = resize_global(tensors["image"], self.max_input_dim)
        return result


def collate_cases(cases):
    patches = [patch for case in cases for patch in case["patches"]]
    batch = list_data_collate(patches)
    batch["case_index"] = torch.tensor([i for i, case in enumerate(cases) for _ in case["patches"]])
    if "global_image" in cases[0]:
        batch["global_images"] = [case["global_image"] for case in cases]
        batch["global_geometry"] = [case["geometry"] for case in cases]
    return batch
