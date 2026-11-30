"""Case-first augmentation and crop geometry in augmented scan voxel coordinates."""

import torch
from torch.nn import functional as F
from monai.data import MetaTensor, list_data_collate
from monai.transforms import RandCropByPosNegLabeld, RandomizableTransform, SpatialPadd


def resize_global(image, max_input_dim):
    full = tuple(image.shape[-3:])
    scale = min(1.0, max_input_dim / max(full))
    low = tuple(max(1, round(n * scale)) for n in full)
    image = torch.as_tensor(image)
    if isinstance(image, MetaTensor):
        image = image.as_tensor()
    small = F.interpolate(image.unsqueeze(0), size=low, mode="trilinear", align_corners=False)[0]
    return small, {"full_shape": full, "low_shape": low,
                   "pad_high": tuple(max(0, 4 - n) for n in low), "feature_stride": 4}


class CasePatches(RandomizableTransform):
    """The scan and mask have already received the same full-case transforms."""

    def __init__(self, keys, patch_size, probability, samples, max_input_dim):
        super().__init__()
        self.keys = keys
        self.max_input_dim = max_input_dim
        self.pad = SpatialPadd(keys, spatial_size=patch_size)
        self.crop = RandCropByPosNegLabeld(keys, "mask", spatial_size=patch_size,
                                           pos=probability, neg=1-probability, num_samples=samples)

    def set_random_state(self, seed=None, state=None):
        super().set_random_state(seed, state)
        self.crop.set_random_state(seed, state)
        return self

    def __call__(self, item):
        # A new identity affine defines augmented full-space; MONAI composes
        # symmetric pad and crop translations into each returned patch affine.
        arrays = {}
        for key in self.keys:
            tensor = item[key]
            arrays[key] = MetaTensor(tensor.as_tensor() if isinstance(tensor, MetaTensor) else tensor,
                                     affine=torch.eye(4, dtype=torch.float64))
        patches = self.crop(self.pad(arrays))
        for patch in patches:
            affine = patch["image"].affine.float().clone()
            patch["patch_to_full"] = affine
            patch["patch_start_zyx"] = affine[:3, 3].long()
            for key in self.keys:
                patch[key] = patch[key].as_tensor().contiguous()
            patch.update({key: value for key, value in item.items() if key not in self.keys})
        result = {"patches": patches}
        if self.max_input_dim is not None:
            result["global_image"], result["geometry"] = resize_global(item["image"], self.max_input_dim)
        return result


def collate_cases(cases):
    patches = [patch for case in cases for patch in case["patches"]]
    batch = list_data_collate(patches)
    batch["case_index"] = torch.tensor([i for i, case in enumerate(cases) for _ in case["patches"]])
    if "global_image" in cases[0]:
        batch["global_images"] = [case["global_image"] for case in cases]
        batch["global_geometry"] = [case["geometry"] for case in cases]
    return batch
