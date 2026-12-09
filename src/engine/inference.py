"""Full-volume sliding-window inference, stitched on CPU to limit GPU memory."""

import torch
from monai.inferers import sliding_window_inference


def predict_logits(model, image, device, roi_size, sw_batch_size=1, overlap=0.5, *,
                   metadata=None, context_input=None, context_geometry=None, stitch_on_device=False):
    if image.ndim != 5 or image.shape[0] != 1:
        raise ValueError("Full-volume inference requires one case (1,C,D,H,W)")
    if not 0 <= overlap < 1 or sw_batch_size < 1:
        raise ValueError("Invalid sliding-window parameters")
    def predictor(patches):
        return model(patches.float())
    positioned = getattr(model, "context", None) is not None
    if positioned:
        from src.datasets.context import resize_global
        if context_input is None:
            context_input, context_geometry = resize_global(image[0], model.context.max_input_dim)
        cache = [model.context.encode(context_input.to(device=device, dtype=torch.float32).unsqueeze(0), context_geometry)]
        pad_before = [max(0, roi-n)//2 for roi, n in zip(roi_size, image.shape[2:])]

        def predictor(patches, coords):
            origins = [[s.start - pad for s, pad in zip(window[-3:], pad_before)] for window in coords]
            matrices = torch.eye(4, device=device).repeat(len(coords), 1, 1)
            matrices[:, :3, 3] = torch.tensor(origins, device=device)
            return model(patches.float(), context_features=cache, patch_geometry=matrices,
                         case_index=torch.zeros(len(coords), dtype=torch.long))
    elif getattr(model, "conditioner", None) is not None:
        if metadata is None or metadata.shape != (1, 2):
            raise ValueError("Timing inference requires one normalized case vector")
        case_metadata = metadata.to(device)
        def predictor(patches):
            return model(patches.float(), metadata=case_metadata.expand(len(patches), -1))
    sw_device = torch.device(device)

    def run(input_tensor, output_device):
        return sliding_window_inference(
            inputs=input_tensor, roi_size=tuple(roi_size), sw_batch_size=sw_batch_size,
            predictor=predictor, with_coord=positioned, overlap=overlap, mode="gaussian",
            sw_device=sw_device, device=output_device,
        )

    if stitch_on_device and sw_device.type == "cuda":
        try:
            return run(image.to(sw_device, dtype=torch.float32, non_blocking=True), sw_device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    return run(image.cpu().float(), torch.device("cpu"))


def write_prediction(array, geometry, path):
    """Export D,H,W arrays with the saved Post1 physical geometry."""
    import SimpleITK as sitk

    volume = sitk.GetImageFromArray(array)
    volume.SetSpacing(tuple(float(v) for v in geometry["spacing"]))
    volume.SetOrigin(tuple(float(v) for v in geometry["origin"]))
    volume.SetDirection(tuple(float(v) for v in geometry["direction"]))
    sitk.WriteImage(volume, str(path))
