"""Spatial padding/cropping helpers shared by the surrogate and baseline
trainers and by the inference rollouts."""
import torch.nn.functional as F


def pad_to_multiple_center(tensor, multiple=32):
    """Pad the last two dimensions symmetrically to a multiple of ``multiple``.

    Returns the padded tensor and a crop tuple ``(top, left, height, width)``
    that :func:`crop_to_original` uses to recover the original spatial extent.
    The padding is split as evenly as possible, so odd padding puts the extra
    row/column on the bottom/right.
    """
    height, width = tensor.shape[-2:]
    pad_h = (-height) % multiple
    pad_w = (-width) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, (0, 0, height, width)
    top = pad_h // 2
    left = pad_w // 2
    padded = F.pad(tensor, (left, pad_w - left, top, pad_h - top))
    return padded, (top, left, height, width)


def crop_to_original(tensor, crop):
    """Crop the last two dimensions using a ``pad_to_multiple_center`` crop."""
    top, left, height, width = crop
    return tensor[..., top:top + height, left:left + width]


def center_crop(tensor, height, width):
    """Crop a centered ``height x width`` window from the last two dimensions.

    Used when the tensor may already be padded by an unknown amount (for
    example a rollout state handed back to the batch processor).
    """
    top = (tensor.shape[-2] - height) // 2
    left = (tensor.shape[-1] - width) // 2
    return tensor[..., top:top + height, left:left + width]

