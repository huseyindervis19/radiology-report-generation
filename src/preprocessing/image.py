from __future__ import annotations

from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_image_transform(image_size: int = 224, split: str = "train") -> transforms.Compose:
    """Build M2-friendly image preprocessing for IU X-Ray PNG files."""
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}")

    base_transforms = [
        transforms.Resize((image_size, image_size)),
    ]
    if split == "train":
        # MVP: very small geometric augmentation only; paper-level augmentation comes in later RAMT phases.
        base_transforms.append(transforms.RandomRotation(degrees=3))

    base_transforms.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(base_transforms)
