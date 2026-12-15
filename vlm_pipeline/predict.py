"""
Inference script for generating radiology reports from incoming Chest X-Ray images.
"""

import sys
import argparse
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from vlm_pipeline.report_generator import RadiologyReportGenerator, get_default_device


def generate_radiology_report(
    image_input,
    model_path: str = str(BASE_DIR / "checkpoints" / "best_model"),
    fallback_model: str = "Salesforce/blip-image-captioning-base",
    prompt: str = "chest x-ray report findings and impression:",
    max_length: int = 150,
    min_length: int = 20,
    num_beams: int = 3,
) -> str:
    """
    Given an image path or PIL Image object, loads model and generates report.
    """
    device = get_default_device()

    checkpoint_dir = Path(model_path)
    if checkpoint_dir.exists() and (checkpoint_dir / "config.json").exists():
        load_target = str(checkpoint_dir)
        print(f"[*] Using fine-tuned checkpoint from '{load_target}'")
    else:
        load_target = fallback_model
        print(f"[*] Fine-tuned checkpoint not found at '{model_path}'. Using base pre-trained model '{load_target}'")

    model = RadiologyReportGenerator(model_name_or_path=load_target, device=device)

    if isinstance(image_input, (str, Path)):
        image = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")
    else:
        raise ValueError(f"Unsupported image type: {type(image_input)}")

    report = model.generate_report(
        image=image,
        prompt=prompt,
        max_length=max_length,
        min_length=min_length,
        num_beams=num_beams
    )
    return report


def main():
    parser = argparse.ArgumentParser(description="Generate Radiology Report for Chest X-Ray")
    parser.add_argument("--image", type=str, required=True, help="Path to input chest x-ray image (PNG/JPG)")
    parser.add_argument("--model_path", type=str, default=str(BASE_DIR / "checkpoints" / "best_model"))
    parser.add_argument("--prompt", type=str, default="chest x-ray report:")
    parser.add_argument("--max_length", type=int, default=150)
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"[!] Error: Image not found at '{image_path}'")
        sys.exit(1)

    print("=" * 60)
    print("AI RADIOLOGY REPORT GENERATOR")
    print(f"Image: {image_path.name}")
    print("=" * 60)

    report = generate_radiology_report(
        image_input=image_path,
        model_path=args.model_path,
        prompt=args.prompt,
        max_length=args.max_length
    )

    print("\n[GENERATED REPORT]:")
    print("-" * 60)
    print(report)
    print("-" * 60)


if __name__ == "__main__":
    main()
