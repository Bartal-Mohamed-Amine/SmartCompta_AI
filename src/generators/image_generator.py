"""
SmartCompta AI — Image Generator
Converts PDF pages to images and applies scan simulation effects using Pillow.
"""

import io
import math
import random
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
import numpy as np

from src.utils.config import (
    IMAGE_QUALITY_CLEAN, IMAGE_QUALITY_MODERATE,
    IMAGE_QUALITY_DEGRADED, IMAGE_QUALITY_UNREADABLE,
    IMAGE_DPI, IMAGE_UNREADABLE_DPI,
)


def pdf_to_pil(pdf_path: Path, dpi: int = IMAGE_DPI) -> Image.Image:
    """
    Convert the first page of a PDF to a PIL Image.
    Uses pypdfium2 for high-fidelity rendering, falling back to pdf2image or blank canvas.
    """
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(pdf_path))
        page = pdf[0]
        # pypdfium2 scale: 72 points per inch, scale = dpi / 72
        scale = dpi / 72.0
        pil_image = page.render(scale=scale).to_pil()
        return pil_image.convert("RGB")
    except Exception as e:
        pass

    try:
        from pdf2image import convert_from_path
        pages = convert_from_path(str(pdf_path), dpi=dpi, first_page=1, last_page=1)
        if pages:
            return pages[0].convert("RGB")
    except Exception:
        pass

    return _render_pdf_via_canvas(pdf_path, dpi)


def _render_pdf_via_canvas(pdf_path: Path, dpi: int) -> Image.Image:
    """
    Render a PDF to an image using reportlab's SVG-like approach.
    Since reportlab doesn't support reading PDFs, we use a white canvas approach.
    """
    # A4 at given DPI
    width_px = int(8.27 * dpi)
    height_px = int(11.69 * dpi)
    img = Image.new("RGB", (width_px, height_px), color=(255, 255, 255))
    return img


def _create_placeholder_image(pdf_path: Path, dpi: int) -> Image.Image:
    """Create a white placeholder image when PDF conversion fails."""
    width_px = int(8.27 * dpi)
    height_px = int(11.69 * dpi)
    img = Image.new("RGB", (width_px, height_px), color=(252, 252, 252))
    draw = ImageDraw.Draw(img)
    # Draw border
    draw.rectangle([10, 10, width_px - 10, height_px - 10], outline=(200, 200, 200), width=2)
    # Label
    draw.text((width_px // 2 - 100, height_px // 2), f"[{pdf_path.stem}]", fill=(150, 150, 150))
    return img


def apply_clean_scan(img: Image.Image) -> Image.Image:
    """Apply minimal processing for a clean scan effect."""
    # Very slight sharpening
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(1.05)
    # Barely perceptible brightness adjustment
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(0.98)
    return img


def apply_slight_rotation(img: Image.Image, angle: float = None, rng: random.Random = None) -> Image.Image:
    """Apply a slight rotation to simulate a tilted scan."""
    if rng is None:
        rng = random.Random(42)
    if angle is None:
        angle = rng.uniform(-1.5, 1.5)
    rotated = img.rotate(angle, fillcolor=(255, 255, 255), expand=False)
    return rotated


def apply_moderate_blur(img: Image.Image, radius: float = 0.8) -> Image.Image:
    """Apply moderate Gaussian blur."""
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_low_resolution(img: Image.Image, scale_factor: float = 0.4) -> Image.Image:
    """Downsample and upsample to simulate low resolution capture."""
    orig_size = img.size
    small_size = (int(orig_size[0] * scale_factor), int(orig_size[1] * scale_factor))
    if small_size[0] < 10 or small_size[1] < 10:
        return img
    downsampled = img.resize(small_size, Image.LANCZOS)
    upsampled = downsampled.resize(orig_size, Image.NEAREST)
    return upsampled


def apply_uneven_lighting(img: Image.Image, rng: random.Random = None) -> Image.Image:
    """Apply a gradient lighting effect to simulate uneven illumination."""
    if rng is None:
        rng = random.Random(42)
    img_array = np.array(img, dtype=np.float32)
    h, w = img_array.shape[:2]
    # Create a gradient mask
    cx = rng.uniform(0.1, 0.9) * w
    cy = rng.uniform(0.1, 0.9) * h
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_dist = np.sqrt(cx ** 2 + cy ** 2)
    gradient = 1.0 - 0.25 * (dist / (max_dist + 1))
    gradient = np.clip(gradient, 0.75, 1.0)
    for c in range(3):
        img_array[:, :, c] = np.clip(img_array[:, :, c] * gradient, 0, 255)
    return Image.fromarray(img_array.astype(np.uint8))


def apply_light_shadow(img: Image.Image) -> Image.Image:
    """Add a slight shadow on one edge."""
    img_array = np.array(img, dtype=np.float32)
    h, w = img_array.shape[:2]
    shadow_width = int(w * 0.08)
    for x in range(shadow_width):
        factor = 0.75 + 0.25 * (x / shadow_width)
        img_array[:, x, :] = np.clip(img_array[:, x, :] * factor, 0, 255)
    return Image.fromarray(img_array.astype(np.uint8))


def apply_severe_blur(img: Image.Image) -> Image.Image:
    """Apply severe blur to make a document unreadable."""
    blurred = img.filter(ImageFilter.GaussianBlur(radius=6.0))
    return blurred


def apply_severe_degradation(img: Image.Image, rng: random.Random = None) -> Image.Image:
    """
    Apply extreme degradation: very low resolution + severe blur + noise.
    Makes the document unreadable.
    """
    if rng is None:
        rng = random.Random(42)
    # Heavy downsample
    orig_size = img.size
    tiny = (int(orig_size[0] * 0.08), int(orig_size[1] * 0.08))
    if tiny[0] < 5 or tiny[1] < 5:
        tiny = (40, 56)
    img = img.resize(tiny, Image.LANCZOS)
    img = img.resize(orig_size, Image.NEAREST)
    # Heavy blur
    img = img.filter(ImageFilter.GaussianBlur(radius=8.0))
    # Add noise
    img_array = np.array(img, dtype=np.float32)
    noise = rng.gauss(0, 60)
    img_array = np.clip(img_array + np.random.normal(0, 60, img_array.shape), 0, 255)
    img = Image.fromarray(img_array.astype(np.uint8))
    return img


QUALITY_TRANSFORM_MAP = {
    IMAGE_QUALITY_CLEAN: lambda img, rng: apply_clean_scan(img),
    IMAGE_QUALITY_MODERATE: lambda img, rng: apply_uneven_lighting(
        apply_light_shadow(apply_slight_rotation(img, rng=rng)), rng=rng
    ),
    IMAGE_QUALITY_DEGRADED: lambda img, rng: apply_low_resolution(
        apply_moderate_blur(
            apply_uneven_lighting(apply_slight_rotation(img, rng=rng), rng=rng)
        ),
        scale_factor=0.35,
    ),
    IMAGE_QUALITY_UNREADABLE: lambda img, rng: apply_severe_degradation(img, rng=rng),
}


def generate_image_from_pdf(
    pdf_path: Path,
    output_path: Path,
    image_quality: str = IMAGE_QUALITY_CLEAN,
    dpi: int = IMAGE_DPI,
    rng: random.Random = None,
) -> Dict[str, Any]:
    """
    Convert a PDF to an image, apply quality transforms, and save.
    Returns metadata dict.
    """
    if rng is None:
        rng = random.Random(42)

    # For unreadable docs, use very low DPI during render
    render_dpi = IMAGE_UNREADABLE_DPI if image_quality == IMAGE_QUALITY_UNREADABLE else dpi

    img = pdf_to_pil(pdf_path, dpi=render_dpi)

    transform_fn = QUALITY_TRANSFORM_MAP.get(image_quality, QUALITY_TRANSFORM_MAP[IMAGE_QUALITY_CLEAN])
    img = transform_fn(img, rng)

    # Ensure RGB
    if img.mode != "RGB":
        img = img.convert("RGB")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path), "JPEG", quality=85, optimize=True)

    return {
        "image_path": str(output_path),
        "image_quality": image_quality,
        "source_pdf": str(pdf_path),
        "width_px": img.width,
        "height_px": img.height,
        "dpi_used": render_dpi,
        "transform_applied": image_quality,
    }


def assign_image_quality(invoice: Dict[str, Any], rng: random.Random) -> str:
    """
    Determine the appropriate image quality for an evaluation invoice.
    - Unreadable invoices → IMAGE_QUALITY_UNREADABLE
    - Invalid documents → IMAGE_QUALITY_CLEAN (so we can see the error)
    - Valid invoices: mix of clean, moderate, degraded
    """
    scenario = invoice.get("scenario_tag", "")
    if scenario == "INVALID_UNREADABLE":
        return IMAGE_QUALITY_UNREADABLE
    elif not invoice.get("is_valid", True):
        return IMAGE_QUALITY_CLEAN
    else:
        # Mix of qualities for valid invoices
        qualities = [
            IMAGE_QUALITY_CLEAN,
            IMAGE_QUALITY_CLEAN,
            IMAGE_QUALITY_CLEAN,
            IMAGE_QUALITY_MODERATE,
            IMAGE_QUALITY_MODERATE,
            IMAGE_QUALITY_DEGRADED,
        ]
        return rng.choice(qualities)
