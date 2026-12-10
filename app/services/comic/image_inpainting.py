"""Background Reconstruction / Inpainting (OpenCV Telea/NS if installed, else SciPy harmonic fill)."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage


def _has_cv2() -> bool:
    try:
        import cv2  # noqa: F401
        return True
    except Exception:
        return False


def inpaint_masked_region(
    page_rgb: np.ndarray,
    mask_patch: np.ndarray,
    meta: dict[str, Any],
    method: str = "auto",
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Reconstruct background pixels inside `mask_patch` of `page_rgb` without erasing outside artwork.
    Returns (updated_patch_rgb_or_inplace, info).
    """
    if not meta.get("safe_to_replace", True) or not bool(mask_patch.any()):
        return page_rgb, {"inpaint_applied": False, "method": "preserved_artwork"}

    x0, y0, x1, y1 = meta["px_box"]
    patch = page_rgb[y0:y1, x0:x1].copy()
    ph, pw = patch.shape[:2]

    # Clean speech-bubble interior fast path: use detected bubble fill color cleanly
    if meta.get("is_bubble_interior"):
        if meta.get("fill_rgb"):
            fill_rgb = np.array(meta["fill_rgb"], dtype=np.uint8)
        else:
            unmasked = patch[~mask_patch]
            if unmasked.size >= 12:
                fill_rgb = np.median(unmasked.reshape(-1, 3), axis=0).astype(np.uint8)
            else:
                val = 255 if meta.get("median_bg", 255.0) > 128 else 24
                fill_rgb = np.array([val, val, val], dtype=np.uint8)
        patch[mask_patch] = fill_rgb
        page_rgb[y0:y1, x0:x1] = patch
        return page_rgb, {
            "inpaint_applied": True,
            "method": "bubble_fill",
            "fill_rgb": [int(v) for v in fill_rgb],
        }

    # Complex / artistic background reconstruction: prefer OpenCV Telea if installed, else SciPy EDT+diffusion
    use_cv2 = (method in {"auto", "opencv"}) and _has_cv2()
    if use_cv2:
        import cv2

        cv_mask = (mask_patch.astype(np.uint8)) * 255
        repaired = cv2.inpaint(patch, cv_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        page_rgb[y0:y1, x0:x1] = repaired
        return page_rgb, {"inpaint_applied": True, "method": "opencv_telea"}

    # SciPy nearest-boundary seed + iterative masked Gaussian harmonic smoothing (zero external C deps)
    valid = ~mask_patch
    if not bool(valid.any()):
        return page_rgb, {"inpaint_applied": False, "method": "no_boundary"}

    _, nearest_idx = ndimage.distance_transform_edt(mask_patch, return_indices=True)
    repaired_f = patch[nearest_idx[0], nearest_idx[1]].astype(np.float32)
    repaired_f[valid] = patch[valid].astype(np.float32)

    # Smooth inside mask over 4 diffusion iterations keeping boundary pixels locked
    for _ in range(4):
        blurred = ndimage.gaussian_filter(repaired_f, sigma=(1.6, 1.6, 0.0))
        repaired_f[mask_patch] = blurred[mask_patch]

    repaired_u8 = np.clip(repaired_f, 0, 255).astype(np.uint8)
    page_rgb[y0:y1, x0:x1] = repaired_u8
    return page_rgb, {"inpaint_applied": True, "method": "scipy_harmonic"}
