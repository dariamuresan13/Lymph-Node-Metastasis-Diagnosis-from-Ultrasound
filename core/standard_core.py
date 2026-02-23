# core/standard_core.py
import numpy as np
import cv2
from pathlib import Path
import torch

from common_core import (
    extract_contour_from_mask, get_contour_pixel_list,
    calculate_shape_parameters, analyze_shape,
    analyze_shape_variability, analyze_contour_sharpness, detect_hil,
    keep_best_component
)

__all__ = ["analyze_standard_complete","process_standard_image"]

def analyze_standard_complete(data):
    """
    data: dict cu cel puțin:
      - filename
      - img_gray (grayscale)
      - final_mask (segmentare)
      - viewport_mask (opțional)
    """
    results = {"filename": data["filename"]}
    final_mask = data["final_mask"]
    contour = extract_contour_from_mask(final_mask)
    if contour is None:
        results["error"] = "No contour found"
        return results

    viewport_mask = data.get("viewport_mask", None)
    results["contour_pixels"] = get_contour_pixel_list(contour)
    results["contour"] = contour

    sp = calculate_shape_parameters(contour)
    if sp:
        results.update(sp)
        stype, sratio, is_sph = analyze_shape(sp["short_axis_pixels"], sp["long_axis_pixels"])
        results.update({"shape_type": stype, "shape_ratio": sratio, "is_spherical": is_sph})

    results.update(analyze_shape_variability(contour, final_mask))
    results.update(analyze_contour_sharpness(data["img_gray"], contour, final_mask, viewport_mask=viewport_mask))
    results.update(detect_hil(data["img_gray"], final_mask, contour, viewport_mask=viewport_mask))

    signs = []
    if results.get("is_spherical"): signs.append("Spherical shape")
    if results.get("is_variable"): signs.append("Shape variability")
    if not results.get("is_well_defined", True): signs.append("Poorly defined contour")
    if not results.get("hil_present", True): signs.append("HIL absent")

    results["malignancy_signs"] = signs
    results["num_signs"] = len(signs)
    results["is_suspicious"] = len(signs) >= 2
    return results


def process_standard_image(img_path, model, device, IMG_SIZE=256):
    """Procesează imagine standard și returnează dict."""
    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    
    # Resize for model
    h, w = img_gray.shape[:2]
    scale = IMG_SIZE / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    img_resized = cv2.resize(img_gray, (new_w, new_h))
    img_padded = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    y_off, x_off = (IMG_SIZE - new_h) // 2, (IMG_SIZE - new_w) // 2
    img_padded[y_off:y_off+new_h, x_off:x_off+new_w] = img_resized
    
    # U-Net prediction
    import torch
    img_tensor = torch.from_numpy(img_padded).unsqueeze(0).unsqueeze(0).float().to(device)
    with torch.no_grad():
        mask_pred = model(img_tensor).squeeze().cpu().numpy()
    
    final_mask = (mask_pred > 0.5).astype(np.uint8)
    final_mask = keep_best_component(final_mask, prefer_center=True)
    
    # Viewport mask
    H, W = IMG_SIZE, IMG_SIZE
    viewport_mask = np.zeros((H, W), dtype=np.uint8)
    viewport_mask[int(H*0.08):int(H*0.92), int(W*0.05):int(W*0.95)] = 1
    
    return {
        'filename': Path(img_path).name,
        'img_gray': img_padded,
        'final_mask': final_mask,
        'viewport_mask': viewport_mask
    }