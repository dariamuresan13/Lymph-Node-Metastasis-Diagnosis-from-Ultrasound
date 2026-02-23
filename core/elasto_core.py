# core/elasto_core.py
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

__all__ = ["detect_elasto_colors", "calculate_tissue_rigidity", "analyze_elastography_complete","process_elastography_image"]

def detect_elasto_colors(img_rgb):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[...,0], hsv[...,1], hsv[...,2]
    sat_thr, val_thr = 50, 50
    colored = (s > sat_thr) & (v > val_thr)

    blue   = colored & (h >= 85)  & (h <= 135)
    green  = colored & (h >= 35)  & (h <  85)
    yellow = colored & (h >= 20)  & (h <  35)
    red    = colored & ((h <= 20) | (h >= 160))

    blue_m   = blue.astype(np.uint8)
    red_m    = red.astype(np.uint8)
    green_m  = green.astype(np.uint8)
    yellow_m = yellow.astype(np.uint8)
    all_m    = (blue | red | green | yellow).astype(np.uint8)
    return blue_m, red_m, green_m, yellow_m, all_m

def calculate_tissue_rigidity(final_mask, blue_mask, red_mask, green_mask, yellow_mask=None):
    mask_bin = (final_mask > 0) if final_mask.max() <= 1 else (final_mask > 127)
    total = int(mask_bin.sum())
    if total == 0:
        return {
            "total_pixels": 0,
            "blue_pixels": 0, "red_pixels": 0, "green_pixels": 0, "yellow_pixels": 0,
            "blue_ratio": 0.0, "red_ratio": 0.0, "green_ratio": 0.0, "yellow_ratio": 0.0,
            "rigidity_status": "NO DATA",
            "is_malignant": False
        }

    blue_in  = int(((blue_mask  > 0) & mask_bin).sum())
    red_in   = int(((red_mask   > 0) & mask_bin).sum())
    green_in = int(((green_mask > 0) & mask_bin).sum())
    yellow_in = int(((yellow_mask > 0) & mask_bin).sum()) if yellow_mask is not None else 0

    blue_r  = blue_in  / total
    red_r   = red_in   / total
    green_r = green_in / total
    yellow_r = yellow_in / total

    if blue_r > 0.45:
        status = "HIGH RIGIDITY (>45% BLUE - Malignant)"
        is_mal = True
    elif blue_r > 0.30:
        status = "MODERATE RIGIDITY (30-45% BLUE)"
        is_mal = False
    else:
        status = "LOW RIGIDITY (<30% BLUE - Benign)"
        is_mal = False

    return {
        "total_pixels": total,
        "blue_pixels": blue_in, "red_pixels": red_in, "green_pixels": green_in, "yellow_pixels": yellow_in,
        "blue_ratio": float(blue_r), "red_ratio": float(red_r), "green_ratio": float(green_r), "yellow_ratio": float(yellow_r),
        "rigidity_status": status,
        "is_malignant": bool(is_mal)
    }

def analyze_elastography_complete(data):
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
    results.update(analyze_contour_sharpness(data["right_gray"], contour, final_mask, viewport_mask=viewport_mask))
    results.update(detect_hil(data["right_gray"], final_mask, contour, viewport_mask=viewport_mask))

    results.update(calculate_tissue_rigidity(
        final_mask,
        data["blue_mask"], data["red_mask"], data["green_mask"],
        data.get("yellow_mask", None)
    ))

    signs = []
    if results.get("is_spherical"): signs.append("Spherical shape")
    if results.get("is_variable"): signs.append("Shape variability")
    if not results.get("is_well_defined", True): signs.append("Poorly defined contour")
    if not results.get("hil_present", True): signs.append("HIL absent")
    if results.get("is_malignant"): signs.append("High rigidity (>45% blue)")

    results["malignancy_signs"] = signs
    results["num_signs"] = len(signs)
    results["is_suspicious"] = len(signs) >= 2
    return results

def process_elastography_image(img_path, model, device, IMG_SIZE=256):
    """Procesează imagine Elastografie și returnează dict."""
    from pathlib import Path
    import torch
    
    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # Split in 2
    h, w = img_bgr.shape[:2]
    mid = w // 2
    left_rgb = img_rgb[:, :mid]   
    right_bgr = img_bgr[:, mid:]   
    
    right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    
    # Resize right half for model
    rh, rw = right_gray.shape[:2]
    scale = IMG_SIZE / max(rh, rw)
    new_h, new_w = int(rh * scale), int(rw * scale)
    
    right_resized = cv2.resize(right_gray, (new_w, new_h))
    right_padded = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    y_off, x_off = (IMG_SIZE - new_h) // 2, (IMG_SIZE - new_w) // 2
    right_padded[y_off:y_off+new_h, x_off:x_off+new_w] = right_resized
    
    left_resized = cv2.resize(left_rgb, (new_w, new_h))
    left_padded = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    left_padded[y_off:y_off+new_h, x_off:x_off+new_w] = left_resized
    
    # U-Net prediction on RIGHT (grayscale)
    img_tensor = torch.from_numpy(right_padded).unsqueeze(0).unsqueeze(0).float().to(device)
    with torch.no_grad():
        mask_pred = model(img_tensor).squeeze().cpu().numpy()
    
    final_mask = (mask_pred > 0.5).astype(np.uint8)
    final_mask = keep_best_component(final_mask, prefer_center=True)
    
    # Viewport mask
    H, W = IMG_SIZE, IMG_SIZE
    viewport_mask = np.zeros((H, W), dtype=np.uint8)
    viewport_mask[int(H*0.12):int(H*0.88), int(W*0.02):int(W*0.85)] = 1
    
    # Detect colors on LEFT
    blue_m, red_m, green_m, yellow_m, _ = detect_elasto_colors(left_padded)
    
    # Apply inside final_mask only
    blue_m = blue_m & final_mask
    red_m = red_m & final_mask
    green_m = green_m & final_mask
    yellow_m = yellow_m & final_mask
    
    return {
        'filename': Path(img_path).name,
        'left_rgb': left_padded,
        'right_gray': right_padded,
        'final_mask': final_mask,
        'viewport_mask': viewport_mask,
        'blue_mask': blue_m,
        'red_mask': red_m,
        'green_mask': green_m,
        'yellow_mask': yellow_m
    }