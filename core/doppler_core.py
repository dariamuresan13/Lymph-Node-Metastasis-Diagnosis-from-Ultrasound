# core/doppler_core.py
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

__all__ = ["calculate_vascularity", "analyze_vascularity_position", "analyze_doppler_complete","process_doppler_image"]

def calculate_vascularity(mask, red_mask, blue_mask):
    mask_bin = (mask > 0) if mask.max() <= 1 else (mask > 127)
    total = int(mask_bin.sum())
    if total == 0:
        return {"vascularity_ratio": 0.0, "color_value": 0.0, "red_pixels": 0, "blue_pixels": 0, "is_high_vasc": False}

    red_inside  = int(((red_mask > 0) & mask_bin).sum())
    blue_inside = int(((blue_mask > 0) & mask_bin).sum())
    colored = red_inside + blue_inside
    ratio = float(colored / total)

    return {
        "vascularity_ratio": ratio,
        "color_value": ratio * 100.0,
        "red_pixels": red_inside,
        "blue_pixels": blue_inside,
        "is_high_vasc": ratio > 0.15
    }

def analyze_vascularity_position(mask, red_mask, blue_mask):
    mask_bin = (mask > 0) if mask.max() <= 1 else (mask > 127)
    mask_u8 = mask_bin.astype(np.uint8)

    color_mask = ((red_mask > 0) | (blue_mask > 0)) & mask_bin
    total_color = int(color_mask.sum())
    if total_color == 0:
        return {"flow_position": "NO FLOW", "central_ratio": 0.0, "peripheral_ratio": 0.0, "is_peripheral": False}

    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    dist_norm = dist / dist.max() if dist.max() > 0 else dist

    central = dist_norm > 0.4
    peripheral = (dist_norm <= 0.4) & mask_bin

    central_color = int((color_mask & central).sum())
    peripheral_color = int((color_mask & peripheral).sum())

    central_ratio = float(central_color / total_color)
    peripheral_ratio = float(peripheral_color / total_color)

    if central_ratio > 0.6:
        pos = "CENTRAL (Normal)"
    elif peripheral_ratio > 0.7:
        pos = "PERIPHERAL (Suspicious)"
    else:
        pos = "MIXED"

    return {
        "flow_position": pos,
        "central_ratio": central_ratio,
        "peripheral_ratio": peripheral_ratio,
        "is_peripheral": peripheral_ratio > 0.7
    }

def analyze_doppler_complete(data):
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
    results.update(calculate_vascularity(final_mask, data["red_mask"], data["blue_mask"]))
    results.update(analyze_vascularity_position(final_mask, data["red_mask"], data["blue_mask"]))

    signs = []
    if results.get("is_spherical"): signs.append("Spherical shape")
    if results.get("is_variable"): signs.append("Shape variability")
    if not results.get("is_well_defined", True): signs.append("Poorly defined contour")
    if not results.get("hil_present", True): signs.append("HIL absent")
    if results.get("is_high_vasc"): signs.append("High vascularity")
    if results.get("is_peripheral"): signs.append("Peripheral flow")

    results["malignancy_signs"] = signs
    results["num_signs"] = len(signs)
    results["is_suspicious"] = len(signs) >= 2
    return results
def process_doppler_image(img_path, model, device, IMG_SIZE=256, bar_template=None):
    """Procesează imagine Doppler și returnează dict."""
    from pathlib import Path
    import torch
    
    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    
    # Resize
    h, w = img_gray.shape[:2]
    scale = IMG_SIZE / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    img_gray_resized = cv2.resize(img_gray, (new_w, new_h))
    img_padded = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    y_off, x_off = (IMG_SIZE - new_h) // 2, (IMG_SIZE - new_w) // 2
    img_padded[y_off:y_off+new_h, x_off:x_off+new_w] = img_gray_resized
    
    img_rgb_resized = cv2.resize(img_rgb, (new_w, new_h))
    img_rgb_padded = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    img_rgb_padded[y_off:y_off+new_h, x_off:x_off+new_w] = img_rgb_resized
    
    # U-Net prediction
    img_tensor = torch.from_numpy(img_padded).unsqueeze(0).unsqueeze(0).float().to(device)
    with torch.no_grad():
        mask_pred = model(img_tensor).squeeze().cpu().numpy()
    
    final_mask = (mask_pred > 0.5).astype(np.uint8)
    final_mask = keep_best_component(final_mask, prefer_center=True)
    
    # Viewport mask
    H, W = IMG_SIZE, IMG_SIZE
    viewport_mask = np.zeros((H, W), dtype=np.uint8)
    viewport_mask[int(H*0.08):int(H*0.90), int(W*0.05):int(W*0.95)] = 1
    
    # Detect colors
    hsv = cv2.cvtColor(img_rgb_padded, cv2.COLOR_RGB2HSV)
    h_ch, s, v = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    colored = (s > 55) & (v > 45)
    
    red_mask = (colored & ((h_ch <= 20) | (h_ch >= 150))).astype(np.uint8)
    blue_mask = (colored & (h_ch >= 85) & (h_ch <= 135)).astype(np.uint8)
    
    # Apply inside final_mask only
    red_mask = red_mask & final_mask
    blue_mask = blue_mask & final_mask
    
    return {
        'filename': Path(img_path).name,
        'img_color': img_rgb_padded,
        'img_gray': img_padded,
        'final_mask': final_mask,
        'viewport_mask': viewport_mask,
        'red_mask': red_mask,
        'blue_mask': blue_mask
    }