# core/common_core.py
import numpy as np
import cv2
from scipy import ndimage

__all__ = [
    "extract_contour_from_mask",
    "get_contour_pixel_list",
    "calculate_shape_parameters",
    "analyze_shape",
    "analyze_shape_variability",
    "analyze_contour_sharpness",
    "detect_hil",
    "keep_best_component",
]

def extract_contour_from_mask(mask):
    mask_uint8 = (mask * 255).astype(np.uint8) if mask.max() <= 1 else mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)

def get_contour_pixel_list(contour):
    if contour is None:
        return []
    return [(int(p[0][0]), int(p[0][1])) for p in contour]

def calculate_shape_parameters(contour):
    if contour is None or cv2.contourArea(contour) < 10:
        return None
    results = {"area_pixels": float(cv2.contourArea(contour))}

    if len(contour) >= 5:
        ellipse = cv2.fitEllipse(contour)
        _, axes, _ = ellipse
        short_axis = float(min(axes))
        long_axis  = float(max(axes))
        results.update({
            "short_axis_pixels": short_axis,
            "long_axis_pixels": long_axis,
            "thickness": short_axis,
            "ellipse": ellipse
        })
    else:
        x, y, w, h = cv2.boundingRect(contour)
        short_axis = float(min(w, h))
        long_axis  = float(max(w, h))
        results.update({
            "short_axis_pixels": short_axis,
            "long_axis_pixels": long_axis,
            "thickness": short_axis,
            "ellipse": None
        })
    return results

def analyze_shape(short_axis, long_axis):
    if long_axis == 0:
        return "UNKNOWN", 0.0, False
    ratio = float(short_axis / long_axis)
    return ("SPHERICAL", ratio, True) if ratio > 0.6 else ("ELLIPTICAL", ratio, False)

def analyze_shape_variability(contour, mask):
    if contour is None or len(contour) < 5:
        return {"variability": 1.0, "ellipse_iou": 0.0, "is_variable": False}

    ellipse = cv2.fitEllipse(contour)
    ellipse_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.ellipse(ellipse_mask, ellipse, 1, -1)

    mask_bin = (mask > 0.5).astype(np.uint8) if mask.max() <= 1 else (mask > 127).astype(np.uint8)
    inter = np.logical_and(mask_bin, ellipse_mask).sum()
    uni   = np.logical_or(mask_bin, ellipse_mask).sum()
    iou = float(inter / uni) if uni > 0 else 0.0

    variability = 1.0 + (1.0 - iou)
    return {"variability": float(variability), "ellipse_iou": float(iou), "is_variable": (1.0 - iou) > 0.15}

def analyze_contour_sharpness(image_gray, contour, mask, viewport_mask=None):
    if contour is None:
        return {"contour_definition": 0.0, "avg_gradient": 0.0, "is_well_defined": False}

    img = image_gray
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = img.astype(np.float32)
    if img.max() > 1:
        img /= 255.0

    mask_uint8 = (mask * 255).astype(np.uint8) if mask.max() <= 1 else mask.astype(np.uint8)

    kernel = np.ones((5, 5), np.uint8)
    dil = cv2.dilate(mask_uint8, kernel, iterations=2)
    ero = cv2.erode(mask_uint8, kernel, iterations=2)
    boundary = (dil - ero) > 0

    if viewport_mask is not None:
        boundary = boundary & (viewport_mask > 0)

    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.sqrt(gx**2 + gy**2)

    avg_grad = float(grad[boundary].mean()) if boundary.sum() > 0 else 0.0
    g_ref = float(np.percentile(grad[viewport_mask > 0], 95)) if viewport_mask is not None else float(np.percentile(grad, 95))
    g_ref = max(g_ref, 1e-6)

    contour_def = float(min(avg_grad / g_ref, 1.0) * 100.0)
    return {"contour_definition": contour_def, "avg_gradient": avg_grad, "is_well_defined": contour_def > 30.0}

def detect_hil(image_gray, mask, contour, viewport_mask=None):
    if contour is None:
        return {"hil_present": False, "hil_ratio": 0.0, "hil_mask": None}

    img = image_gray.astype(np.float32)
    if img.max() > 1:
        img /= 255.0

    mask_bin = (mask > 0.5) if mask.max() <= 1 else (mask > 127)
    if viewport_mask is not None:
        mask_bin = mask_bin & (viewport_mask > 0)

    node_pixels = img[mask_bin]
    if node_pixels.size == 0:
        return {"hil_present": False, "hil_ratio": 0.0, "hil_mask": None}

    mean_i = float(node_pixels.mean())
    std_i  = float(node_pixels.std())
    thr = mean_i + 0.5 * std_i
    bright = (img > thr) & mask_bin

    cy, cx = ndimage.center_of_mass(mask_bin.astype(float))
    if np.isnan(cx) or np.isnan(cy):
        x, y, w, h = cv2.boundingRect(contour)
        cx, cy = x + w // 2, y + h // 2

    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    dist = np.sqrt((xx - cx)**2 + (yy - cy)**2)

    x, y, w, h = cv2.boundingRect(contour)
    max_dist = np.sqrt(w**2 + h**2) / 2.0
    central = dist < (0.5 * max_dist)

    hil_mask = bright & central & mask_bin
    hil_area = int(hil_mask.sum())
    node_area = int(mask_bin.sum())
    hil_ratio = float(hil_area / node_area) if node_area > 0 else 0.0
    hil_present = hil_ratio > 0.05

    return {"hil_present": bool(hil_present), "hil_ratio": hil_ratio, "hil_mask": hil_mask}

def keep_best_component(mask_u8, prefer_center=True):
    m = mask_u8.astype(np.uint8)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(m, connectivity=8)
    if num <= 1:
        return m

    H, W = m.shape
    cx, cy = W / 2, H / 2
    ids = np.arange(1, num)
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(areas)[::-1]
    top = ids[order]

    if not prefer_center:
        return (labels == top[0]).astype(np.uint8)

    k = min(5, len(top))
    best = top[0]
    best_score = 1e18
    for comp_id in top[:k]:
        c = centroids[comp_id]
        dist2 = (c[0] - cx)**2 + (c[1] - cy)**2
        area = stats[comp_id, cv2.CC_STAT_AREA]
        score = dist2 + (1e6 / max(area, 1))
        if score < best_score:
            best_score = score
            best = comp_id

    return (labels == best).astype(np.uint8)
