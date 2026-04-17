"""
Plant Disease Detector + Severity Heatmap
==========================================
Upload a plant leaf image to:
  1. Detect disease type via color/texture analysis
  2. Generate a heatmap showing infected regions
  3. Calculate severity percentage
  4. Recommend treatment

Requirements:
    pip install opencv-python numpy pillow scipy scikit-image

Usage:
    python plant_disease_detector.py --image leaf.jpg
    python plant_disease_detector.py --image leaf.jpg --save

Controls (live window):
    S — save result
    Q — quit
"""

import cv2
import numpy as np
import argparse
import os
import sys
import time
from scipy.ndimage import gaussian_filter

try:
    from skimage.feature import local_binary_pattern
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False

# ── Disease profiles (color-range based detection) ─────────────────────────
# Each disease has HSV ranges for infected tissue + metadata
DISEASES = {
    "Early Blight (Alternaria)": {
        "hsv_lower": [(10, 40, 40)],
        "hsv_upper": [(30, 255, 200)],
        "infected_colors": [(30, 80, 180)],   # brownish
        "heatmap_color": (0, 0, 255),          # red heatmap
        "severity_weight": 1.2,
        "symptoms": "Dark brown concentric ring spots, yellowing around lesions",
        "treatment": [
            "Remove and destroy infected leaves immediately",
            "Apply copper-based fungicide (Bordeaux mixture)",
            "Ensure proper spacing for air circulation",
            "Avoid overhead watering — water at soil level",
            "Rotate crops next season",
        ],
        "risk_level": "MEDIUM",
    },
    "Late Blight (Phytophthora)": {
        "hsv_lower": [(100, 20, 20), (0, 0, 30)],
        "hsv_upper": [(140, 120, 100), (10, 60, 80)],
        "infected_colors": [(80, 40, 40)],
        "heatmap_color": (0, 0, 200),
        "severity_weight": 1.5,
        "symptoms": "Water-soaked dark patches, white mold on underside",
        "treatment": [
            "Apply systemic fungicide (metalaxyl or mancozeb)",
            "Remove infected tissue — bag and dispose, do NOT compost",
            "Improve drainage around plant base",
            "Apply preventive spray in humid conditions",
        ],
        "risk_level": "HIGH",
    },
    "Powdery Mildew": {
        "hsv_lower": [(0, 0, 180)],
        "hsv_upper": [(180, 40, 255)],
        "infected_colors": [(200, 200, 200)],
        "heatmap_color": (255, 100, 0),
        "severity_weight": 0.9,
        "symptoms": "White powdery coating on leaf surface, distorted growth",
        "treatment": [
            "Spray diluted neem oil (2 tsp per litre water)",
            "Apply potassium bicarbonate solution",
            "Increase sunlight exposure if possible",
            "Avoid excess nitrogen fertilizer",
        ],
        "risk_level": "LOW",
    },
    "Leaf Rust (Puccinia)": {
        "hsv_lower": [(5, 100, 100)],
        "hsv_upper": [(20, 255, 255)],
        "infected_colors": [(20, 120, 220)],
        "heatmap_color": (0, 140, 255),
        "severity_weight": 1.1,
        "symptoms": "Orange-brown pustules on leaf underside, yellow halos",
        "treatment": [
            "Apply triazole-based fungicide at first sign",
            "Remove heavily infected leaves",
            "Plant resistant varieties next season",
            "Avoid wetting foliage — drip irrigation preferred",
        ],
        "risk_level": "MEDIUM",
    },
    "Healthy": {
        "hsv_lower": [(35, 40, 40)],
        "hsv_upper": [(85, 255, 255)],
        "infected_colors": [],
        "heatmap_color": (0, 200, 0),
        "severity_weight": 0.0,
        "symptoms": "No visible disease symptoms detected",
        "treatment": [
            "Continue regular watering schedule",
            "Apply balanced NPK fertilizer monthly",
            "Monitor weekly for early signs of stress",
            "Maintain good air circulation",
        ],
        "risk_level": "NONE",
    },
}

RISK_COLORS = {
    "NONE":   (50, 200, 50),
    "LOW":    (50, 200, 200),
    "MEDIUM": (50, 150, 255),
    "HIGH":   (50, 50, 255),
}


# ── Core analysis ────────────────────────────────────────────────────────────

def extract_leaf_mask(img_bgr):
    """Isolate the leaf from background using green-range masking + morphology."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Green range (healthy leaf tissue)
    green_lo = np.array([25, 20, 20])
    green_hi = np.array([95, 255, 255])
    green_mask = cv2.inRange(hsv, green_lo, green_hi)

    # Also include brownish/yellowish diseased tissue
    disease_lo = np.array([5, 20, 30])
    disease_hi = np.array([45, 255, 220])
    disease_mask = cv2.inRange(hsv, disease_lo, disease_hi)

    # White/grey (powdery mildew)
    white_lo = np.array([0, 0, 150])
    white_hi = np.array([180, 50, 255])
    white_mask = cv2.inRange(hsv, white_lo, white_hi)

    combined = cv2.bitwise_or(green_mask, disease_mask)
    combined = cv2.bitwise_or(combined, white_mask)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=3)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  kernel, iterations=2)

    # Keep only the largest contour (the leaf)
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        leaf_mask = np.zeros_like(combined)
        cv2.drawContours(leaf_mask, [largest], -1, 255, -1)
        return leaf_mask
    return combined


def detect_disease(img_bgr, leaf_mask):
    """Score each disease by how well its color profile matches the image."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    leaf_pixels = np.sum(leaf_mask > 0)
    if leaf_pixels == 0:
        return "Healthy", {}, 0.0

    scores = {}
    disease_masks = {}

    for name, profile in DISEASES.items():
        if name == "Healthy":
            continue
        combined = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
        for lo, hi in zip(profile["hsv_lower"], profile["hsv_upper"]):
            mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
            combined = cv2.bitwise_or(combined, mask)

        # Only count pixels inside the leaf
        masked = cv2.bitwise_and(combined, combined, mask=leaf_mask)
        hit_pixels = np.sum(masked > 0)
        score = (hit_pixels / leaf_pixels) * profile["severity_weight"]
        scores[name] = score
        disease_masks[name] = masked

    best = max(scores, key=scores.get) if scores else "Healthy"
    best_score = scores.get(best, 0.0)

    if best_score < 0.04:          # below 4% → consider healthy
        best = "Healthy"
        best_score = 0.0

    return best, disease_masks, best_score


def build_heatmap(img_bgr, disease_mask, disease_name, leaf_mask):
    """
    Build a smooth heatmap overlay showing disease intensity.
    Uses Gaussian blurring to create smooth gradient zones.
    """
    h, w = img_bgr.shape[:2]

    if disease_name == "Healthy" or np.sum(disease_mask) == 0:
        # Green health map
        intensity = np.zeros((h, w), dtype=np.float32)
        intensity[leaf_mask > 0] = 0.3
        smoothed = gaussian_filter(intensity, sigma=20)
        heatmap_color = np.zeros((h, w, 3), dtype=np.uint8)
        norm = (smoothed / smoothed.max() * 255).astype(np.uint8) if smoothed.max() > 0 else smoothed.astype(np.uint8)
        heatmap_color[:, :, 1] = norm   # green channel
        overlay = cv2.addWeighted(img_bgr, 0.7, heatmap_color, 0.3, 0)
        return overlay

    # Disease intensity map
    intensity = disease_mask.astype(np.float32) / 255.0
    smoothed  = gaussian_filter(intensity, sigma=15)

    # Normalize
    if smoothed.max() > 0:
        smoothed = smoothed / smoothed.max()

    # Apply colormap (COLORMAP_JET: blue=low → red=high)
    colored = (smoothed * 255).astype(np.uint8)
    colored[leaf_mask == 0] = 0          # mask outside leaf
    heatmap_bgr = cv2.applyColorMap(colored, cv2.COLORMAP_JET)
    heatmap_bgr[leaf_mask == 0] = 0

    # Blend with original
    alpha_map = (smoothed * 0.65 + 0.15) * (leaf_mask / 255.0)
    alpha_map  = np.clip(alpha_map, 0, 0.75)

    result = img_bgr.copy().astype(np.float32)
    for c in range(3):
        result[:, :, c] = (
            img_bgr[:, :, c].astype(np.float32) * (1 - alpha_map) +
            heatmap_bgr[:, :, c].astype(np.float32) * alpha_map
        )
    return np.clip(result, 0, 255).astype(np.uint8)


def calculate_severity(disease_mask, leaf_mask):
    """Percentage of leaf area that is infected."""
    leaf_area = np.sum(leaf_mask > 0)
    if leaf_area == 0:
        return 0.0
    infected = np.sum(disease_mask > 0) if disease_mask is not None else 0
    raw = (infected / leaf_area) * 100
    return min(raw * 2.5, 100.0)   # scale up for visibility


def severity_label(pct):
    if pct < 5:   return "NONE",   (50, 200, 50)
    if pct < 20:  return "MILD",   (50, 220, 220)
    if pct < 45:  return "MODERATE",(50, 150, 255)
    if pct < 70:  return "SEVERE", (30, 80, 255)
    return            "CRITICAL",  (0,  0, 230)


# ── Result card renderer ─────────────────────────────────────────────────────

def render_result_card(disease_name, severity_pct, disease_info):
    """Create a styled info panel on the right side."""
    card_w, card_h = 420, 600
    card = np.ones((card_h, card_w, 3), dtype=np.uint8) * 18  # near-black bg

    y = 0

    # ── Header bar ──────────────────────────────────────────────────────────
    risk  = disease_info["risk_level"]
    rcolor = RISK_COLORS[risk]
    cv2.rectangle(card, (0, 0), (card_w, 60), rcolor, -1)
    cv2.putText(card, "PLANT HEALTH REPORT", (14, 22),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(card, f"Risk: {risk}", (14, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    y = 75

    # ── Disease name ────────────────────────────────────────────────────────
    name_lines = disease_name.split("(")
    cv2.putText(card, name_lines[0].strip(), (14, y),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
    if len(name_lines) > 1:
        cv2.putText(card, f"({name_lines[1]}", (14, y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
    y += 55

    # ── Severity bar ────────────────────────────────────────────────────────
    sev_label, sev_color = severity_label(severity_pct)
    cv2.putText(card, "Severity", (14, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    y += 20
    bar_w = card_w - 28
    cv2.rectangle(card, (14, y), (14 + bar_w, y + 18), (50, 50, 50), -1)
    filled = int(bar_w * severity_pct / 100)
    cv2.rectangle(card, (14, y), (14 + filled, y + 18), sev_color, -1)
    cv2.putText(card, f"{severity_pct:.1f}%  {sev_label}",
                (14, y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, sev_color, 1, cv2.LINE_AA)
    y += 50

    # ── Divider ─────────────────────────────────────────────────────────────
    cv2.line(card, (14, y), (card_w - 14, y), (50, 50, 50), 1)
    y += 14

    # ── Symptoms ────────────────────────────────────────────────────────────
    cv2.putText(card, "Symptoms", (14, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 200, 255), 1, cv2.LINE_AA)
    y += 18
    # word-wrap symptoms
    words = disease_info["symptoms"].split()
    line, lines = "", []
    for w in words:
        test = (line + " " + w).strip()
        if len(test) * 8 < card_w - 30:
            line = test
        else:
            lines.append(line)
            line = w
    lines.append(line)
    for ln in lines[:3]:
        cv2.putText(card, ln, (14, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)
        y += 17
    y += 8

    # ── Divider ─────────────────────────────────────────────────────────────
    cv2.line(card, (14, y), (card_w - 14, y), (50, 50, 50), 1)
    y += 14

    # ── Treatment ───────────────────────────────────────────────────────────
    cv2.putText(card, "Treatment Recommendations", (14, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 255, 160), 1, cv2.LINE_AA)
    y += 20
    for i, tip in enumerate(disease_info["treatment"][:4]):
        dot_x, dot_y = 16, y - 4
        cv2.circle(card, (dot_x, dot_y), 3, (100, 255, 160), -1)
        # wrap long tips
        if len(tip) > 44:
            tip = tip[:44] + "…"
        cv2.putText(card, tip, (26, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1, cv2.LINE_AA)
        y += 22
    y += 6

    # ── Legend ──────────────────────────────────────────────────────────────
    cv2.line(card, (14, y), (card_w - 14, y), (50, 50, 50), 1)
    y += 14
    cv2.putText(card, "Heatmap legend", (14, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 150, 150), 1)
    y += 18
    legend_items = [("Blue", "Low infection"), ("Green", "Moderate"), ("Red", "High infection")]
    colors_bgr   = [(200, 80, 80), (50, 200, 50), (50, 50, 220)]
    for (label, desc), col in zip(legend_items, colors_bgr):
        cv2.rectangle(card, (14, y - 10), (30, y + 2), col, -1)
        cv2.putText(card, f"{label}: {desc}", (36, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
        y += 18

    # ── Footer ──────────────────────────────────────────────────────────────
    cv2.putText(card, "[S] Save result   [Q] Quit", (14, card_h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1)

    return card


# ── Main ─────────────────────────────────────────────────────────────────────

def analyze_image(image_path, save=False):
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        sys.exit(1)

    # Resize for consistent processing
    target_h = 600
    scale = target_h / img.shape[0]
    img = cv2.resize(img, (int(img.shape[1] * scale), target_h))

    print(f"[INFO] Image loaded: {img.shape[1]}x{img.shape[0]}px")
    print("[INFO] Extracting leaf mask…")
    leaf_mask = extract_leaf_mask(img)

    print("[INFO] Detecting disease…")
    disease_name, disease_masks, score = detect_disease(img, leaf_mask)

    active_mask = disease_masks.get(disease_name, np.zeros(img.shape[:2], dtype=np.uint8))
    severity    = calculate_severity(active_mask, leaf_mask)

    print(f"[RESULT] Disease : {disease_name}")
    print(f"[RESULT] Severity: {severity:.1f}%")
    print(f"[RESULT] Risk    : {DISEASES[disease_name]['risk_level']}")

    print("[INFO] Generating heatmap…")
    heatmap_img = build_heatmap(img, active_mask, disease_name, leaf_mask)

    print("[INFO] Rendering result card…")
    card = render_result_card(disease_name, severity, DISEASES[disease_name])

    # Resize heatmap to match card height
    card_h = card.shape[0]
    hw     = int(heatmap_img.shape[1] * card_h / heatmap_img.shape[0])
    heatmap_resized = cv2.resize(heatmap_img, (hw, card_h))

    combined = np.hstack([heatmap_resized, card])

    if save:
        fname = f"plant_result_{int(time.time())}.png"
        cv2.imwrite(fname, combined)
        print(f"[SAVED] {fname}")

    cv2.namedWindow("Plant Disease Detector", cv2.WINDOW_NORMAL)
    disp_w = min(combined.shape[1], 1200)
    disp_h = int(combined.shape[0] * disp_w / combined.shape[1])
    cv2.resizeWindow("Plant Disease Detector", disp_w, disp_h)
    cv2.imshow("Plant Disease Detector", combined)

    print("\nPress [S] to save, [Q] to quit.")
    while True:
        key = cv2.waitKey(50) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            fname = f"plant_result_{int(time.time())}.png"
            cv2.imwrite(fname, combined)
            print(f"[SAVED] {fname}")

    cv2.destroyAllWindows()
    return disease_name, severity


# ── Demo mode: generate a synthetic test leaf ────────────────────────────────

def generate_demo_leaf():
    """Create a synthetic green leaf with brown disease spots for demo."""
    import math
    import random
    print("[DEMO] Generating synthetic leaf image…")
    h, w = 500, 600
    img = np.ones((h, w, 3), dtype=np.uint8) * 240  # white background

    # Leaf body (ellipse)
    cv2.ellipse(img, (w // 2, h // 2), (220, 160), -20, 0, 360, (45, 140, 45), -1)

    # Leaf veins
    for angle in [0, 20, -20, 40, -40]:
        rad = math.radians(angle - 90)
        x2  = int(w // 2 + 200 * math.cos(rad))
        y2  = int(h // 2 + 200 * math.sin(rad))
        cv2.line(img, (w // 2, h // 2), (x2, y2), (30, 100, 30), 2)

    # Disease spots (early blight — brown rings)
    spots = [(200, 220), (350, 180), (420, 300), (270, 350), (160, 310)]
    for (sx, sy) in spots:
        r = random.randint(18, 35)
        cv2.circle(img, (sx, sy), r, (25, 60, 130), -1)           # dark brown core
        cv2.circle(img, (sx, sy), r + 8, (30, 90, 160), 4)         # ring
        cv2.circle(img, (sx, sy), r + 14, (60, 160, 210), 3)       # yellow halo

    demo_path = "leaf1.jpg"
    cv2.imwrite(demo_path, img)
    print(f"[DEMO] Saved synthetic leaf to: {demo_path}")
    return demo_path


if __name__ == "__main__":
    import math

    parser = argparse.ArgumentParser(description="Plant Disease Detector + Heatmap")
    parser.add_argument("--image", type=str, help="Path to leaf image")
    parser.add_argument("--save",  action="store_true", help="Save result image")
    parser.add_argument("--demo",  action="store_true", help="Run with synthetic demo leaf")
    args = parser.parse_args()

    if args.demo or not args.image:
        img_path = generate_demo_leaf()
    else:
        img_path = args.image

    analyze_image(img_path, save=args.save)