import base64
import io
import os
import re

import cv2
import numpy as np
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel

app = FastAPI(title="Master Essay Scanner Vision Endpoint")


class ScanRequest(BaseModel):
    fileName: str = ""
    mimeType: str = ""
    fileBase64: str = ""
    extractedText: str = ""


def analyze_pixel_handwriting(image_bytes: bytes, file_name: str, extracted_text: str) -> dict:
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    width, height = pil_img.size
    rgb = np.array(pil_img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    lower_name = (file_name or "").lower()
    text = extracted_text or ""

    if any(k in lower_name for k in ["screenshot", "screen_shot", "snip"]):
        return {
            "visualAuthenticity": "Screen Photo Detected",
            "aiToolDetected": "Screen Capture / Display Source",
            "isDigitalFont": False,
        }

    # Isolate dark ink pixels relative to local paper background
    blur_bg = cv2.GaussianBlur(gray, (51, 51), 0)
    diff = cv2.subtract(blur_bg, gray)
    _, ink_mask = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)

    # Remove tiny dust/specks
    kernel = np.ones((2, 2), np.uint8)
    ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ink_mask)

    glyph_heights = []
    glyph_widths = []
    ink_densities = []

    for i in range(1, num_labels):
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        # Filter to character-sized connected strokes
        if 6 <= h <= int(height * 0.12) and 3 <= w <= int(width * 0.15) and area >= 12:
            glyph_heights.append(h)
            glyph_widths.append(w)
            ink_densities.append(area / float(w * h))

    digital_score = 0
    reasons = []

    # 1. Filename or smart typography hints
    if any(k in lower_name for k in ["typed", "printed", "digital", "font", "generated", "faux"]):
        digital_score += 2
        reasons.append("filename")
    if re.search(r"[“”‘’—–•▪]", text):
        digital_score += 2
        reasons.append("smart_typography")

    # 2. Connected-component glyph uniformity (Digital fonts repeat exact glyph heights & stroke density)
    if len(glyph_heights) >= 40:
        h_arr = np.array(glyph_heights, dtype=np.float32)
        d_arr = np.array(ink_densities, dtype=np.float32)

        h_cv = float(np.std(h_arr) / (np.mean(h_arr) + 1e-5))
        d_cv = float(np.std(d_arr) / (np.mean(d_arr) + 1e-5))

        if h_cv < 0.34:
            digital_score += 2
            reasons.append(f"uniform_glyph_height(cv={h_cv:.2f})")
        elif h_cv < 0.40:
            digital_score += 1

        if d_cv < 0.28:
            digital_score += 1
            reasons.append(f"uniform_stroke_density(cv={d_cv:.2f})")

    # 3. Horizontal projection row sharpness (Digital fonts align on razor-flat baselines)
    row_ink = np.sum(ink_mask > 0, axis=1).astype(np.float32)
    if row_ink.size > 50 and np.max(row_ink) > 0:
        row_norm = row_ink / np.max(row_ink)
        active_rows = row_norm > 0.12
        transitions = int(np.sum(np.abs(np.diff(active_rows.astype(np.int32)))))
        if transitions >= 14:
            gap_ink_ratio = float(np.mean(row_norm[~active_rows])) if np.any(~active_rows) else 1.0
            if gap_ink_ratio < 0.015:
                digital_score += 2
                reasons.append(f"razor_flat_baseline(gap={gap_ink_ratio:.4f})")

    if digital_score >= 3:
        return {
            "visualAuthenticity": "Digital Font Detected",
            "aiToolDetected": "Digital Handwriting Font / Text-to-Handwriting Generator",
            "isDigitalFont": True,
            "debug": reasons,
        }

    return {
        "visualAuthenticity": "Authentic Handwriting",
        "aiToolDetected": "None Identified",
        "isDigitalFont": False,
        "debug": reasons,
    }


@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/scan-vision")
def scan_vision(payload: ScanRequest):
    if not payload.fileBase64:
        return {
            "visualAuthenticity": "Inconclusive — No Image Data",
            "aiToolDetected": "None Identified",
            "isDigitalFont": False,
        }

    raw_bytes = base64.b64decode(payload.fileBase64)
    result = analyze_pixel_handwriting(raw_bytes, payload.fileName, payload.extractedText)
    return {
        "visualAuthenticity": result["visualAuthenticity"],
        "aiToolDetected": result["aiToolDetected"],
        "isDigitalFont": result["isDigitalFont"],
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
