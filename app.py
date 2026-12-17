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

    # Isolate dark ink pixels relative to local background
    blur_bg = cv2.GaussianBlur(gray, (51, 51), 0)
    diff = cv2.subtract(blur_bg, gray)
    _, ink_mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

    kernel = np.ones((2, 2), np.uint8)
    ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ink_mask)

    glyph_heights = []
    glyph_widths = []
    ink_densities = []
    aspect_ratios = []
    y_centers = []

    for i in range(1, num_labels):
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if 6 <= h <= int(height * 0.14) and 3 <= w <= int(width * 0.16) and area >= 10:
            glyph_heights.append(h)
            glyph_widths.append(w)
            ink_densities.append(area / float(w * h))
            aspect_ratios.append(w / float(h))
            y_centers.append(float(centroids[i][1]))

    digital_score = 0
    reasons = []

    # 1. Explicit filename or typographic hints
    if any(k in lower_name for k in ["typed", "printed", "digital", "font", "generated", "faux"]):
        digital_score += 2
        reasons.append("filename_hint")
    if re.search(r"[“”‘’—–•▪]", text):
        digital_score += 2
        reasons.append("smart_typography")

    # 2. Glyph height, width, aspect ratio, and stroke fill uniformity
    if len(glyph_heights) >= 25:
        h_arr = np.array(glyph_heights, dtype=np.float32)
        w_arr = np.array(glyph_widths, dtype=np.float32)
        d_arr = np.array(ink_densities, dtype=np.float32)
        ar_arr = np.array(aspect_ratios, dtype=np.float32)

        h_cv = float(np.std(h_arr) / (np.mean(h_arr) + 1e-5))
        w_cv = float(np.std(w_arr) / (np.mean(w_arr) + 1e-5))
        d_cv = float(np.std(d_arr) / (np.mean(d_arr) + 1e-5))
        ar_cv = float(np.std(ar_arr) / (np.mean(ar_arr) + 1e-5))

        if h_cv < 0.38:
            digital_score += 1
            reasons.append(f"h_cv={h_cv:.2f}")
        if w_cv < 0.42:
            digital_score += 1
            reasons.append(f"w_cv={w_cv:.2f}")
        if d_cv < 0.32:
            digital_score += 1
            reasons.append(f"d_cv={d_cv:.2f}")
        if ar_cv < 0.38:
            digital_score += 1
            reasons.append(f"ar_cv={ar_cv:.2f}")

        # 3. Repeated identical glyph dimensions (rounded to nearest 2px)
        rounded_pairs = [f"{int(round(w / 2.0) * 2)}x{int(round(h / 2.0) * 2)}" for w, h in zip(glyph_widths, glyph_heights)]
        pair_counts = {}
        for p in rounded_pairs:
            pair_counts[p] = pair_counts.get(p, 0) + 1
        max_repeats = max(pair_counts.values()) if pair_counts else 0
        repeat_ratio = max_repeats / float(len(rounded_pairs))
        if max_repeats >= 6 and repeat_ratio >= 0.08:
            digital_score += 2
            reasons.append(f"repeated_glyphs={max_repeats}({repeat_ratio:.2f})")

    # 4. Horizontal projection line spacing regularity
    row_ink = np.sum(ink_mask > 0, axis=1).astype(np.float32)
    if row_ink.size > 50 and np.max(row_ink) > 0:
        row_norm = row_ink / np.max(row_ink)
        active_rows = np.where(row_norm > 0.10)[0]
        if len(active_rows) > 10:
            # Group contiguous active y-rows into text bands
            bands = []
            start = active_rows[0]
            prev = active_rows[0]
            for y in active_rows[1:]:
                if y - prev > 4:
                    bands.append((start + prev) / 2.0)
                    start = y
                prev = y
            bands.append((start + prev) / 2.0)

            if len(bands) >= 4:
                line_gaps = np.diff(bands)
                gap_cv = float(np.std(line_gaps) / (np.mean(line_gaps) + 1e-5))
                if gap_cv < 0.25:
                    digital_score += 1
                    reasons.append(f"even_line_spacing(cv={gap_cv:.2f})")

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
