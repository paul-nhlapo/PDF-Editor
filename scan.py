"""Editing text inside images (scanned / picture-based PDF pages).

Reading:  render the page, OCR it, and measure each line's baseline, size,
          ink colour, background colour and boldness from the pixels.
Writing:  erase the original line from the page *image itself* (so the old
          text is really gone from the file), then either paint the new text
          into the image ("blend") or leave it to be drawn as vector text ("crisp").
"""
import threading

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OCR_DPI = 200
MAX_SKEW_DEGREES = 5          # lines tilted more than this are left alone
CAP_HEIGHT_RATIO = 0.70       # cap height / font size for typical fonts
BOLD_STROKE_RATIO = 0.125     # stroke width / font size above which text is bold

_engine = None
_engine_lock = threading.Lock()


def ocr_engine():
    global _engine
    if _engine is None:
        from rapidocr import LangRec, RapidOCR
        _engine = RapidOCR(params={"Rec.lang_type": LangRec.EN, "Global.log_level": "error"})
    return _engine


# ---------------------------------------------------------------- helpers

def to_hex(rgb) -> str:
    r, g, b = (int(round(float(v))) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_rgb255(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def image_area_on_page(page) -> float:
    """Fraction of the page covered by images."""
    covered = 0.0
    for info in page.get_image_info():
        rect = (pymupdf.Rect(info["bbox"]) * page.rotation_matrix) & page.rect
        if not rect.is_empty:
            covered += abs(rect)
    return min(1.0, covered / abs(page.rect)) if abs(page.rect) else 0.0


def is_scanned(page, visible_chars: int) -> bool:
    return visible_chars < 50 and image_area_on_page(page) >= 0.3


# ---------------------------------------------------------------- reading

def analyse_line(rgb: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> dict | None:
    """Measure one OCR line from its pixel crop (all values in pixels)."""
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = binary > 0
    if ink.mean() > 0.5:          # light text on a dark background
        ink = ~ink
    if ink.sum() < 10:
        return None

    columns = np.where(ink.any(axis=0))[0]
    rows = np.where(ink.any(axis=1))[0]
    tops = np.array([np.argmax(ink[:, c]) for c in columns])
    bottoms = np.array([ink.shape[0] - 1 - np.argmax(ink[::-1, c]) for c in columns])
    baseline = float(np.median(bottoms)) + 1          # most glyphs sit on the baseline
    cap_top = float(np.percentile(tops, 10))
    size = max(4.0, (baseline - cap_top) / CAP_HEIGHT_RATIO)

    # Background: pixels well away from any ink.
    near_ink = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    background_pixels = crop[~near_ink]
    if len(background_pixels) < 10:
        background_pixels = crop[~ink]
    background = np.median(background_pixels, axis=0)

    # Ink colour: the ink pixels furthest from the background (avoids anti-aliased edges).
    ink_pixels = crop[ink]
    distance = np.abs(ink_pixels.astype(np.float32) - background).sum(axis=1)
    core = ink_pixels[distance >= np.percentile(distance, 60)]
    color = np.median(core, axis=0)

    # Stroke width from the distance transform's ridge.
    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    ridge = (dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)))
    stroke = 2 * float(np.median(dist[ridge])) if ridge.any() else 0.0
    bold = stroke / size > BOLD_STROKE_RATIO

    return {
        "left": x0 + float(columns[0]), "right": x0 + float(columns[-1]) + 1,
        "top": y0 + float(rows[0]), "bottom": y0 + float(rows[-1]) + 1,
        "baseline": y0 + baseline, "size": size,
        "color": to_hex(color), "bg": to_hex(background), "bold": bool(bold),
    }


def ocr_page(page, text_rects: list[pymupdf.Rect]) -> list[dict]:
    """OCR a page and return editable items (page coordinates, points)."""
    zoom = OCR_DPI / 72
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    with _engine_lock:
        result = ocr_engine()(rgb)
    if result.boxes is None:
        return []

    items = []
    for box, text, score in zip(result.boxes, result.txts, result.scores):
        text = text.strip()
        if not text:
            continue
        box = np.asarray(box, dtype=np.float32)
        (tlx, tly), (trx, try_) = box[0], box[1]
        if abs(np.degrees(np.arctan2(try_ - tly, trx - tlx))) > MAX_SKEW_DEGREES:
            continue
        x0, y0 = np.floor(box.min(axis=0)).astype(int)
        x1, y1 = np.ceil(box.max(axis=0)).astype(int)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(pix.w, x1), min(pix.h, y1)
        if len(text) >= 2 and (x1 - x0) < (y1 - y0):
            continue  # vertical text (e.g. a sideways scan)
        line = analyse_line(rgb, x0, y0, x1, y1)
        if line is None:
            continue

        ink_rect = pymupdf.Rect(line["left"], line["top"], line["right"], line["bottom"]) / zoom
        if any(abs(ink_rect & rect) > 0.5 * abs(ink_rect) for rect in text_rects):
            continue  # real (non-image) text is already editable here

        size = line["size"] / zoom
        baseline = line["baseline"] / zoom
        items.append({
            "page": page.number,
            "text": text,
            "bbox": [round(v, 3) for v in (ink_rect.x0, min(ink_rect.y0, baseline - size * 0.9),
                                            ink_rect.x1, max(ink_rect.y1, baseline + size * 0.22))],
            "ink_bbox": [round(v, 3) for v in ink_rect],
            "origin": [round(ink_rect.x0, 3), round(baseline, 3)],
            "size": round(size, 2),
            "font": "Arial",
            "color": line["color"],
            "bg": line["bg"],
            "bold": line["bold"],
            "italic": False,
            "kind": "ocr",
            "mode": "blend",
            "confidence": round(float(score), 3),
        })
    return items


# ---------------------------------------------------------------- writing

class PageImage:
    """A decoded page image plus the mapping from page coordinates to its pixels."""

    def __init__(self, page, info: dict):
        document = page.parent
        self.xref = info["xref"]
        pix = pymupdf.Pixmap(document, self.xref)
        if pix.alpha:
            pix = pymupdf.Pixmap(pix, 0)
        if pix.colorspace is None:
            raise ValueError("stencil mask images are not editable")
        if pix.colorspace.n not in (1, 3):
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        self.pixels = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n).copy()
        self.was_jpeg = "DCTDecode" in document.xref_get_key(self.xref, "Filter")[1]
        # visual page coords -> unrotated page coords -> unit square -> pixels
        self.matrix = page.derotation_matrix * ~pymupdf.Matrix(info["transform"]) * pymupdf.Matrix(pix.w, pix.h)
        m = self.matrix
        self.upright = abs(m.b) < 1e-6 and abs(m.c) < 1e-6 and m.a > 0 and m.d > 0
        self.dirty = False

    @property
    def height(self):
        return self.pixels.shape[0]

    @property
    def width(self):
        return self.pixels.shape[1]

    def pixel_box(self, rect: pymupdf.Rect, pad: float = 0) -> tuple[int, int, int, int] | None:
        box = (rect * self.matrix).normalize()
        x0 = max(0, int(np.floor(box.x0 - pad)))
        y0 = max(0, int(np.floor(box.y0 - pad)))
        x1 = min(self.width, int(np.ceil(box.x1 + pad)))
        y1 = min(self.height, int(np.ceil(box.y1 + pad)))
        return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None

    def ensure_rgb(self):
        if self.pixels.shape[2] == 1:
            self.pixels = np.repeat(self.pixels, 3, axis=2)

    def encoded(self) -> bytes:
        pixels = self.pixels if self.pixels.shape[2] == 1 else cv2.cvtColor(self.pixels, cv2.COLOR_RGB2BGR)
        if self.was_jpeg:
            ok, data = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 92])
        else:
            ok, data = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        if not ok:
            raise ValueError("could not encode image")
        return data.tobytes()


def erase(image: PageImage, ink_rect: pymupdf.Rect, size_pt: float) -> None:
    """Remove the text pixels inside ink_rect, filling with the surrounding background."""
    scale = abs(image.matrix.a) or abs(image.matrix.b) or 1
    pad = max(2.0, 0.08 * size_pt * scale)
    box = image.pixel_box(ink_rect, pad)
    if box is None:
        return
    x0, y0, x1, y1 = box
    ring = int(max(4, (y1 - y0) * 0.3))
    rx0, ry0 = max(0, x0 - ring), max(0, y0 - ring)
    rx1, ry1 = min(image.width, x1 + ring), min(image.height, y1 + ring)

    window = image.pixels[ry0:ry1, rx0:rx1]
    inner = np.zeros(window.shape[:2], bool)
    inner[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = True
    gray = window[..., 0] if window.shape[2] == 1 else cv2.cvtColor(window, cv2.COLOR_RGB2GRAY)

    ring_pixels = window[~inner].astype(np.float32)
    if len(ring_pixels) == 0:
        ring_pixels = window.reshape(-1, window.shape[2]).astype(np.float32)
    background = np.median(ring_pixels, axis=0)
    ring_gray = gray[~inner] if (~inner).any() else gray.ravel()
    noise = float(np.std(ring_gray))
    background_gray = float(np.median(ring_gray))

    # Text pixels = anything inside the box that differs clearly from the background.
    threshold = max(25.0, 3 * min(noise, 20))
    mask = inner & (np.abs(gray.astype(np.float32) - background_gray) > threshold)
    grow = max(1, int(round(pad * 0.75)))
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) > 0
    mask &= inner
    if not mask.any():
        return
    image.dirty = True

    if noise < 12:
        # Plain paper: fill with the paper colour plus matching grain.
        rng = np.random.default_rng()
        fill = background + rng.normal(0, max(noise, 0.5), (int(mask.sum()), window.shape[2]))
        window[mask] = np.clip(fill, 0, 255).astype(np.uint8)
    else:
        # Textured / shaded background: reconstruct it from the surroundings.
        mask_u8 = mask.astype(np.uint8) * 255
        if window.shape[2] == 1:
            window[..., 0] = cv2.inpaint(window[..., 0], mask_u8, 3, cv2.INPAINT_TELEA)
        else:
            window[:] = cv2.inpaint(window, mask_u8, 3, cv2.INPAINT_TELEA)


def draw_blended(image: PageImage, edit: dict, font_path: str) -> None:
    """Paint text into the image pixels, softened to match the scan."""
    m = image.matrix
    size_px = edit["size"] * m.a
    font = ImageFont.truetype(font_path, max(1.0, size_px))
    text = edit["text"]
    left, top, right, bottom = font.getbbox(text, anchor="ls")
    margin = int(np.ceil(size_px * 0.1)) + 2
    width, height = int(right - left) + 2 * margin, int(bottom - top) + 2 * margin
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).text((margin - left, margin - top), text, font=font, fill=255, anchor="ls")
    if abs(m.d - m.a) / m.a > 0.02:  # non-square pixels
        height = max(1, int(round(height * m.d / m.a)))
        mask = mask.resize((width, height), Image.LANCZOS)
    mask = mask.filter(ImageFilter.GaussianBlur(max(0.3, 0.22 * m.a)))
    alpha = np.asarray(mask, np.float32) / 255

    origin = pymupdf.Point(edit["origin"]) * m
    x = int(round(origin.x + left - margin))
    y = int(round(origin.y + (top - margin) * m.d / m.a))
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(image.width, x + width), min(image.height, y + height)
    if x1 <= x0 or y1 <= y0:
        return
    alpha = alpha[y0 - y:y1 - y, x0 - x:x1 - x][..., None]

    rgb = np.array(hex_to_rgb255(edit["color"]), np.float32)
    if image.pixels.shape[2] == 1:
        if np.ptp(rgb) > 12:
            image.ensure_rgb()
        else:
            rgb = rgb[:1]
    region = image.pixels[y0:y1, x0:x1].astype(np.float32)
    image.dirty = True
    image.pixels[y0:y1, x0:x1] = np.clip(region * (1 - alpha) + rgb * alpha, 0, 255).astype(np.uint8)


def find_image(page, images: dict, rect: pymupdf.Rect) -> PageImage | None:
    best, best_area = None, 0.0
    for info in page.get_image_info(xrefs=True):
        if not info.get("xref"):
            continue  # inline images cannot be replaced
        visual = pymupdf.Rect(info["bbox"]) * page.rotation_matrix
        overlap = abs(visual & rect)
        if overlap > best_area:
            best, best_area = info, overlap
    if best is None or best_area < 0.5 * abs(rect):
        return None
    if best["xref"] not in images:
        try:
            images[best["xref"]] = PageImage(page, best)
        except Exception:
            images[best["xref"]] = None
    return images[best["xref"]]


def apply_scan_edits(page, edits: list[dict], font_path) -> tuple[list[dict], list[dict]]:
    """Erase and redraw OCR'd text. Returns (edits to draw as vector text, edits drawn into images)."""
    images: dict[int, PageImage | None] = {}
    targets = []
    for edit in edits:
        rect = pymupdf.Rect(edit["original_ink_bbox"])
        image = find_image(page, images, rect)
        if image is not None:
            erase(image, rect, edit["original_size"])
        else:
            # Text that isn't inside an editable image: cover it with its background colour.
            page.draw_rect((rect + (-1, -1, 1, 1)) * page.derotation_matrix, color=None, fill=tuple(c / 255 for c in hex_to_rgb255(edit["bg"])))
        targets.append(image)

    vector, blended = [], []
    for edit, image in zip(edits, targets):
        if not edit["text"].strip():
            continue
        # Blend into the image the text now sits on (it may have been moved).
        destination = find_image(page, images, pymupdf.Rect(edit["origin"], edit["origin"]) + (0, -edit["size"], edit["size"], 0))
        if edit.get("mode") == "blend" and destination is not None and destination.upright:
            draw_blended(destination, edit, font_path(edit["font"], edit["bold"], edit["italic"]))
            blended.append(edit)
        else:
            vector.append(edit)

    for image in images.values():
        if image is not None and image.dirty:
            page.replace_image(image.xref, stream=image.encoded())
    return vector, blended
