"""Local PDF text editor backend (FastAPI + PyMuPDF).

Run:  .venv\\Scripts\\python.exe server.py   then open http://127.0.0.1:8765
"""
import os
import uuid
import webbrowser
from pathlib import Path

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

import scan

HERE = Path(__file__).parent
FONT_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"

# Uploaded documents, kept in memory for this local session:
# doc_id -> {"name", "bytes", "ocr": {page_number: items}}
DOCUMENTS: dict[str, dict] = {}

app = FastAPI()


# ---------------------------------------------------------------- fonts

# Normalised font-name prefix -> (regular, bold, italic, bold-italic) Windows font files.
SYSTEM_FONTS = {
    "arialnarrow": ("ARIALN.TTF", "ARIALNB.TTF", "ARIALNI.TTF", "ARIALNBI.TTF"),
    "arial": ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
    "helvetica": ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
    "timesnewroman": ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"),
    "times": ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"),
    "calibri": ("calibri.ttf", "calibrib.ttf", "calibrii.ttf", "calibriz.ttf"),
    "cambria": ("cambria.ttc", "cambriab.ttf", "cambriai.ttf", "cambriaz.ttf"),
    "georgia": ("georgia.ttf", "georgiab.ttf", "georgiai.ttf", "georgiaz.ttf"),
    "verdana": ("verdana.ttf", "verdanab.ttf", "verdanai.ttf", "verdanaz.ttf"),
    "tahoma": ("tahoma.ttf", "tahomabd.ttf", "tahoma.ttf", "tahomabd.ttf"),
    "segoeui": ("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf"),
    "trebuchet": ("trebuc.ttf", "trebucbd.ttf", "trebucit.ttf", "trebucbi.ttf"),
    "garamond": ("GARA.TTF", "GARABD.TTF", "GARAIT.TTF", "GARABD.TTF"),
    "couriernew": ("cour.ttf", "courbd.ttf", "couri.ttf", "courbi.ttf"),
    "courier": ("cour.ttf", "courbd.ttf", "couri.ttf", "courbi.ttf"),
}

# Built-in PDF base-14 fallbacks: (regular, bold, italic, bold-italic)
BASE14 = {
    "sans": ("helv", "hebo", "heit", "hebi"),
    "serif": ("tiro", "tibo", "tiit", "tibi"),
    "mono": ("cour", "cobo", "coit", "cobi"),
}

# Choices offered in the UI (besides "keep original").
FONT_CHOICES = ["Arial", "Times New Roman", "Calibri", "Cambria", "Georgia",
                "Verdana", "Tahoma", "Segoe UI", "Trebuchet", "Garamond", "Courier New"]


def normalise_font_name(font_name: str) -> str:
    if "+" in font_name[:8]:
        font_name = font_name.split("+", 1)[1]  # strip subset tag "ABCDEF+"
    return "".join(ch for ch in font_name.lower() if ch.isalnum())


def style_index(bold: bool, italic: bool) -> int:
    return (2 if italic else 0) + (1 if bold else 0)


def resolve_font(font_name: str, bold: bool, italic: bool) -> tuple[str, str | None]:
    """Return (fontname alias, fontfile path or None) for page.insert_text."""
    key = normalise_font_name(font_name)
    index = style_index(bold, italic)

    for prefix, files in SYSTEM_FONTS.items():
        if key.startswith(prefix):
            path = FONT_DIR / files[index]
            if path.exists():
                return "F_" + path.stem.lower(), str(path)
            break

    if any(word in key for word in ("times", "serif", "roman", "georgia", "garamond", "cambria", "minion")) \
            and "sans" not in key:
        family = "serif"
    elif any(word in key for word in ("courier", "mono", "consol")):
        family = "mono"
    else:
        family = "sans"
    return BASE14[family][index], None


BASE14_FILES = {"helv": "arial", "tiro": "times", "cour": "cour"}


def font_file(font_name: str, bold: bool, italic: bool) -> str:
    """A TrueType file for drawing text into images (base-14 fonts map to Windows equivalents)."""
    fontname, fontfile = resolve_font(font_name, bold, italic)
    if fontfile:
        return fontfile
    family = {"he": "arial", "ti": "times", "co": "courier"}[fontname[:2]]
    return resolve_font(family, bold, italic)[1] or str(FONT_DIR / "arial.ttf")


def span_style(span: dict) -> tuple[bool, bool]:
    key = normalise_font_name(span["font"])
    bold = bool(span["flags"] & 16) or any(w in key for w in ("bold", "black", "heavy", "semibold"))
    italic = bool(span["flags"] & 2) or "italic" in key or "oblique" in key
    return bold, italic


# ---------------------------------------------------------------- extraction

def color_to_hex(color: int) -> str:
    return f"#{color:06x}"


def hex_to_rgb(value: str) -> tuple[float, float, float]:
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))


def open_page(document, page_number: int):
    return document[page_number]


# PyMuPDF reads and writes text in *unrotated* page coordinates, while the
# browser shows the rendered (rotated) page. Everything sent to the browser is
# in visual coordinates; these helpers convert at the boundary.

def to_visual_rect(page, rect) -> pymupdf.Rect:
    return pymupdf.Rect(rect) * page.rotation_matrix


def to_visual_point(page, point) -> pymupdf.Point:
    return pymupdf.Point(point) * page.rotation_matrix


def is_visually_horizontal(page, direction) -> bool:
    m = page.rotation_matrix
    dx, dy = direction
    return dx * m.a + dy * m.c > 0.99


def merge_spans(spans: list[dict]) -> list[dict]:
    """Merge neighbouring spans on one line that share the same style."""
    merged = []
    for span in spans:
        if not span["text"]:
            continue
        previous = merged[-1] if merged else None
        if previous and previous["font"] == span["font"] \
                and abs(previous["size"] - span["size"]) < 0.01 \
                and previous["color"] == span["color"]:
            previous["text"] += span["text"]
            previous["bbox"] = tuple(pymupdf.Rect(previous["bbox"]) | pymupdf.Rect(span["bbox"]))
        else:
            merged.append(dict(span))
    return merged


def extract_items(document) -> tuple[list[dict], list[dict]]:
    pages, items = [], []
    for page_number in range(len(document)):
        page = open_page(document, page_number)
        visible_chars = 0

        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                if not is_visually_horizontal(page, line["dir"]):  # skip rotated / vertical text
                    continue
                for span in merge_spans(line["spans"]):
                    if not span["text"].strip():
                        continue
                    if span.get("alpha", 255) == 0:
                        continue  # invisible OCR layer of a scan; the image is edited instead
                    visible_chars += len(span["text"].strip())
                    bold, italic = span_style(span)
                    items.append({
                        "id": len(items),
                        "page": page_number,
                        "text": span["text"],
                        "bbox": [round(v, 3) for v in to_visual_rect(page, span["bbox"])],
                        "origin": [round(v, 3) for v in to_visual_point(page, span["origin"])],
                        "size": round(span["size"], 3),
                        "font": span["font"],
                        "color": color_to_hex(span["color"]),
                        "bold": bold,
                        "italic": italic,
                    })
        pages.append({"width": page.rect.width, "height": page.rect.height,
                      "scanned": scan.is_scanned(page, visible_chars)})
    return pages, items


# ---------------------------------------------------------------- editing

def redaction_rect(edit: dict) -> pymupdf.Rect:
    """Original bbox shrunk so that neighbouring lines/words are not caught."""
    x0, y0, x1, y1 = edit["original_bbox"]
    baseline = edit["original_origin"][1]
    size = edit["original_size"]
    top = max(y0, baseline - size * 0.6)
    bottom = min(y1, baseline - size * 0.1)
    if bottom <= top:
        top, bottom = y0 + (y1 - y0) * 0.3, y1 - (y1 - y0) * 0.3
    inset = min(1.0, (x1 - x0) * 0.1)
    return pymupdf.Rect(x0 + inset, top, x1 - inset, bottom)


def apply_page_edits(page, page_edits: list[dict]) -> None:
    scan_edits = [edit for edit in page_edits if edit.get("kind") == "ocr"]
    vector_edits = [edit for edit in page_edits if edit.get("kind") != "ocr"]
    blended = []
    if scan_edits:
        crisp, blended = scan.apply_scan_edits(page, scan_edits, font_file)
        vector_edits += crisp

    # Also removes any invisible OCR text layer under edited scan lines.
    originals = [edit for edit in page_edits if edit.get("original_bbox")]
    for edit in originals:
        page.add_redact_annot(redaction_rect(edit) * page.derotation_matrix, fill=False)
    if originals:
        # Remove text only; images and vector graphics stay intact.
        page.apply_redactions(
            images=pymupdf.PDF_REDACT_IMAGE_NONE,
            graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
        )

    for edit in vector_edits:
        if not edit["text"].strip():
            continue  # deleted
        draw_text(page, edit)
    for edit in blended:
        draw_text(page, edit, invisible=True)  # keeps text painted into a scan searchable


def draw_text(page, edit: dict, invisible: bool = False) -> None:
    fontname, fontfile = resolve_font(edit["font"], edit["bold"], edit["italic"])
    page.insert_text(
        pymupdf.Point(edit["origin"]) * page.derotation_matrix,
        edit["text"],
        fontsize=edit["size"],
        fontname=fontname,
        fontfile=fontfile,
        color=hex_to_rgb(edit["color"]),
        render_mode=3 if invisible else 0,
        rotate=page.rotation,
    )


def apply_edits(document, edits: list[dict]) -> None:
    by_page: dict[int, list[dict]] = {}
    for edit in edits:
        by_page.setdefault(edit["page"], []).append(edit)
    for page_number, page_edits in by_page.items():
        apply_page_edits(open_page(document, page_number), page_edits)


def load_document(doc_id: str):
    entry = DOCUMENTS.get(doc_id)
    if entry is None:
        raise HTTPException(404, "Document not found - please reopen the PDF.")
    return pymupdf.open(stream=entry["bytes"], filetype="pdf")


def render_png(page, zoom: float) -> bytes:
    return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).tobytes("png")


# ---------------------------------------------------------------- routes

class EditRequest(BaseModel):
    edits: list[dict]
    zoom: float = 2.0
    deleted_pages: list[int] = []


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/fonts")
def fonts():
    return [name for name in FONT_CHOICES if resolve_font(name, False, False)[1]]


@app.post("/api/open")
async def open_pdf(file: UploadFile = File(...), password: str = Form("")):
    data = await file.read()
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        raise HTTPException(400, "That file could not be opened as a PDF.")
    with document:
        # Owner-password-only files (print/copy restrictions) open without a password but are still encrypted.
        encrypted = bool(document.needs_pass or document.metadata.get("encryption"))
        if document.needs_pass:
            if not password:
                raise HTTPException(401, {"code": "password_required", "message": "This PDF is password protected."})
            if not document.authenticate(password):
                raise HTTPException(401, {"code": "password_incorrect", "message": "That password is incorrect."})
        if encrypted:
            # Keep a decrypted copy: every later render and save then works on (and downloads) an unlocked PDF.
            data = document.tobytes(encryption=pymupdf.PDF_ENCRYPT_NONE)
    with pymupdf.open(stream=data, filetype="pdf") as document:
        pages, items = extract_items(document)
    doc_id = uuid.uuid4().hex
    DOCUMENTS[doc_id] = {"name": file.filename or "document.pdf", "bytes": data, "ocr": {}, "unlocked": encrypted}
    return {"doc_id": doc_id, "name": DOCUMENTS[doc_id]["name"], "pages": pages, "items": items,
            "unlocked": encrypted}


@app.post("/api/ocr/{doc_id}/{page_number}")
def ocr(doc_id: str, page_number: int):
    cache = DOCUMENTS.get(doc_id, {}).get("ocr", {})
    if page_number not in cache:
        with load_document(doc_id) as document:
            page = open_page(document, page_number)
            text_rects = [to_visual_rect(page, span["bbox"])
                          for block in page.get_text("dict")["blocks"] for line in block.get("lines", [])
                          for span in line["spans"] if span.get("alpha", 255) and span["text"].strip()]
            cache[page_number] = scan.ocr_page(page, text_rects)
    return {"items": cache[page_number]}


@app.post("/api/render/{doc_id}/{page_number}")
def render(doc_id: str, page_number: int, request: EditRequest):
    with load_document(doc_id) as document:
        page_edits = [edit for edit in request.edits if edit["page"] == page_number]
        apply_edits(document, page_edits)
        png = render_png(open_page(document, page_number), request.zoom)
    return Response(png, media_type="image/png")


@app.post("/api/save/{doc_id}")
def save(doc_id: str, request: EditRequest):
    with load_document(doc_id) as document:
        deleted = sorted(set(request.deleted_pages))
        if any(not 0 <= number < document.page_count for number in deleted):
            raise HTTPException(400, "Page not found.")
        if len(deleted) >= document.page_count:
            raise HTTPException(400, "A PDF needs at least one page - restore a page before downloading.")
        # Edits use the original page numbers, so apply them before any page is removed.
        apply_edits(document, [edit for edit in request.edits if edit["page"] not in deleted])
        if deleted:
            document.delete_pages(deleted)
        try:
            document.subset_fonts()  # inserted system fonts are embedded whole otherwise
        except Exception:
            pass
        data = document.tobytes(garbage=3, deflate=True)
    stem = Path(DOCUMENTS[doc_id]["name"]).stem
    changed = request.edits or request.deleted_pages
    suffix = "-unlocked" if DOCUMENTS[doc_id]["unlocked"] and not changed else "-edited"
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{stem}{suffix}.pdf"'})


if __name__ == "__main__":
    import uvicorn

    url = "http://127.0.0.1:8765"
    print(f"PDF editor running at {url}  (Ctrl+C to stop)")
    if not os.environ.get("PDF_EDITOR_NO_BROWSER"):
        webbrowser.open(url)
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
