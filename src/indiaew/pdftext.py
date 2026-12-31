"""Get text out of PDFs and scanned images: the PDF's own text if it has any, OCR if it's a scan.

There are two OCR engines. The one built into Windows is fast (a few seconds a page), and when it
can't read a page it tends to return very little rather than wrong text. RapidOCR is about eight
times slower, but better on faint scans and phone photos.
"""
import logging
import re
import zipfile
from pathlib import Path

# pypdf warns about every slightly malformed PDF; the text still comes out fine
logging.getLogger("pypdf").setLevel(logging.ERROR)

_engines = {}


def _load_engines():
    # Import order matters here. RapidOCR has to come before the Windows libraries, otherwise
    # Python crashes (a DLL clash between onnxruntime/OpenCV and winrt).
    if _engines:
        return
    from rapidocr_onnxruntime import RapidOCR
    _engines["rapid"] = RapidOCR()
    try:
        from winrt.windows.globalization import Language
        from winrt.windows.media.ocr import OcrEngine
        _engines["windows"] = OcrEngine.try_create_from_language(Language("en-US"))
    except ImportError:
        _engines["windows"] = None


def ocr_windows(image) -> str | None:
    """Text from the Windows OCR engine, or None if it isn't available (not on Windows)."""
    _load_engines()
    engine = _engines["windows"]
    if engine is None:
        return None
    import asyncio

    from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.storage.streams import DataWriter

    img = image.convert("RGBA")
    writer = DataWriter()
    writer.write_bytes(img.tobytes())
    bitmap = SoftwareBitmap.create_copy_from_buffer(writer.detach_buffer(), BitmapPixelFormat.RGBA8,
                                                    img.width, img.height)

    async def recognise():
        return await engine.recognize_async(bitmap)

    try:
        asyncio.get_running_loop()
    except RuntimeError:  # plain Python: no event loop yet
        result = asyncio.run(recognise())
    else:  # Jupyter already has a loop running, so asyncio.run has to go on its own thread
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1) as pool:
            result = pool.submit(asyncio.run, recognise()).result()
    return " ".join(line.text for line in result.lines)


def ocr_rapid(image) -> str:
    _load_engines()
    import numpy as np
    result, _ = _engines["rapid"](np.asarray(image.convert("RGB")))
    return " ".join(r[1] for r in (result or []))


def page_images(path, max_pages=2, width=2000):
    """Yield the first `max_pages` pages as images, scaled to `width` pixels wide."""
    path = Path(path)
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        from PIL import Image
        img = Image.open(path)
        yield img.resize((width, round(img.height * width / img.width)))
        return
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(path))
    for i in range(min(len(pdf), max_pages)):
        page = pdf[i]
        yield page.render(scale=width / page.get_width()).to_pil()


def pdf_text(path, max_pages=None) -> str:
    from pypdf import PdfReader
    try:
        pages = PdfReader(str(path)).pages
        text = " ".join((p.extract_text() or "") for p in pages[:max_pages])
    except Exception:
        return ""
    # some fonts decode to lone surrogate characters, which cannot be saved as UTF-8
    return text.encode("utf-8", "replace").decode("utf-8")


def docx_text(path) -> str:
    with zipfile.ZipFile(path) as z:
        return re.sub(r"<[^>]+>", " ", z.read("word/document.xml").decode("utf8", "ignore"))


def zip_text(path, max_pages=3) -> tuple[str, str]:
    """Text of every PDF inside a ZIP, joined together."""
    import tempfile
    texts, hows = [], []
    if not zipfile.is_zipfile(path):  # a few downloads got cut off: they start like a ZIP but aren't one
        return "", "zip: unreadable"
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory() as tmp:
        for member in z.namelist():
            if member.lower().endswith(".pdf"):
                inner = Path(tmp) / f"{len(texts)}.pdf"
                inner.write_bytes(z.read(member))
                text, how = read_text(inner, max_pages=max_pages)
                texts.append(text)
                hows.append(how)
    return " ".join(texts), "zip: " + ", ".join(hows) if hows else "zip: no pdf"


def read_text(path, max_pages=3, min_chars=200) -> tuple[str, str]:
    """Text of a document and how it was read ('text' or 'ocr').

    Scans go through Windows OCR (RapidOCR when not on Windows), first `max_pages` pages only.
    """
    path = Path(path)
    if path.suffix.lower() == ".docx":
        return docx_text(path), "text"
    if path.suffix.lower() == ".zip":
        return zip_text(path, max_pages)
    text = pdf_text(path, max_pages) if path.suffix.lower() == ".pdf" else ""
    if len(text.strip()) >= min_chars:
        return text, "text"
    try:
        images = list(page_images(path, max_pages=max_pages))
    except Exception:
        return text, "unreadable"
    ocr = [ocr_windows(img) for img in images]
    if any(t is None for t in ocr):  # no Windows OCR here
        ocr = [ocr_rapid(img) for img in images]
    return " ".join(ocr), "ocr"
