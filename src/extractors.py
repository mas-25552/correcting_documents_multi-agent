"""Document text extraction for PDF, DOCX, TXT/MD, and Images (OCR / Vision fallback)."""

import base64
import io
from pathlib import Path

import fitz  # PyMuPDF
from docx import Document as DocxDocument
from PIL import Image
from groq import Groq

from src.config import DEFAULT_VISION_MODEL

try:
    import pytesseract
    HAS_PYTESSERACT = True
except ImportError:
    HAS_PYTESSERACT = False


def _ocr_with_tesseract(image: Image.Image) -> str | None:
    """Attempt local OCR with pytesseract; return None if Tesseract binary is unavailable."""
    if not HAS_PYTESSERACT:
        return None
    try:
        text = pytesseract.image_to_string(image)
        return text.strip() or None
    except Exception:
        return None


def _ocr_with_groq_vision(image_bytes: bytes, mime_type: str, groq_api_key: str) -> str:
    """Fallback OCR using Groq Vision when Tesseract is not installed."""
    if not groq_api_key:
        raise RuntimeError(
            "Tesseract OCR is not available on this system and no GROQ_API_KEY was provided for Vision OCR fallback."
        )
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    client = Groq(api_key=groq_api_key)
    response = client.chat.completions.create(
        model=DEFAULT_VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Transcribe all readable text from this image/document page accurately, preserving structure. Output only the extracted text.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                    },
                ],
            }
        ],
        temperature=0.0,
    )
    return (response.choices[0].message.content or "").strip()


def extract_text_from_image_bytes(
    image_bytes: bytes,
    mime_type: str = "image/png",
    groq_api_key: str = "",
) -> str:
    """Extract text from an image using Tesseract OCR, falling back to Groq Vision."""
    image = Image.open(io.BytesIO(image_bytes))
    text = _ocr_with_tesseract(image)
    if text:
        return text
    return _ocr_with_groq_vision(image_bytes, mime_type, groq_api_key)


def extract_text_from_pdf_bytes(pdf_bytes: bytes, groq_api_key: str = "") -> str:
    """Extract text from a PDF; falls back to OCR for scanned pages without selectable text."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages_text: list[str] = []
    for page in doc:
        page_text = page.get_text("text").strip()
        if page_text:
            pages_text.append(page_text)
        else:
            pix = page.get_pixmap(dpi=200)
            img_bytes = pix.tobytes("png")
            ocr_text = extract_text_from_image_bytes(
                img_bytes, mime_type="image/png", groq_api_key=groq_api_key
            )
            if ocr_text:
                pages_text.append(ocr_text)
    doc.close()
    return "\n\n".join(pages_text).strip()


def extract_text_from_docx_bytes(docx_bytes: bytes) -> str:
    """Extract paragraphs and table text from a DOCX file."""
    doc = DocxDocument(io.BytesIO(docx_bytes))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(row_cells))
    return "\n".join(parts).strip()


def extract_text_from_upload(
    filename: str,
    file_bytes: bytes,
    groq_api_key: str = "",
) -> str:
    """Dispatch extraction based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext in {".txt", ".md", ".csv"}:
        return file_bytes.decode("utf-8", errors="replace").strip()
    if ext == ".pdf":
        return extract_text_from_pdf_bytes(file_bytes, groq_api_key=groq_api_key)
    if ext == ".docx":
        return extract_text_from_docx_bytes(file_bytes)
    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else f"image/{ext.lstrip('.')}"
        return extract_text_from_image_bytes(
            file_bytes, mime_type=mime, groq_api_key=groq_api_key
        )
    raise ValueError(f"Unsupported file format: {ext}")
