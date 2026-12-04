"""Apply approved edits and export finalized documents to TXT, MD, DOCX, or PDF."""

import io
from docx import Document as DocxDocument
from fpdf import FPDF


def apply_approved_edits(original_text: str, approved_edits: list[dict]) -> tuple[str, list[str]]:
    """Apply approved edits verbatim to original_text.

    Returns:
        (updated_text, unmatched_edit_ids)
    """
    updated = original_text
    unmatched: list[str] = []
    for edit in approved_edits:
        target = edit.get("original_text", "")
        replacement = edit.get("suggested_text", "")
        if target and target in updated:
            updated = updated.replace(target, replacement, 1)
        else:
            unmatched.append(edit.get("id", "unknown"))
    return updated, unmatched


def export_to_txt(text: str) -> bytes:
    """Export document as UTF-8 plain text."""
    return text.encode("utf-8")


def export_to_markdown(text: str, synthesis: str = "") -> bytes:
    """Export document as Markdown, optionally appending the synthesis."""
    content = text.strip()
    if synthesis.strip():
        content += f"\n\n---\n\n## Synthesis\n\n{synthesis.strip()}\n"
    return content.encode("utf-8")


def export_to_docx(text: str, synthesis: str = "") -> bytes:
    """Export document to a Word (.docx) byte buffer."""
    doc = DocxDocument()
    for block in text.splitlines():
        doc.add_paragraph(block)
    if synthesis.strip():
        doc.add_heading("Synthesis", level=2)
        for line in synthesis.splitlines():
            doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _latin1_safe(text: str) -> str:
    """Normalize common Unicode punctuation for built-in FPDF core fonts."""
    replacements = {
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "--",
        "\u2026": "...",
        "\u2022": "*",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_to_pdf(text: str, synthesis: str = "") -> bytes:
    """Export document to a PDF byte buffer using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)

    for line in text.splitlines():
        safe_line = _latin1_safe(line) if line.strip() else " "
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 6, safe_line, new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")

    if synthesis.strip():
        pdf.ln(6)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", style="B", size=13)
        pdf.cell(pdf.epw, 8, "Synthesis", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=11)
        for line in synthesis.splitlines():
            safe_line = _latin1_safe(line) if line.strip() else " "
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 6, safe_line, new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")

    return bytes(pdf.output())
