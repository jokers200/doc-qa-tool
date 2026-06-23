"""一次性脚本:生成 sample.pdf 与 sample.docx。跑一次后可删."""
from pathlib import Path

from pypdf import PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from docx import Document as DocxDocument

HERE = Path(__file__).parent


def make_pdf():
    path = HERE / "sample.pdf"
    c = canvas.Canvas(str(path), pagesize=letter)
    c.drawString(100, 750, "Sample PDF Document")
    c.drawString(100, 730, "This PDF tests pypdf loader.")
    c.drawString(100, 710, "It contains multiple lines for chunking.")
    c.save()
    print(f"created {path}")


def make_docx():
    path = HERE / "sample.docx"
    doc = DocxDocument()
    doc.add_heading("Sample Word Document", 0)
    doc.add_paragraph("This Word docx tests python-docx loader.")
    doc.add_paragraph("第二段中文内容,用于测试中文处理。")
    doc.save(str(path))
    print(f"created {path}")


if __name__ == "__main__":
    make_pdf()
    make_docx()
