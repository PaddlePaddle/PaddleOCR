from docx import Document
from docx.enum.style import WD_STYLE_TYPE

from paddleocr import doc2md_convert


def test_docx_distinguishes_inline_monospace_from_code_paragraphs(tmp_path):
    document = Document()
    document.styles["Normal"].font.name = "Calibri"

    prose = document.add_paragraph("Run ")
    prose.add_run("pip install").font.name = "Courier New"
    prose.add_run(" before continuing.")

    code = document.add_paragraph()
    code.add_run("pip install package").font.name = "Courier New"

    code_style = document.styles.add_style("Code Example", WD_STYLE_TYPE.PARAGRAPH)
    code_style.font.name = "Courier New"
    styled_code = document.add_paragraph(style=code_style)
    styled_code.add_run("python").font.name = "Courier New"
    styled_code.add_run(" -m package")

    document.add_paragraph("Back to prose.")
    path = tmp_path / "code-fonts.docx"
    document.save(path)

    assert doc2md_convert(path).markdown == (
        "Run pip install before continuing.\n\n"
        "```\npip install package\npython -m package\n```\n\n"
        "Back to prose."
    )
