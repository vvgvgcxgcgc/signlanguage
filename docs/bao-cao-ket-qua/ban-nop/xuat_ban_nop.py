"""Export the contest submission: main report (<= 15 pages) and the separate Appendix A.

Layout follows the contest rules: A4, margins left 3 cm, right/top/bottom 2 cm,
single line spacing, Times New Roman 14. Reuses the helpers of ../xuat_docx.py.

    .venv/bin/python docs/bao-cao-ket-qua/ban-nop/xuat_ban_nop.py            # all docx files
    .venv/bin/python docs/bao-cao-ket-qua/ban-nop/xuat_ban_nop.py --preview  # also HTML -> PDF via Chrome to count pages

Outputs:
    bao-cao-chinh.docx            full cover (01 copy with all information)
    bao-cao-chinh-an-danh.docx    cover without school and student names (03 copies)
    phu-luc-a.docx                detailed explanations referenced from the main report
"""

from __future__ import annotations

import html
import importlib.util
import io
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Cm, Pt
from PIL import Image

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("xd", HERE.parent / "xuat_docx.py")
xd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xd)
yt = xd.yt

BODY_PT, TABLE_PT, CAPTION_PT = 14, 12, 14
xd.BODY_PT = yt.BODY_PT = BODY_PT
yt.TABLE_PT = TABLE_PT
GIF_TITLE_PX = 62          # the diagrams carry their own old caption in the top strip
IMAGE = re.compile(r"!\[(.+?)(?:\|(\d+(?:\.\d+)?))?\]\((.+?)\)")


def load_image(path: Path) -> Image.Image:
    image = Image.open(path)
    if getattr(image, "n_frames", 1) > 1:
        image.seek(image.n_frames - 1)
    image = image.convert("RGB")
    if path.suffix == ".gif":
        image = image.crop((0, GIF_TITLE_PX, image.width, image.height))
    return image


def setup(document) -> None:
    xd.setup(document)
    styles = document.styles
    normal = styles["Normal"].paragraph_format
    normal.line_spacing = 1.0
    normal.space_after = Pt(4)
    for name in ("Heading 1", "Heading 2", "Heading 3", "Heading 4"):
        fmt = styles[name].paragraph_format
        fmt.line_spacing = 1.0
        fmt.space_before = Pt(10 if name == "Heading 1" else 6)
        fmt.space_after = Pt(4)
        styles[name].font.size = Pt(14)
    styles["List Bullet"].paragraph_format.line_spacing = 1.0
    styles["List Bullet"].paragraph_format.space_after = Pt(3)


def picture(document, path: Path, alt: str, width_cm: float) -> None:
    buffer = io.BytesIO()
    load_image(path).save(buffer, "PNG")
    buffer.seek(0)
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.add_run().add_picture(buffer, width=Cm(width_cm))._inline.docPr.set("descr", alt)


def equation(document, path: Path, number: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.add_run().add_picture(str(path), width=Cm(14))._inline.docPr.set("descr", f"Công thức ({number})")


def appendix_title(document, title: str) -> None:
    for text, size, bold, after in (
        (title, 16, True, 4),
        ("Đề tài: Nhận diện ngôn ngữ ký hiệu tiếng Việt bằng các mạng nơ-ron nhân tạo, hỗ trợ giao tiếp cho người Điếc", 13, False, 4),
        ("Tài liệu kèm theo báo cáo kết quả; các mục A.1–A.15 được báo cáo chính tham chiếu đến.", 13, False, 12),
    ):
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.space_after = Pt(after)
        run = paragraph.add_run(text)
        run.bold, run.italic, run.font.size = bold or None, (not bold) or None, Pt(size)


def parse(source: Path) -> tuple[dict[str, str], list[str]]:
    text = source.read_text(encoding="utf8").replace("\\*", xd.STAR)
    front = re.match(r"---\n(.*?)\n---\n", text, re.S)
    meta = dict(line.split(": ", 1) for line in front[1].splitlines())
    return meta, text[front.end():].splitlines()


def convert(source: Path, target: Path, *, anonymous: bool = False, with_toc: bool = False) -> None:
    meta, lines = parse(source)
    document = Document()
    setup(document)
    document.core_properties.title = meta.get("title", "Báo cáo kết quả: Nhận diện ngôn ngữ ký hiệu tiếng Việt")
    document.core_properties.author = ""
    if "de_tai" in meta:
        if anonymous:
            meta = {**meta, "truong": "", "tac_gia": "", "huong_dan": ""}
            cover_anonymous(document, meta)
            for paragraph in document.tables[0].rows[0].cells[0].paragraphs:
                paragraph.paragraph_format.line_spacing = 1.0
        else:
            xd.cover(document, meta)
        for paragraph in document.tables[0].rows[0].cells[0].paragraphs:
            paragraph.paragraph_format.line_spacing = 1.0
        document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    else:
        appendix_title(document, meta["title"])
    holder = xd.toc(document) if with_toc else None
    entries: list[tuple[int, str, str]] = []
    xd.page_numbers(document)

    i = 0
    in_references = False
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip():
            continue
        if heading := re.match(r"(#{2,5}) (.+)", line):
            level = len(heading[1]) - 1
            h = document.add_heading(heading[2], level)
            if level == 1:
                h.alignment = WD_ALIGN_PARAGRAPH.LEFT
            if holder is not None and level <= 2:
                mark = f"_Toc{len(entries) + 1:04d}"
                xd.bookmark(h, mark, len(entries) + 1)
                entries.append((level, heading[2], mark))
            in_references = heading[2] == "TÀI LIỆU THAM KHẢO"
        elif formula := re.match(r"!\[Công thức \((\d+)\)\]\((.+?)\)", line):
            equation(document, (source.parent / formula[2]).resolve(), formula[1])
        elif image := IMAGE.match(line):
            picture(document, (source.parent / image[3]).resolve(), image[1], float(image[2] or 16))
        elif re.match(r"\*(Hình|Bảng) ", line):
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.space_after = Pt(6)
            xd.add_inline(paragraph, line.strip().strip("*"), CAPTION_PT, italic=True)
        elif line.startswith("|"):
            block = [line]
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            right = [cell.endswith(":") for cell in xd.split_row(block[1])]
            xd.add_table(document, [xd.split_row(row) for k, row in enumerate(block) if k != 1], right)
            document.paragraphs[-1].paragraph_format.space_after = Pt(0)
        elif line.startswith("- "):
            xd.add_inline(document.add_paragraph(style="List Bullet"), line[2:])
        elif number := re.match(r"(\d+)\. (.+)", line):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.8)
            paragraph.paragraph_format.first_line_indent = Cm(-0.8)
            paragraph.paragraph_format.tab_stops.add_tab_stop(Cm(0.8))
            paragraph.add_run(f"{number[1]}.\t")
            xd.add_inline(paragraph, number[2])
        else:
            paragraph = document.add_paragraph()
            if in_references:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                paragraph.paragraph_format.left_indent = Cm(0.9)
                paragraph.paragraph_format.first_line_indent = Cm(-0.9)
                paragraph.paragraph_format.space_after = Pt(2)
                xd.add_inline(paragraph, line)
            else:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                paragraph.paragraph_format.first_line_indent = Cm(1)
                xd.add_inline(paragraph, line)
    if holder is not None:
        xd.fill_toc(document, holder, entries)
    xd.restore_stars(document)
    document.settings.element.append(parse_xml(f'<w:updateFields {nsdecls("w")} w:val="true"/>'))
    document.save(target)
    print(target.name, f"{target.stat().st_size / 1e6:.1f} MB")


def cover_anonymous(document, meta: dict[str, str]) -> None:
    """Same framed cover, without school, students and supervisor (for the 03 blind copies)."""
    table_count = len(document.tables)
    xd.cover(document, {**meta, "tac_gia": "x"})
    cell = document.tables[table_count].rows[0].cells[0]
    for paragraph in list(cell.paragraphs):
        if paragraph.text.strip() in ("Tác giả:", "1. x", "Người hướng dẫn:"):
            paragraph._p.getparent().remove(paragraph._p)


# ---------------------------------------------------------------- HTML preview for page counting

CSS = """
@page { size: A4; margin: 2cm 2cm 2cm 3cm; }
body { font-family: 'Times New Roman'; font-size: 14pt; line-height: 1.15; margin: 0; }
p { margin: 0 0 4pt 0; text-align: justify; text-indent: 1cm; }
p.cap { text-align: center; text-indent: 0; font-style: italic; font-size: 14pt; margin-bottom: 6pt; }
p.ref { text-indent: -0.9cm; padding-left: 0.9cm; text-align: left; margin-bottom: 2pt; }
p.img { text-align: center; text-indent: 0; margin: 4pt 0 0 0; }
h1, h2, h3, h4 { font-size: 14pt; margin: 6pt 0 4pt 0; }
h1 { margin-top: 10pt; }
h4 { font-style: italic; }
ul { margin: 0 0 3pt 0; padding-left: 0.63cm; }
li { margin-bottom: 3pt; text-align: justify; }
table { border-collapse: collapse; width: 16cm; margin: 0 auto; font-size: 12pt; line-height: 1.0; }
td, th { border: 1px solid #000; padding: 1pt 3pt; }
th { font-weight: bold; }
.cover { height: 24cm; border: 4px double #000; page-break-after: always; text-align: center; }
"""


def inline_html(text: str) -> str:
    text = html.escape(text).replace(xd.STAR, "*")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = re.sub(r"&lt;(/?sub)&gt;", r"<\1>", text)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", text)


def preview(source: Path, target_pdf: Path) -> int:
    meta, lines = parse(source)
    out = [f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>"]
    if "de_tai" in meta:
        out.append("<div class='cover'></div>")
    ul = False
    refs = False
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.startswith("- ") and ul:
            out.append("</ul>")
            ul = False
        if not line.strip():
            continue
        if heading := re.match(r"(#{2,5}) (.+)", line):
            level = len(heading[1]) - 1
            out.append(f"<h{level}>{inline_html(heading[2])}</h{level}>")
            refs = heading[2] == "TÀI LIỆU THAM KHẢO"
        elif image := IMAGE.match(line):
            path = (source.parent / image[3]).resolve()
            img = load_image(path)
            width = 14 if image[1].startswith("Công thức") else float(image[2] or 16)
            png = target_pdf.parent / f"_{path.stem}.png"
            img.save(png)
            out.append(f"<p class='img'><img src='{png.name}' style='width:{width}cm'></p>")
        elif re.match(r"\*(Hình|Bảng) ", line):
            out.append(f"<p class='cap'>{inline_html(line.strip().strip('*'))}</p>")
        elif line.startswith("|"):
            block = [line]
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            rows = [xd.split_row(row) for k, row in enumerate(block) if k != 1]
            out.append("<table>" + "".join(
                "<tr>" + "".join(f"<{'th' if r == 0 else 'td'}>{inline_html(c)}</{'th' if r == 0 else 'td'}>" for c in row) + "</tr>"
                for r, row in enumerate(rows)) + "</table>")
        elif line.startswith("- "):
            if not ul:
                out.append("<ul>")
                ul = True
            out.append(f"<li>{inline_html(line[2:])}</li>")
        else:
            out.append(f"<p class='{'ref' if refs else ''}'>{inline_html(line)}</p>")
    out.append("</body></html>")
    page = target_pdf.with_suffix(".html")
    page.write_text("\n".join(out), encoding="utf8")
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={target_pdf}", page.as_uri()], check=True, capture_output=True, timeout=120)
    from pypdf import PdfReader
    return len(PdfReader(target_pdf).pages)


if __name__ == "__main__":
    main_md, appendix_md = HERE / "bao-cao-chinh.md", HERE / "phu-luc-a.md"
    convert(main_md, HERE / "bao-cao-chinh.docx")
    convert(main_md, HERE / "bao-cao-chinh-an-danh.docx", anonymous=True)
    convert(appendix_md, HERE / "phu-luc-a.docx", with_toc=True)
    if "--preview" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--preview") + 1]) if len(sys.argv) > sys.argv.index("--preview") + 1 else HERE
        for md in (main_md, appendix_md):
            print(md.stem, "≈", preview(md, out / f"{md.stem}.pdf"), "trang (xem trước HTML)")
