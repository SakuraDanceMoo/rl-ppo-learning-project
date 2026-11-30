"""Export the authored report, including its real result figures, to Word.

Requires python-docx. Markdown remains the authoritative report source.
"""
import re
import argparse
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=root / 'docs/reports/RL项目阶段报告.md')
    args = parser.parse_args()
    source = args.source.resolve()
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    for style_name in ['Normal', 'Title', 'Heading 1', 'Heading 2']:
        style = doc.styles[style_name]
        style.font.name = 'Microsoft YaHei'
        rpr = style.element.get_or_add_rPr()
        fonts = rpr.find(qn('w:rFonts'))
        if fonts is None:
            fonts = OxmlElement('w:rFonts')
            rpr.append(fonts)
        fonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    doc.styles['Normal'].font.size = Pt(10.5)
    doc.styles['Normal'].paragraph_format.line_spacing = 1.25
    for line in source.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        picture = re.fullmatch(r'!\[(.*?)\]\((.*?)\)', line)
        if picture:
            target = (source.parent / picture[2]).resolve()
            doc.add_picture(str(target), width=Inches(6.5))
            doc.add_paragraph(picture[1], style='Caption')
        elif line.startswith('# '):
            doc.add_heading(line[2:], 0)
        elif line.startswith('## '):
            doc.add_heading(line[3:], 1)
        else:
            # Keep local relative references visible and usable after unpacking.
            text = re.sub(r'\[([^]]+)\]\(([^)]+)\)', r'\1（\2）', line)
            doc.add_paragraph(text)
    output = source.with_suffix('.docx')
    doc.save(output)
    print(output)


if __name__ == '__main__':
    main()
