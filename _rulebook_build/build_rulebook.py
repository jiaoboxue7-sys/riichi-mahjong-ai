"""Build the editable rulebook from its Markdown source using bundled Python."""
import json
from pathlib import Path
import re

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / '本项目四人日本立直麻将规则规范_v1.md'
OUTPUT = SOURCE.with_suffix('.docx')
text = SOURCE.read_text(encoding='utf-8')
doc = Document()
# The bundled Word base may contain decorative title paragraph borders.
for border in list(doc.styles.element.iter(qn('w:pBdr'))):
    border.getparent().remove(border)
section = doc.sections[0]
section.page_width, section.page_height = Inches(8.5), Inches(11)
section.top_margin = section.bottom_margin = Inches(.75)
section.left_margin = section.right_margin = Inches(.8)
section.header_distance = section.footer_distance = Inches(.3)

for name in ['Normal', 'Title', 'Subtitle', 'Heading 1', 'Heading 2', 'Heading 3']:
    style = doc.styles[name]
    style.font.name = 'Calibri'
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    style.paragraph_format.widow_control = True
normal = doc.styles['Normal']
normal.font.size = Pt(11)
normal.paragraph_format.line_spacing = 1.2
normal.paragraph_format.space_after = Pt(6)
for name, size in [('Title', 23), ('Heading 1', 16), ('Heading 2', 12.5)]:
    style = doc.styles[name]
    style.font.size = Pt(size)
    style.font.bold = True
    style.paragraph_format.space_before = Pt(13 if name != 'Title' else 0)
    style.paragraph_format.space_after = Pt(7)
    style.paragraph_format.keep_with_next = True

header = section.header.paragraphs[0]
header.text = ''
footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
footer.add_run('第 ')
field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE')
footer._p.append(field)
footer.add_run(' 页')
for run in footer.runs:
    run.font.size = Pt(9)


def add_hyperlink(paragraph, url):
    link = OxmlElement('w:hyperlink')
    link.set(qn('r:id'), paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run = OxmlElement('w:r')
    props = OxmlElement('w:rPr')
    color = OxmlElement('w:color'); color.set(qn('w:val'), '15508A'); props.append(color)
    run.append(props)
    node = OxmlElement('w:t'); node.text = url; run.append(node)
    link.append(run); paragraph._p.append(link)


def add_text(paragraph, value):
    parts = re.split(r'(https://[^\s]+)', value)
    for part in parts:
        if part.startswith('https://'):
            add_hyperlink(paragraph, part)
        elif part:
            paragraph.add_run(part)


def table(rows):
    n = len(rows[0])
    t = doc.add_table(rows=0, cols=n)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    if n == 2:
        widths = [2.65, 4.25]
    elif n == 3:
        widths = [1.55, 1.1, 4.25] if '役名' in rows[0][0] else [1.1, 2.65, 3.15]
        if rows[0][0] == '役满': widths = [1.3, 2.65, 2.95]
        if rows[0][0] == '听牌人数': widths = [1.3, 2.8, 2.8]
        if rows[0][0] == '项目': widths = [1.25, 4.45, 1.2]
    elif n == 5:
        widths = [1.0, 2.0, 1.0, 1.45, 1.45]
    else:
        widths = [6.9 / n] * n
    for col, width in zip(t.columns, widths): col.width = Inches(width)
    borders = OxmlElement('w:tblBorders')
    for edge in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
        e = OxmlElement('w:' + edge)
        for key, val in [('val','single'), ('sz','4'), ('color','D9D9D9')]:
            e.set(qn('w:'+key), val)
        borders.append(e)
    t._tbl.tblPr.append(borders)
    for ri, row_data in enumerate(rows):
        row = t.add_row()
        tr_pr = row._tr.get_or_add_trPr()
        # Avoid splitting a single record between pages; tables themselves can span pages.
        tr_pr.append(OxmlElement('w:cantSplit'))
        if ri == 0:
            repeat = OxmlElement('w:tblHeader'); repeat.set(qn('w:val'), 'true'); tr_pr.append(repeat)
        for ci, (cell, value) in enumerate(zip(row.cells, row_data)):
            cell.width = Inches(widths[ci])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement('w:tcMar')
            for edge in ['top','bottom','left','right']:
                m=OxmlElement('w:'+edge); m.set(qn('w:w'),'85'); m.set(qn('w:type'),'dxa'); margins.append(m)
            pr.append(margins)
            if ri == 0:
                shade=OxmlElement('w:shd'); shade.set(qn('w:fill'),'E6EEF6'); pr.append(shade)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.line_spacing = 1.1
            p.paragraph_format.keep_with_next = False
            if (n == 3 and ci == 0 and re.fullmatch(r'[RU]\d+', value)) or (n == 5 and ci >= 2):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run=p.add_run(value)
            run.font.size = Pt(10.5)
            run.bold = ri == 0
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


lines = text.splitlines()
i = 0
chapters = []
while i < len(lines):
    line = lines[i].strip()
    if not line:
        i += 1; continue
    if line.startswith('|'):
        rows=[]
        while i < len(lines) and lines[i].strip().startswith('|'):
            cells=[c.strip() for c in lines[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?', c) for c in cells): rows.append(cells)
            i+=1
        table(rows); continue
    if line.startswith('# '):
        doc.add_paragraph(line[2:], 'Title')
    elif line.startswith('## '):
        title = line[3:]
        doc.add_paragraph(title, 'Heading 1')
        chapters.append(title)
    elif line.startswith('### '):
        doc.add_paragraph(line[4:], 'Heading 2')
    else:
        p=doc.add_paragraph()
        add_text(p,line)
    i+=1

doc.core_properties.title = '本项目四人日本立直麻将规则规范 v1'
doc.core_properties.subject = '天凤四人东南战 食断あり 赤宝牌あり'
doc.core_properties.author = '本项目'
doc.core_properties.keywords = '立直麻将,天凤,规则规范,东南战,食断,赤宝牌'
doc.save(OUTPUT)

# Structural checks verify the deliverable, not a working Mahjong engine.
check=Document(OUTPUT)
all_text='\n'.join([p.text for p in check.paragraphs] + [c.text for t in check.tables for r in t.rows for c in r.cells])
cases=sorted(set(re.findall(r'例 (\d{2})[：:]', text)))
assert cases == [f'{i:02d}' for i in range(1,54)], cases
assert all(f'R{i:02d}' in all_text for i in range(1,33))
assert all(f'U{i}' in all_text for i in range(1,11))
assert len([x for x in chapters if x.startswith('第')]) == 16
for term in ['四暗刻单骑','连风雀头','三家和了','西入','振听','7700','53 个编号示例']:
    assert term in all_text, term
hyperlinks=[r for r in check.part.rels.values() if r.reltype == RT.HYPERLINK]
assert len(hyperlinks)==5
qa={'source_characters':len(text),'chapters':16,'numbered_examples':len(cases),
    'acceptance_specs':32,'unresolved_items':10,'tables':len(check.tables),
    'paragraphs':len(check.paragraphs),'external_hyperlinks':len(hyperlinks),
    'structural_checks':'passed','rules_engine_tests':'not implemented',
    'docx_render':'pending','output':str(OUTPUT)}
(Path(__file__).parent/'validation.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(qa,ensure_ascii=False,indent=2))
