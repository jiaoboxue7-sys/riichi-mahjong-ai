import json
from pathlib import Path
import pypdfium2 as pdfium
from pypdf import PdfReader
from PIL import Image, ImageDraw

root=Path(__file__).parent
pdf_path=root/'rulebook_preview.pdf'
pdf=pdfium.PdfDocument(pdf_path)
render=root/'render'
render.mkdir(exist_ok=True)
images=[]
for i in range(len(pdf)):
    page=pdf[i]
    image=page.render(scale=1.5).to_pil().convert('RGB')
    image.save(render/f'page-{i+1}.png')
    images.append(image)
    page.close()
for start in range(0,len(images),4):
    sheet=Image.new('RGB',(1224,1624),'#d9d9d9')
    draw=ImageDraw.Draw(sheet)
    for j,img in enumerate(images[start:start+4]):
        thumb=img.resize((612,792))
        x,y=(j%2)*612,(j//2)*812
        sheet.paste(thumb,(x,y+20))
        draw.text((x+10,y+3),f'Page {start+j+1}',fill='black')
    sheet.save(render/f'contact-{start//4+1}.png')
reader=PdfReader(pdf_path)
page_texts=[p.extract_text() or '' for p in reader.pages]
assert all(len(t)>100 for t in page_texts), [len(t) for t in page_texts]
body='\n'.join(page_texts)
assert '\ufffd' not in body
for term in ['四暗刻单骑','第十六章','R32','U10','天凤']:
    assert term in body, term
qa=json.loads((root/'validation.json').read_text(encoding='utf-8'))
qa.update({'docx_render':'native Word PDF export succeeded; canonical LibreOffice unavailable',
           'pdf_pages':len(reader.pages),'page_text_lengths':[len(t) for t in page_texts],
           'visual_inspection':'pending'})
(root/'validation.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'pages':len(images),'page_text_lengths':qa['page_text_lengths']},indent=2))
