from pathlib import Path
from pypdf import PdfReader
import json,re
root=Path(__file__).resolve().parent
records=[]
for f in sorted(root.rglob('*.pdf')):
 try:
  assert f.read_bytes()[:5]==b'%PDF-'
  doc=PdfReader(f)
  text='\n'.join(p.extract_text() or '' for p in doc.pages)
  out=f.parent.parent/'extracted_text'/f'{f.stem}.txt'
  out.parent.mkdir(exist_ok=True)
  out.write_text(text,encoding='utf-8')
  terms=sorted(set(re.findall(r'.{0,45}(?:appendix|supplementary|supplemental|supporting information).{0,85}',text,re.I)))
  record={'file':str(f.relative_to(root)),'valid':True,'pages':len(doc.pages),'first_page':(doc.pages[0].extract_text() or '')[:900],'appendix_mentions':terms[:10]}
 except Exception as e: record={'file':str(f.relative_to(root)),'valid':False,'error':str(e)}
 records.append(record)
 print(json.dumps(record,ensure_ascii=True))
(root/'pdf_verification.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
