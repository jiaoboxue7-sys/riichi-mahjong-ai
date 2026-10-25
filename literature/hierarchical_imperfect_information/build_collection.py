from pathlib import Path
from pypdf import PdfReader
import json, zipfile, csv, hashlib, html, re
root=Path(__file__).resolve().parent
papers=json.loads((root/'papers.json').read_text(encoding='utf-8'))
years=[2023,2022,2019,2021,2019,2024,2025,2020,2022,2024,2020,2017,2017,2024]
embedded={'01_HDCFR':'理论证明附录已包含在59页PDF中；下载版本v4（2026-09-14）', '02_SC2_2022':'附录A-F已包含在48页PDF中', '03_SC2_2019':'附录已包含在25页arXiv版本中', '09_DeepNash':'58页arXiv版本包含Supplementary Materials', '11_Suphx':'附录A-C已包含在28页PDF中', '12_Option_Critic':'Appendix已包含在9页PDF中'}
zpath=root/'13_FeUdal/SupportingInformation/FeUdal_Supplementary.zip'
if zpath.exists():
 with zipfile.ZipFile(zpath) as z:
  assert z.testzip() is None
  dest=(zpath.parent/'FeUdal_Supplementary').resolve();dest.mkdir(exist_ok=True)
  for info in z.infolist():
   target=(dest/info.filename).resolve()
   if target!=dest and dest not in target.parents: raise ValueError('Unsafe ZIP path')
   if not info.is_dir():
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(z.read(info))
records=[];ris=[]
for p,year in zip(papers,years):
 folder=root/p['id']; files=[]
 for f in sorted(folder.rglob('*')):
  if not f.is_file() or f.suffix.lower() not in {'.pdf','.zip','.mp4'}: continue
  entry={'file':str(f.relative_to(root)),'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
  if f.suffix.lower()=='.pdf':
   assert f.read_bytes()[:5]==b'%PDF-'
   reader=PdfReader(f);entry['pages']=len(reader.pages)
   text='\n'.join(page.extract_text() or '' for page in reader.pages)
   out=folder/'extracted_text'/f'{f.stem}.txt';out.parent.mkdir(exist_ok=True);out.write_text(text,encoding='utf-8')
   entry['readable']=bool(text.strip());entry['first_page_text']=(reader.pages[0].extract_text() or '')[:250]
  files.append(entry)
 main=[f for f in files if '\\PDFs\\' in '\\'+f['file'] or '/PDFs/' in '/'+f['file']]
 supp=[f for f in files if 'SupportingInformation' in f['file']]
 status='open_access_downloaded' if main else 'not_downloaded'
 note=''
 if p['id']=='07_Luo_Thesis_EXCERPT':status='excerpt_only';note='机构库文件名为24 Pages，实际PDF共41页：前置页和正文第1-24页；不是完整博士论文，后续方法、实验与附录未包含。'
 if p['id']=='06_RARSMSDou':note='公开全文未找到；IEEE页面显示验证要求；未配置IEEE全文API或学校访问路径。SI尚未核实。'
 if p['id']=='10_Bridge':note='官方站点出现ERR_CERT_DATE_INVALID，未绕过证书警告；未取得PDF。SI尚未核实。'
 if p['id']=='14_Tjong':note='官方HTML全文可在Edge阅读，未保存完整HTML；PDF请求返回403；浏览器下载也超时。机构库只提供元数据。官方HTML未显示独立SI。'
 si_status='downloaded' if supp else 'embedded_in_main_pdf' if p['id'] in embedded else 'not_found_on_checked_landing' if main and status!='excerpt_only' else 'unverified'
 inspection=folder/'source_inspection.json'
 si={'requested':True,'status':si_status,'note':embedded.get(p['id'],''),'files':[f['file'] for f in supp]}
 record={**p,'year':year,'status':status,'note':note,'main_files':[f['file'] for f in main],'si':si,'files':files}
 records.append(record)
 # Minimal, honest import record. Authors are omitted rather than guessed.
 item=['TY  - THES' if 'Thesis' in p['id'] else 'TY  - JOUR',f'TI  - {p["title"]}',f'PY  - {year}',f'UR  - {p["landing"]}']
 if p['doi']:item.append(f'DO  - {p["doi"]}')
 if note:item.append('N1  - '+note)
 item+=['ER  - ',''];ris.extend(item)
manifest={'download_date':'2026-10-21','skill':'nature-downloader','si_requested':True,'total_papers':14,'full_papers':sum(p['status']=='open_access_downloaded' for p in records),'excerpts':sum(p['status']=='excerpt_only' for p in records),'missing':sum(p['status']=='not_downloaded' for p in records),'papers':records}
(root/'collection_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'references.ris').write_text('\n'.join(ris),encoding='utf-8')
with (root/'collection_manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['编号','论文','年份','正文状态','页数','补充材料状态','来源','备注'])
 for p in records:
  w.writerow([p['id'],p['title'],p['year'],p['status'],','.join(str(x.get('pages','')) for x in p['files'] if x['file'] in p['main_files']),p['si']['status'],p['landing'],p['note'] or p['si']['note']])
lines=['# 不完全信息长时程博弈与分层强化学习文献集','', '收集日期：2026-10-21。已通过 nature-downloader 收集，用户已确认包含补充材料。','',f'共14项：{manifest["full_papers"]}篇完整论文PDF，1项博士论文节选，{manifest["missing"]}篇下载未成功。','', '## 阅读与文件说明','', '- 每篇一个编号文件夹；PDFs放正文，SupportingInformation放独立补充材料。','- extracted_text为PDF文本提取，便于后续检索与阅读。','- 附录已在正文PDF中的，清单标为embedded_in_main_pdf，不重复拆分。','- FeUdal补充ZIP已校验并解包，包含补充PDF及8个视频。','- references.ris是最小导入记录，仅含已知题名、年份、链接和已核实DOI；未猜测完整作者名单。','- collection_manifest.json / csv保存文件状态、来源、页数和校验摘要；不是所有条目都已取得全文。','', '## 论文清单','']
rows=[]
for p in records:
 label={'open_access_downloaded':'已下载全文','excerpt_only':'仅公开节选','not_downloaded':'未下载'}[p['status']]
 lines.extend([f'### {p["id"]} · {p["title"]}',f'- 状态：{label}',f'- 来源：{p["landing"]}'])
 for file in p['files']:
  if file['file'] in p['main_files'] or file['file'].endswith('.zip') or ('SupportingInformation' in file['file'] and file['file'].endswith('.pdf')):
   lines.append(f'- 文件：[{Path(file["file"]).name}]({(root/file["file"]).as_posix()})'+(f'，{file["pages"]}页' if 'pages'in file else ''))
 lines.extend([f'- 补充材料：{p["si"]["status"]}；{p["si"]["note"]}',f'- 备注：{p["note"]}' if p['note'] else '', ''])
 links='<br>'.join(f'<a href="{html.escape(f["file"].replace(chr(92),"/"))}">{html.escape(Path(f["file"]).name)}</a>'+ (f' ({f["pages"]}页)' if 'pages'in f else '') for f in p['files'] if f['file'] in p['main_files'] or f['file'].endswith('.zip') or ('SupportingInformation'in f['file'] and f['file'].endswith('.pdf')))
 rows.append(f'<tr><td>{p["id"]}</td><td><a href="{html.escape(p["landing"])}">{html.escape(p["title"])}</a></td><td>{label}</td><td>{links}</td><td>{html.escape(p["note"] or p["si"]["note"] or p["si"]["status"])}</td></tr>')
(root/'README.md').write_text('\n'.join(lines),encoding='utf-8')
(root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>分层强化学习文献集</title><style>body{font:15px/1.6 system-ui;max-width:1500px;margin:30px auto;padding:20px;background:#f7f9fb}table{border-collapse:collapse;background:white;width:100%}td,th{border:1px solid #dce2ea;padding:12px;text-align:left;vertical-align:top}a{color:#1459ac}h1{font-size:27px}</style><h1>不完全信息长时程博弈与分层强化学习文献集</h1><p>2026-10-21 · 14项文献 · 10篇全文PDF + 1项博士论文节选 + 3篇未下载。正文内附录保留；独立补充材料见下表。</p><table><tr><th>编号</th><th>论文与来源</th><th>状态</th><th>本地文件</th><th>说明</th></tr>'+''.join(rows)+'</table>',encoding='utf-8')
print(json.dumps({k:v for k,v in manifest.items() if k!='papers'},ensure_ascii=False))
