import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root=path.dirname(fileURLToPath(import.meta.url));
const papers=JSON.parse(fs.readFileSync(path.join(root,'papers.json')));
const ids=process.argv.slice(2);
const decode=s=>s.replace(/&amp;/g,'&').replace(/&#39;/g,"'").replace(/&quot;/g,'"');
for(const p of papers.filter(p=>!ids.length||ids.includes(p.id))){
 fs.mkdirSync(path.join(root,p.id),{recursive:true});
 let result={id:p.id,url:p.landing};
 try{
 const r=await fetch(p.landing,{signal:AbortSignal.timeout(35000)}); const html=await r.text();
 const dir=path.join(root,p.id,'Metadata');fs.mkdirSync(dir,{recursive:true});
 fs.writeFileSync(path.join(dir,'landing.html'),html);
 const links=[];
 for(const m of html.matchAll(/<a\b([^>]*?)href\s*=\s*["']([^"']+)["']([^>]*)>([\s\S]*?)<\/a>/gi)){
 const label=m[4].replace(/<[^>]*>/g,' ').replace(/\s+/g,' ').trim();
 if(/suppl|supporting|\.pdf|download|appendix|additional|attachment/i.test(m[2]+' '+label)){
 try{links.push({url:new URL(decode(m[2]),r.url).href,label:label.slice(0,150)});}catch{}
 }
 }
 const metas=[...html.matchAll(/<meta[^>]+(?:citation_pdf_url|dc\.identifier|citation_doi)[^>]*>/gi)].map(m=>m[0]);
 result={...result,status:r.status,final:r.url,links,metas};
 }catch(e){result.error=e.message;}
 fs.writeFileSync(path.join(root,p.id,'source_inspection.json'),JSON.stringify(result,null,2));
 console.log(JSON.stringify(result));await new Promise(r=>setTimeout(r,1000));
}
