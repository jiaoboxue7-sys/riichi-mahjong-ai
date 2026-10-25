import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';
const root=path.dirname(fileURLToPath(import.meta.url));
const jobs=JSON.parse(fs.readFileSync(path.join(root,process.argv[2]||'assets.json')));
for(const j of jobs){
 const record={...j,downloaded_at:new Date().toISOString()};
 try{
 const r=await fetch(j.url,{signal:AbortSignal.timeout(45000)});
 const data=Buffer.from(await r.arrayBuffer());
 record.http_status=r.status;record.mime=r.headers.get('content-type');
 if(!r.ok)throw new Error('HTTP '+r.status);
 if(j.file.endsWith('.pdf')&&!data.subarray(0,5).equals(Buffer.from('%PDF-')))throw new Error('Not PDF');
 const target=path.join(root,j.id,j.file);fs.mkdirSync(path.dirname(target),{recursive:true});
 fs.writeFileSync(target,data);record.bytes=data.length;record.sha256=crypto.createHash('sha256').update(data).digest('hex');record.status='downloaded';
 }catch(e){record.status='failed';record.error=e.message;}
 fs.appendFileSync(path.join(root,'asset_downloads.jsonl'),JSON.stringify(record)+'\n');
 console.log(JSON.stringify(record));await new Promise(r=>setTimeout(r,1200));
}
