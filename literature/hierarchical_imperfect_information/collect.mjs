import fs from 'node:fs';
import path from 'node:path';
import {spawn} from 'node:child_process';
const root = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/,'$1'));
// The optional literature-downloader is not bundled with this repository.
const configuredCli = process.env.NATURE_DOWNLOADER_CLI;
if (!configuredCli || !fs.existsSync(configuredCli)) {
  throw new Error('Set NATURE_DOWNLOADER_CLI to the path of batch_download.mjs before running this optional collector.');
}
const cli = path.resolve(configuredCli);
const papers = [
 ['01_HDCFR','Hierarchical Deep Counterfactual Regret Minimization','https://arxiv.org/pdf/2305.17327v4','https://arxiv.org/abs/2305.17327'],
 ['02_SC2_2022','On Efficient Reinforcement Learning for Full-length Game of StarCraft II','https://arxiv.org/pdf/2209.11553','https://arxiv.org/abs/2209.11553'],
 ['03_SC2_2019','On Reinforcement Learning for Full-length Game of StarCraft','https://arxiv.org/pdf/1809.09095','https://arxiv.org/abs/1809.09095'],
 ['04_MGG','Learning Diverse Policies in MOBA Games via Macro-Goals','https://proceedings.neurips.cc/paper/2021/file/86dba86754c0ad93997a11fa947d97b2-Paper.pdf','https://papers.nips.cc/paper/2021/hash/86dba86754c0ad93997a11fa947d97b2-Abstract.html'],
 ['05_MOBA_HRL','Hierarchical Reinforcement Learning for Multi-agent MOBA Game','https://arxiv.org/pdf/1901.08004','https://arxiv.org/abs/1901.08004'],
 ['06_RARSMSDou','RARSMSDou: Master the Game of DouDiZhu With Deep Reinforcement Learning Algorithms',null,'https://ieeexplore.ieee.org/document/10217046','10.1109/TETCI.2023.3303251'],
 ['07_Luo_Thesis_EXCERPT','An Improved Hierarchical Deep Reinforcement Learning For Complex Imperfect-Information Card Games','https://eprints.usm.my/64044/1/24%20Pages%20from%20LUO%20QIAN.pdf','https://eprints.usm.my/64044/'],
 ['08_ReBeL','Combining Deep Reinforcement Learning and Search for Imperfect-Information Games','https://papers.nips.cc/paper/2020/file/c61f571dbd2fb949d3fe5ae1608dd48b-Paper.pdf','https://papers.nips.cc/paper_files/paper/2020/hash/c61f571dbd2fb949d3fe5ae1608dd48b-Abstract.html'],
 ['09_DeepNash','Mastering the Game of Stratego with Model-Free Multiagent Reinforcement Learning','https://arxiv.org/pdf/2206.15378','https://arxiv.org/abs/2206.15378'],
 ['10_Bridge','Bridge Bidding via Deep Reinforcement Learning and Belief Monte Carlo Search',null,'https://www.ieee-jas.net/en/article/id/4ec34e08-5e1d-41de-881f-c05a7723bc51','10.1109/JAS.2024.124488'],
 ['11_Suphx','Suphx: Mastering Mahjong with Deep Reinforcement Learning','https://arxiv.org/pdf/2003.13590','https://arxiv.org/abs/2003.13590'],
 ['12_Option_Critic','The Option-Critic Architecture','https://arxiv.org/pdf/1609.05140','https://ojs.aaai.org/index.php/AAAI/article/view/10916'],
 ['13_FeUdal','FeUdal Networks for Hierarchical Reinforcement Learning','https://proceedings.mlr.press/v70/vezhnevets17a/vezhnevets17a.pdf','https://proceedings.mlr.press/v70/vezhnevets17a.html'],
 ['14_Tjong','Tjong: A transformer-based Mahjong AI via hierarchical decision-making and fan backward','https://ietresearch.onlinelibrary.wiley.com/doi/pdfdirect/10.1049/cit2.12298','https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/cit2.12298','10.1049/cit2.12298']
].map(([id,title,pdf,landing,doi])=>({id,title,pdf,landing,doi:doi||'',si_requested:true}));
fs.writeFileSync(path.join(root,'papers.json'),JSON.stringify(papers,null,2));
const requested=process.argv.slice(2);
for (const p of papers.filter(p=>!requested.length||requested.includes(p.id))) {
 const out=path.join(root,p.id);
 fs.mkdirSync(out,{recursive:true});
 const args=[cli,'--title',p.title,'--si','--out',out];
 if(p.pdf) args.push('--pdf-url',p.pdf); else {args.splice(1,2);args.push('--dois',p.doi,'--route','open_access');}
 const started=Date.now();
 const child=spawn(process.execPath,args,{windowsHide:true});let output='';
 child.stdout.on('data',d=>output+=d);child.stderr.on('data',d=>output+=d);
 const timer=setTimeout(()=>child.kill(),150000);
 const code=await new Promise(resolve=>child.on('close',resolve));clearTimeout(timer);
 fs.writeFileSync(path.join(out,'download.log'),output);
 console.log(JSON.stringify({id:p.id,exit:code,seconds:Math.round((Date.now()-started)/1000),result:output.slice(-600)}));
 await new Promise(r=>setTimeout(r,1200));
}
