const fs=require('node:fs'); const path=require('node:path'); const {DatabaseSync}=require('node:sqlite');
const src=process.argv[2]; const tmp=path.join(process.env.TEMP,'cookie_probe_'+Date.now()+'.sqlite'); fs.copyFileSync(src,tmp);
const db=new DatabaseSync(tmp,{readOnly:true});
const all=db.prepare('select host_key,count(*) n, max(length(encrypted_value)) ml, max(length(value)) vl from cookies group by host_key order by host_key').all();
const re=/aiaa|sciencedirect|elsevier|springer|wiley|tandf|sagepub|ieee|sae\.org|onlinelibrary|acs\.org|nature\.com|iopscience|asm\.org|npu|vpn|edu\.cn|shibboleth|openathens|proquest|ebsco|clarivate|scopus|jstor|cnki|wanfang/i;
for(const r of all) if(re.test(r.host_key)) console.log('MATCH',r.host_key,r.n,r.ml,r.vl);
console.log('total hosts',all.length); console.log('all hosts:', all.map(r=>r.host_key).join(', '));
db.close(); fs.rmSync(tmp,{force:true});