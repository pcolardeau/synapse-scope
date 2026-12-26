const fs=require('fs'),{Tokenizer,Engine,DIM}=require('./site/lm.js'),P=require('./probes.js');
(async()=>{const tk=new Tokenizer(JSON.parse(fs.readFileSync('tok.json')));const e=await Engine.create(fs.readFileSync('site/engine.wasm'),[fs.readFileSync('weights.bin')]);
const N=30*1536,which=+process.argv[2],meta=[],rows=[],heads=[];let s=7;const rnd=()=>(s=(s*16807)%2147483647)/2147483647;let j=0;
for(const [t,qs] of Object.entries(P))for(let i=0;i<qs.length;i++,j++){if(j%2!=which)continue;e.pos=0;const c=tk.chat(qs[i],true);const A=new Float32Array(N),S=new Float32Array(N),hh=new Float32Array(270);let n=0,o=[];
 const acc=()=>{n++;for(let k=0;k<N;k++){const a=Math.abs(e.act[k]);A[k]+=a;S[k]+=a*a}for(let k=0;k<270;k++)hh[k]+=e.head[k]};
 c.ids.forEach((id,q)=>{e.forward(id,q==c.ids.length-1);if(c.role[q])acc()});
 for(let q=0;q<110;q++){const id=e.sample(.7,o.slice(-40),rnd);if(id==2)break;o.push(id);e.forward(id,true);acc()}
 meta.push({t,i,n,text:o.map(x=>tk.text(x)).join('').slice(0,120)});rows.push(A,S);heads.push(hh);}
fs.writeFileSync(`p${which}.bin`,Buffer.concat(rows.map(r=>Buffer.from(r.buffer))));fs.writeFileSync(`h${which}.bin`,Buffer.concat(heads.map(r=>Buffer.from(r.buffer))));fs.writeFileSync(`p${which}.json`,JSON.stringify(meta,0,1));
})()
