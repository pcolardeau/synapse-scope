const fs=require('fs'),{Tokenizer,Engine,DIM}=require('./site/lm.js');const {L,D,F,H,T}=DIM;
(async()=>{const tk=new Tokenizer(JSON.parse(fs.readFileSync('site/tok.json'))),e=await Engine.create(fs.readFileSync('site/engine.wasm'),[fs.readFileSync('weights.bin')]);
const layers=JSON.parse(fs.readFileSync('site/map-layers.json')),area=layers.flatMap(l=>l.area),choosy=layers.flatMap(l=>l.choosy);
const W=(n,o)=>fs.writeFileSync('ref/fixtures/'+n,JSON.stringify(o,null,1).replace(/\[\s+([^\[\]{}]*?)\s+\]/g,(m,a)=>'['+a.replace(/\s*\n\s*/g,' ')+']'));const r=x=>+x.toPrecision(7);
const cases=["Hello, world!","It's 2024, naïve café  x = f(1);\n\n  ok 🙂","I'll we've they'd DON'T don't","  leading and trailing  ","\n\n\ttabs\tand\nnewlines\r\n","def add(a, b):\n    return a + b","3.14159 x 10^-7","½ ² ٣ 四","你好，世界","Привет мир","Hola 😀🐋 ¿cómo estás?","👩‍👩‍👧 family","<|im_start|>system","a","","e\u0301 vs é","https://example.com/a?b=1&c=2","MixedCASE snake_case kebab-case","\u00a0nbsp\u3000wide","!!!???...---"];
W('tokenizer.json',cases.map(text=>({text,ids:tk.encode(text)})));
const cf=tk.chat('What is 12 plus 30?',true),cn=tk.chat('And 5 more?',false);W('chat_template.json',{first:cf,followup:cn});
const lg=()=>new Float32Array(e.x.memory.buffer,e.x.pLogits(),49152);
const P=["What is the capital of France?","What is 12 plus 30?","I feel nervous about my new job","Write a Python loop that counts to 5"];const fw=[],pick=[];
for(const text of P){e.gain.fill(1);e.pos=0;const {ids}=tk.chat(text,true);ids.forEach((t,i)=>e.forward(t,i==ids.length-1));const n=e.pos;
 const o={text,ids,top10:e.top(10).map(([id,p])=>({id,p:r(p),logit:r(lg()[id])}))};
 o.actL2=[];for(let l=0;l<L;l++){let s=0;for(let i=0;i<F;i++)s+=e.act[l*F+i]**2;o.actL2.push(r(Math.sqrt(s)))}
 o.topNeurons=[...e.act.keys()].sort((a,b)=>Math.abs(e.act[b])-Math.abs(e.act[a])).slice(0,20).map(k=>({layer:k/F|0,neuron:k%F,act:r(e.act[k])}));
 o.headNorm=Array.from(e.head,r);o.attentionToPosition0=Array.from({length:L*H},(_,h)=>r(e.att[h*T]));o.attentionToSelf=Array.from({length:L*H},(_,h)=>r(e.att[h*T+n-1]));
 o.residualL2=[];for(let l=0;l<=L;l++){let s=0;for(let i=0;i<D;i++)s+=e.res[l*D+i]**2;o.residualL2.push(r(Math.sqrt(s)))}
 pick.push({ids,act:Array.from(e.act),res:Array.from(e.res),logits:o.top10.map(x=>[x.id,x.logit])});
 o.lens=[5,10,15,20,25,28,30].map(l=>({layer:l,...(([id,p])=>({id,p:r(p)}))(e.lens(e.res.slice(l*D,(l+1)*D),1)[0])}));fw.push(o)}
W('forward.json',fw);fs.writeFileSync('attr_in.json',JSON.stringify(pick));
const gen=(text,s)=>{for(let i=0;i<area.length;i++)e.gain[i]=s.includes(area[i])&&choosy[i]>127?0:1;e.pos=0;const {ids}=tk.chat(text,true);ids.forEach((t,i)=>e.forward(t,i==ids.length-1));const out=[];while(out.length<60){const t=e.sample(0,out.slice(-40));if(t==2||t==0)break;out.push(t);e.forward(t,true)}return{text,silenced:s,ids:out,reply:new TextDecoder().decode(new Uint8Array(out.flatMap(i=>tk.bytes(i))))}};
W('generate.json',[...P.map(p=>gen(p,[])),gen(P[1],[1]),gen(P[2],[4]),gen(P[3],[0]),gen('Tell me a story about a whale',[5])]);
W('pushes.json',[[28,5],[17,334],[12,85]].map(([l,n])=>({layer:l,neuron:n,toward:e.pushes(l,n,1,8).map(x=>x[0]),away:e.pushes(l,n,-1,8).map(x=>x[0])})));
})()
