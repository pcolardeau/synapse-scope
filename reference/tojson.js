const fs=require('fs'),N=46080,NH=270,L=30,F=1536;const mb=fs.readFileSync('site/map.bin'),b=mb.buffer.slice(mb.byteOffset,mb.byteOffset+mb.length);
const rms=new Float32Array(b,0,N),hr=new Float32Array(b,N*4,NH),area=new Uint8Array(b,(N+NH)*4,N),sel=new Uint8Array(b,(N+NH)*4+N,N),cut=(a,l,n)=>Array.from(a.slice(l*n,(l+1)*n));
fs.writeFileSync('site/map-layers.json','[\n'+Array.from({length:L},(_,l)=>JSON.stringify({layer:l+1,area:cut(area,l,F),choosy:cut(sel,l,F),usual:cut(rms,l,F).map(x=>+x.toPrecision(4)),headUsual:cut(hr,l,9).map(x=>+x.toPrecision(4))})).join(',\n')+'\n]');
const d=JSON.parse(fs.readFileSync('site/demo.json')),bin=fs.readFileSync('site/demo.bin');let o=0;const take=(n,s)=>{const r=Array.from(s?new Int8Array(bin.buffer,bin.byteOffset+o,n):bin.subarray(o,o+n));o+=n;return r};
for(const f of d){f.act=take(N,1);f.head=take(NH);f.att=take(NH*(f.pos+1))}fs.writeFileSync('site/demo.json','[\n'+d.map(x=>JSON.stringify(x)).join(',\n')+'\n]');
