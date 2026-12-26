// SmolLM2-135M inference with every MLP neuron, attention weight and residual exposed.
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef __wasm__
#include <wasm_simd128.h>
#define EX(n) __attribute__((export_name(#n)))
#else
#define EX(n)
#endif
enum{L=30,D=576,F=1536,H=9,K=3,HD=64,V=49152,T=512,TOPN=10};
typedef struct{const float*an,*fn;const uint8_t*q,*k,*v,*o,*g,*u,*d;}Lay;
static Lay lay[L]; static const uint8_t*emb; static const float*onorm;
static float kc[L][T][K*HD],vc[L][T][K*HD],cs[T][HD/2],sn[T][HD/2];
static float act[L][F],att[L][H][T],res[L+1][D],hn[L][H],gain[L][F],logits[V],colv[D];
static int topi[64];static float topp[64];
static int8_t qx[F];static float qs[F/32];static int qsum[F/32];
static float hf[65536];
static float half(uint16_t h){int s=h>>15,e=(h>>10)&31,m=h&1023;float f=e?ldexpf(1+m/1024.f,e-15):ldexpf(m/1024.f,-14);return s?-f:f;}
static void quant(const float*x,int n){for(int b=0;b<n/32;b++){float mx=0;for(int i=0;i<32;i++){float a=fabsf(x[b*32+i]);if(a>mx)mx=a;}
  float s=mx/127.f,is=mx>0?127.f/mx:0;qs[b]=s;int t=0;for(int i=0;i<32;i++){int q=(int)lrintf(x[b*32+i]*is);qx[b*32+i]=q;t+=q;}qsum[b]=t;}}
// Q4_1 blocks: f16 scale, f16 minimum, 32 nibbles
static void mul4(float*y,const uint8_t*w,int rows,int n){for(int r=0;r<rows;r++){float s=0;for(int b=0;b<n/32;b++,w+=20){uint16_t hd,hm;memcpy(&hd,w,2);memcpy(&hm,w+2,2);float d=hf[hd],m=hf[hm];const uint8_t*p=w+4;const int8_t*q=qx+b*32;int t;
#ifdef __wasm__
  v128_t c=wasm_v128_load(p),lo=wasm_v128_and(c,wasm_i8x16_splat(15)),hi=wasm_u8x16_shr(c,4),a=wasm_v128_load(q),e=wasm_v128_load(q+16);
  v128_t z=wasm_i32x4_add(wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(lo),wasm_i16x8_extend_low_i8x16(a)),wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(lo),wasm_i16x8_extend_high_i8x16(a))),
   wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(hi),wasm_i16x8_extend_low_i8x16(e)),wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(hi),wasm_i16x8_extend_high_i8x16(e))));
  t=wasm_i32x4_extract_lane(z,0)+wasm_i32x4_extract_lane(z,1)+wasm_i32x4_extract_lane(z,2)+wasm_i32x4_extract_lane(z,3);
#else
  t=0;for(int i=0;i<16;i++)t+=(p[i]&15)*q[i]+(p[i]>>4)*q[i+16];
#endif
  s+=qs[b]*(d*t+m*qsum[b]);}y[r]=s;}}
static void mul8(float*y,const uint8_t*w,int rows,int n){for(int r=0;r<rows;r++){float s=0;for(int b=0;b<n/32;b++,w+=34){uint16_t h;memcpy(&h,w,2);const int8_t*p=(const int8_t*)w+2,*q=qx+b*32;int t;
#ifdef __wasm__
  v128_t a=wasm_v128_load(p),e=wasm_v128_load(p+16),f=wasm_v128_load(q),g=wasm_v128_load(q+16);
  v128_t z=wasm_i32x4_add(wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(a),wasm_i16x8_extend_low_i8x16(f)),wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(a),wasm_i16x8_extend_high_i8x16(f))),
   wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(e),wasm_i16x8_extend_low_i8x16(g)),wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(e),wasm_i16x8_extend_high_i8x16(g))));
  t=wasm_i32x4_extract_lane(z,0)+wasm_i32x4_extract_lane(z,1)+wasm_i32x4_extract_lane(z,2)+wasm_i32x4_extract_lane(z,3);
#else
  t=0;for(int i=0;i<32;i++)t+=p[i]*q[i];
#endif
  s+=qs[b]*t*hf[h];}y[r]=s;}}
static void rms(float*o,const float*x,const float*w){float s=0;for(int i=0;i<D;i++)s+=x[i]*x[i];s=1/sqrtf(s/D+1e-5f);for(int i=0;i<D;i++)o[i]=x[i]*s*w[i];}
static void rope(float*x,int n,int p){for(int h=0;h<n;h++,x+=HD)for(int i=0;i<HD/2;i++){float a=x[2*i],b=x[2*i+1];x[2*i]=a*cs[p][i]-b*sn[p][i];x[2*i+1]=a*sn[p][i]+b*cs[p][i];}}
EX(weights) uint8_t*weights(int n){return malloc(n);}
EX(setup) int setup(const uint8_t*W,int WS){for(int i=0;i<65536;i++)hf[i]=half(i);const uint8_t*p=W;onorm=(const float*)p;p+=D*4;
  for(int l=0;l<L;l++){lay[l].an=(const float*)p;p+=D*4;lay[l].fn=(const float*)p;p+=D*4;}
#define Q4(f,r,c) lay[l].f=p;p+=(size_t)(r)*(c)/32*20;
  for(int l=0;l<L;l++){Q4(q,D,D)Q4(k,K*HD,D)Q4(v,K*HD,D)Q4(o,D,D)Q4(g,F,D)Q4(u,F,D)Q4(d,D,F)}
  emb=p;p+=(size_t)V*D/32*34;
  for(int t=0;t<T;t++)for(int i=0;i<HD/2;i++){float f=t*powf(100000.f,-2.f*i/HD);cs[t][i]=cosf(f);sn[t][i]=sinf(f);}
  for(int l=0;l<L;l++)for(int i=0;i<F;i++)gain[l][i]=1;
  return (p-W)==WS;}
static void top(int k){float mx=-1e9;for(int i=0;i<V;i++)if(logits[i]>mx)mx=logits[i];double s=0;for(int i=0;i<V;i++)s+=expf(logits[i]-mx);
  for(int j=0;j<k;j++){topi[j]=-1;topp[j]=-1e9;}
  for(int i=0;i<V;i++)if(logits[i]>topp[k-1]){int j=k-1;while(j>0&&topp[j-1]<logits[i]){topp[j]=topp[j-1];topi[j]=topi[j-1];j--;}topp[j]=logits[i];topi[j]=i;}
  for(int j=0;j<k;j++)topp[j]=expf(topp[j]-mx)/s;}
// project any residual (L rows after layer l-1) through the model's own output head
EX(lens) void lens(const float*x,int k){float t[D];rms(t,x,onorm);quant(t,D);mul8(logits,emb,V,D);top(k);}
EX(forward) void forward(int tok,int pos,int want){float*x=res[0],t[D],q[D],z[D],y[F],g[F];
  const uint8_t*e=emb+(size_t)tok*D/32*34;for(int b=0;b<D/32;b++,e+=34){uint16_t h;memcpy(&h,e,2);float s=hf[h];for(int i=0;i<32;i++)x[b*32+i]=s*((int8_t*)e)[2+i];}
  for(int l=0;l<L;l++){Lay*a=&lay[l];float*n=res[l+1];
    rms(t,x,a->an);quant(t,D);mul4(q,a->q,D,D);mul4(kc[l][pos],a->k,K*HD,D);mul4(vc[l][pos],a->v,K*HD,D);rope(q,H,pos);rope(kc[l][pos],K,pos);
    for(int h=0;h<H;h++){float*w=att[l][h],*qq=q+h*HD;int kv=h/(H/K)*HD;float mx=-1e9,s=0;
      for(int p=0;p<=pos;p++){float*kk=kc[l][p]+kv,d=0;for(int i=0;i<HD;i++)d+=qq[i]*kk[i];d*=.125f;w[p]=d;if(d>mx)mx=d;}
      for(int p=0;p<=pos;p++){w[p]=expf(w[p]-mx);s+=w[p];}
      float*zz=z+h*HD;memset(zz,0,HD*4);for(int p=0;p<=pos;p++){w[p]/=s;float*vv=vc[l][p]+kv,c=w[p];for(int i=0;i<HD;i++)zz[i]+=c*vv[i];}
      float m=0;for(int i=0;i<HD;i++)m+=zz[i]*zz[i];hn[l][h]=sqrtf(m);}
    quant(z,D);mul4(t,a->o,D,D);for(int i=0;i<D;i++)n[i]=x[i]+t[i];
    rms(t,n,a->fn);quant(t,D);mul4(g,a->g,F,D);mul4(y,a->u,F,D);
    for(int i=0;i<F;i++){y[i]*=g[i]/(1+expf(-g[i]))*gain[l][i];act[l][i]=y[i];}
    quant(y,F);mul4(t,a->d,D,F);for(int i=0;i<D;i++)n[i]+=t[i];x=n;}
  if(want)lens(x,64);}
// tokens a neuron pushes toward (sign=1) or away from (sign=-1)
EX(pushes) void pushes(int l,int n,float sign,int k){for(int r=0;r<D;r++){const uint8_t*w=lay[l].d+((size_t)r*F+n)/32*20;uint16_t hd,hm;memcpy(&hd,w,2);memcpy(&hm,w+2,2);float d=hf[hd],m=hf[hm];int i=n%32;int c=i<16?w[4+i]&15:w[4+i-16]>>4;colv[r]=(d*c+m)*sign*onorm[r];}
  quant(colv,D);mul8(logits,emb,V,D);top(k);}
#define P(n,v) EX(n) void*n(void){return v;}
P(pAct,act)P(pAtt,att)P(pRes,res)P(pHead,hn)P(pGain,gain)P(pLogits,logits)P(pTopI,topi)P(pTopP,topp)
