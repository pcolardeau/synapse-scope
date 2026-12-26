import numpy as np,json
A=['Code','Numbers','Body and nature','Places','Feelings','Stories'];N=46080
M=[];R=[];Hh=[]
for w in (0,1):
  m=json.load(open(f'p{w}.json'));M+=m;R.append(np.fromfile(f'p{w}.bin',np.float32).reshape(len(m),2,N));Hh.append(np.fromfile(f'h{w}.bin',np.float32).reshape(len(m),270))
R=np.concatenate(R);Hh=np.concatenate(Hh);n=np.array([m['n'] for m in M])[:,None];t=np.array([A.index(m['t']) for m in M]);tr=np.array([m['i']<10 for m in M])
for a in A: print(a,[m['text'][:60] for m in M if m['t']==a and m['i'] in(1,11)])
rms=np.sqrt(R[tr,1].sum(0)/n[tr].sum()).clip(1e-4);z=R[:,0]/n/rms;hr=(Hh[tr].sum(0)/n[tr].sum())
mu=np.stack([z[tr&(t==a)].mean(0) for a in range(6)]);sd=np.sqrt(np.stack([z[tr&(t==a)].var(0,ddof=1) for a in range(6)]).mean(0))+.02
best=mu.argmax(0);oth=(mu.sum(0)-mu.max(0))/5;sel=(mu.max(0)-oth)/sd
print('sel pct',np.percentile(sel,[5,25,50,75,95]))
for th in(1,1.5,2,2.5):
  ar=np.where(sel>th,best,6);lev=np.stack([z[:,ar==a].mean(1) for a in range(7)],1);b=lev[tr].mean(0);rel=lev/b
  print(th,np.bincount(ar,minlength=7),'heldout acc',(rel[~tr][:,:6].argmax(1)==t[~tr]).mean(),'\n',np.round(np.stack([rel[(~tr)&(t==a)].mean(0) for a in range(6)]),2))
np.savez('m.npz',best=best,sel=sel,rms=rms,hr=hr,z=z,t=t,tr=tr)
print('early/late counts by area',[[int(((np.where(sel>1.5,best,6).reshape(30,-1)[l])==a).sum()) for a in range(7)] for l in(0,5,10,15,20,25,29)])
