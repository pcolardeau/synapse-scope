import numpy as np,json
d=np.load('m.npz');z=d['z'];tr=d['tr'];t=d['t'];ar=np.where(d['sel']>1,d['best'],6).astype(np.uint8)
sel=np.clip(d['sel']/4*255,0,255).astype(np.uint8)
open('site/map.bin','wb').write(d['rms'].astype('<f4').tobytes()+d['hr'].astype('<f4').tobytes()+ar.tobytes()+sel.tobytes())
base=[round(float(z[tr][:,ar==a].mean()),4) for a in range(7)]
json.dump({'base':base,'note':'To build the areas, 60 chats on six topics were run through the model and each neuron was filed under the topic it responded to most. In 24 further chats, the matching area lit up most every time. About half the neurons showed no clear favorite and sit in the General core.'},open('site/map.json','w'))
b=open('weights.bin','rb').read();s=len(b)//4+1
for i in range(4):open(f'site/weights-{i}.bin','wb').write(b[i*s:(i+1)*s])
print(base,np.bincount(ar))
