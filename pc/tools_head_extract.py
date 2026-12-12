import sys,glob,os;sys.path.insert(0,'/tmp/ref/many');sys.path.insert(0,'/tmp/y')
from lib import *
import rend2
OUT='/home/claude/monsterforge-ios/pc/app/assets/heads'
def extract(fn):
    j,acc,world=load(fn);B=bones(j,world)
    hd,nk=B['head'],B['neck']
    Vs=[];Fs=[];Ls=[];off=0;eyeP=[]
    for m in j['meshes']:
        for p in m['primitives']:
            mn=j['materials'][p['material']]['name']
            kind=[k for k,s in ((0,'Face_00_SKIN'),(1,'FaceMouth_00_FACE'),(2,'EyeWhite_00_EYE'),(3,'Body_00_SKIN')) if mn.endswith(s)]
            P=acc(p['attributes']['POSITION']);F=acc(p['indices']).reshape(-1,3).astype(int)
            if mn.endswith('EyeWhite_00_EYE') or mn.endswith('EyeIris_00_EYE'): eyeP.append(P)
            if not kind: continue
            if kind[0]==3:
                k=(P[F][:,:,1]>nk[1]-0.5*(hd[1]-nk[1])).all(1)&(np.linalg.norm(P[F]-hd,axis=2)<0.25).all(1); F=F[k]
            Vs.append(P);Fs.append(F+off);Ls.append(np.full(len(P),kind[0]));off+=len(P)
    V=np.concatenate(Vs);F=np.concatenate(Fs);L=np.concatenate(Ls);E=np.concatenate(eyeP)
    k=(np.linalg.norm(V[F]-hd,axis=2)<0.3).all(1); F=F[k]
    u=np.unique(F);re=-np.ones(len(V),int);re[u]=np.arange(len(u));V=V[u];L=L[u];F=re[F]
    fwd=np.sign(E[:,2].mean()-hd[2]) or 1.0
    V=V*[fwd,1,fwd];E=E*[fwd,1,fwd]
    # (turning by 180 deg keeps the winding)
    le=E[E[:,0]>0].mean(0);re_=E[E[:,0]<=0].mean(0)
    cx=0.5*(le[0]+re_[0]);ey=np.median(E[:,1]);ez=np.percentile(E[:,2],90)
    cen=V[(np.abs(V[:,0]-cx)<0.01)&(L<3)];below=cen[cen[:,1]<ey]
    chin=below[below[:,2]>np.percentile(below[:,2],40)][:,1].min();span=ey-chin
    N=np.stack([(V[:,0]-cx)/span,(V[:,1]-ey)/span,(V[:,2]-ez)/span],1)
    eyes=np.array([(le-[cx,ey,ez])/span,(re_-[cx,ey,ez])/span])
    # nose tip: front-most point of the middle line between the eyes and the chin
    mid=(np.abs(N[:,0])<0.05)&(N[:,1]<-0.2)&(N[:,1]>-0.6)&(L==0)
    nose_y=float(N[mid][np.argmax(N[mid,2]),1])
    # closed lips: the dark slit on the middle line of a front render
    Ff=F[(N[F][:,:,2]>-0.8).all(1)]
    fn_=np.cross(N[Ff[:,1]]-N[Ff[:,0]],N[Ff[:,2]]-N[Ff[:,0]]);Nn=np.zeros_like(N)
    for kk in range(3): np.add.at(Nn,Ff[:,kk],fn_)
    Nn/=np.linalg.norm(Nn,axis=1,keepdims=True)+1e-12
    S=500;sc=500.0;c=np.array([0,-0.6,0])
    im=np.asarray(rend2.render([(N,Nn,np.zeros((len(N),2))+.5,Ff,np.ones((2,2,3))*0.85)],0.0,S,c,sc)[0]).astype(float)
    if im.max()>1.5: im/=255
    col=im[:,S//2-2:S//2+3].mean((1,2)); ys=np.arange(S); yv=c[1]+(S/2-ys-0.5)/sc
    sel=(yv<nose_y-0.12)&(yv>-0.92)
    ref=np.median(col[sel]); dark=sel&(col<ref-0.05)
    mouth_y=None
    idx=np.where(dark)[0]
    if len(idx):
        runs=np.split(idx,np.where(np.diff(idx)>1)[0]+1)
        r0=min(runs,key=lambda r:r[0])          # the first dark run under the nose (top of the image = highest)
        if len(r0)>=3: mouth_y=float(yv[r0].mean())
    mpart=N[(L==1)&(np.abs(N[:,0])<0.15)]
    mouth_c=float(np.median(mpart[:,1])) if len(mpart) else np.nan
    print('   slit',mouth_y,'mouth part centre',round(mouth_c,3))
    if mouth_y is None or abs(mouth_y-mouth_c)>0.08: mouth_y=mouth_c
    wt=np.abs(N[(N[:,1]>0.5)&(N[:,1]<0.7),0]).max()
    ear=(np.abs(N[:,0])>0.97*wt)&(N[:,1]>-0.65)&(N[:,1]<0.4)
    widths=[]
    for f in (0.4,0.55,0.7,0.85):
        b=(np.abs(N[:,1]+f)<0.03)&~ear&(N[:,2]>-0.9)
        widths.append(float(np.ptp(N[b,0])) if b.sum()>3 else np.nan)
    name=os.path.basename(fn)[:-4]
    np.savez(f'{OUT}/{name}.npz',V=N.astype(np.float32),F=F.astype(np.int32),eyes=eyes.astype(np.float32),ear=ear,
             nose_y=nose_y,mouth_y=mouth_y,widths=np.array(widths),span_m=span)
    print(f'{name:28s} span {span:.3f} eyeX {eyes[0,0]:.3f} nose {nose_y:.3f} mouth {mouth_y:.3f} widths',np.round(widths,2),'verts',len(N),'ears',ear.sum())
for fn in sorted(glob.glob('/tmp/tm/*.vrm')):
    try: extract(fn)
    except Exception as e: import traceback;traceback.print_exc()
