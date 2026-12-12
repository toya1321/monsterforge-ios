import sys,glob,os;sys.path.insert(0,'/tmp/ref/many');sys.path.insert(0,'/tmp/y')
from lib import *
import rend2
OUT='/home/claude/monsterforge-ios/pc/app/assets/heads'
def extract(fn):
    j,acc,world=load(fn);B=bones(j,world)
    hd,nk=B['head'],B['neck']
    Vs=[];Fs=[];Ls=[];off=0;eyeP=[];TX=[]
    import struct,io
    from PIL import Image
    b_=open(fn,'rb').read();n_=struct.unpack('<I',b_[12:16])[0];BIN=b_[20+n_+8:]
    def img(mi):
        mt=j['materials'][mi];t=(mt.get('pbrMetallicRoughness') or {}).get('baseColorTexture')
        if not t: return None
        src=j['textures'][t['index']]['source'];bv=j['bufferViews'][j['images'][src]['bufferView']]
        o=bv.get('byteOffset',0);return np.asarray(Image.open(io.BytesIO(BIN[o:o+bv['byteLength']])).convert('RGB')).astype(float)/255
    for m in j['meshes']:
        for p in m['primitives']:
            mn=j['materials'][p['material']]['name']
            kind=[k for k,s in ((0,'Face_00_SKIN'),(1,'FaceMouth_00_FACE'),(2,'EyeWhite_00_EYE'),(3,'Body_00_SKIN')) if mn.endswith(s)]
            P=acc(p['attributes']['POSITION']);F=acc(p['indices']).reshape(-1,3).astype(int)
            if mn.endswith('EyeWhite_00_EYE') or mn.endswith('EyeIris_00_EYE'): eyeP.append(P)
            if mn.endswith('Face_00_SKIN') or mn.endswith('FaceMouth_00_FACE'):
                TX.append((P.copy(),F.copy(),acc(p['attributes']['TEXCOORD_0']),img(p['material'])))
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
    # closed lips: the drawn mouth line of the model's own face texture, on a front render of the face
    S=600;sc=600.0;c=np.array([0,-0.6,0]);prims=[]
    for P_,F_,UV_,IM_ in TX:
        if IM_ is None: continue
        Q=np.stack([(P_[:,0]*fwd-cx)/span,(P_[:,1]-ey)/span,(P_[:,2]*fwd-ez)/span],1)
        F2=F_ if True else F_
        fn_=np.cross(Q[F2[:,1]]-Q[F2[:,0]],Q[F2[:,2]]-Q[F2[:,0]]);Nn=np.zeros_like(Q)
        for kk in range(3): np.add.at(Nn,F2[:,kk],fn_)
        Nn/=np.linalg.norm(Nn,axis=1,keepdims=True)+1e-12
        if (Nn[:,2]>0).mean()<0.5: Nn=-Nn
        prims.append((Q,Nn,UV_,F2,IM_))
    im=np.asarray(rend2.render(prims,0.0,S,c,sc)[0]).astype(float)
    if im.max()>1.5: im/=255
    Image.fromarray((np.clip(im,0,1)*255).astype(np.uint8)).save(f'/tmp/tm/tex_{os.path.basename(fn)[:-4]}.png')
    lum=im[:,S//2-3:S//2+4].mean(1).mean(1); ys=np.arange(S); yv=c[1]+(S/2-ys-0.5)/sc
    sel=(yv<nose_y-0.12)&(yv>-0.95)
    k_=np.where(sel)[0][np.argmin(lum[sel])]
    mouth_y=float(yv[k_])
    # where the geometry itself makes the line (a crease between the lips, a slit), that is the place: there
    # the shading draws a line whatever is painted
    Ff=F[(N[F][:,:,2]>-0.8).all(1)]
    fn_=np.cross(N[Ff[:,1]]-N[Ff[:,0]],N[Ff[:,2]]-N[Ff[:,0]]);Nn=np.zeros_like(N)
    for kk in range(3): np.add.at(Nn,Ff[:,kk],fn_)
    Nn/=np.linalg.norm(Nn,axis=1,keepdims=True)+1e-12
    if (Nn[:,2]>0).mean()<0.5: Nn=-Nn
    gls=[]
    for yaw in (0.0,0.5,-0.5):
        gm=np.asarray(rend2.render([(N,Nn,np.zeros((len(N),2))+.5,Ff,np.ones((2,2,3))*0.85)],yaw,S,c,sc)[0]).astype(float)
        if gm.max()>1.5: gm/=255
        g2=gm.mean(2)
        # the darkest of each row's middle part (a crease shows as a dark line across)
        gls.append(np.median(g2[:,S//2-int(0.25*sc):S//2+int(0.25*sc)],1))
    gl=np.min(gls,0)
    near=sel&(np.abs(yv-mouth_y)<0.07)
    base=np.median(gl[near])
    kg=np.where(near)[0][np.argmin(gl[near])]
    # the mouth's half width: the drawn line's extent along its row (texture render)
    row=im[int(round(S/2-(mouth_y-c[1])*sc-0.5))]
    lr=row.mean(1); dk=np.where(lr<np.median(lr[S//2-int(0.6*sc):S//2+int(0.6*sc)])-0.12)[0]
    dk=dk[np.abs(dk-S/2)<0.7*sc]
    mouth_half=float(max(abs(dk.min()-S/2),abs(dk.max()-S/2))/sc) if len(dk) else 0.25
    mp=N[(L==1)&(np.abs(N[:,1]-mouth_y)<0.06)&(N[:,2]>-0.6)]
    if len(mp)>5: mouth_half=float(np.percentile(np.abs(mp[:,0]),97))
    print('   mouth half',round(mouth_half,3))
    print('   texture line',round(mouth_y,3),'geometry crease',round(float(yv[kg]),3),'contrast',round(float(base-gl[kg]),3))
    if base-gl[kg]>0.02: mouth_y=float(yv[kg])
    wt=np.abs(N[(N[:,1]>0.5)&(N[:,1]<0.7),0]).max()
    ear=(np.abs(N[:,0])>0.97*wt)&(N[:,1]>-0.65)&(N[:,1]<0.4)
    widths=[]
    for f in (0.4,0.55,0.7,0.85):
        b=(np.abs(N[:,1]+f)<0.03)&~ear&(N[:,2]>-0.9)
        widths.append(float(np.ptp(N[b,0])) if b.sum()>3 else np.nan)
    name=os.path.basename(fn)[:-4]
    # the eye openings (the white's outline): outer/inner corner at the middle height, top and bottom at the middle
    eb=[]
    for sg in (1,-1):
        ew=N[(L==2)&(np.sign(N[:,0])==sg)]
        if len(ew)<5: eb.append([np.nan]*6); continue
        cxe=float(np.median(ew[:,0])); cye=float(np.median(ew[:,1]))
        mid=ew[np.abs(ew[:,1]-cye)<0.04]; col=ew[np.abs(ew[:,0]-cxe)<0.04]
        eb.append([float(mid[:,0].max()) if sg>0 else float(mid[:,0].min()), float(mid[:,0].min()) if sg>0 else float(mid[:,0].max()),
                   float(col[:,1].max()), float(col[:,1].min()), cxe, cye])
    eye_box=np.array(eb)   # rows: +x eye, -x eye; cols: outer x, inner x, top y, bottom y, centre x, centre y
    print('   eye box',np.round(eye_box,3).tolist())
    np.savez(f'{OUT}/{name}.npz',eye_box=eye_box,V=N.astype(np.float32),F=F.astype(np.int32),eyes=eyes.astype(np.float32),ear=ear,
             nose_y=nose_y,mouth_y=mouth_y,mouth_half=mouth_half,widths=np.array(widths),span_m=span)
    print(f'{name:28s} span {span:.3f} eyeX {eyes[0,0]:.3f} nose {nose_y:.3f} mouth {mouth_y:.3f} widths',np.round(widths,2),'verts',len(N),'ears',ear.sum())
for fn in sorted(glob.glob('/tmp/tm/*.vrm')):
    try: extract(fn)
    except Exception as e: import traceback;traceback.print_exc()
