import cv2, numpy as np, pandas as pd, sys, json
from multiprocessing import Pool
sys.path.insert(0,'/home/claude/cs'); from ring import find_ring
W='/mnt/user-data/uploads/Cyber_Visualisations/'
REF=W+'Cyber-SHIP_Images/Reference_Point.jpg'
clahe=cv2.createCLAHE(3.0,(8,8))
def prep(im): return clahe.apply(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
_g={}
def init():
    ref=cv2.imread(REF); s=cv2.SIFT_create(12000)
    kr,dr=s.detectAndCompute(prep(ref),None)
    _g['kr']=np.float32([k.pt for k in kr]); _g['dr']=dr
    _g['sift']=cv2.SIFT_create(5000)
    _g['fl']=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=64))
    _g['shape']=ref.shape
def map_frame(args):
    idx,t,fr,gx,gy,overlay=args
    out=dict(frame=idx,t=t,sx=gx,sy=gy,rx=np.nan,ry=np.nan,inl=0,local=0)
    m=np.full(fr.shape[:2],255,np.uint8)
    if overlay: m[:215,1185:]=0
    kf,df=_g['sift'].detectAndCompute(prep(fr),m)
    if df is None or len(kf)<20: return out
    mm=_g['fl'].knnMatch(df,_g['dr'],k=2)
    good=[a for p in mm if len(p)==2 for a,b in [p] if a.distance<0.75*b.distance]
    if len(good)<15: return out
    src=np.float32([kf[g.queryIdx].pt for g in good]); dst=_g['kr'][[g.trainIdx for g in good]]
    H,inl=cv2.findHomography(src,dst,cv2.RANSAC,8.0)
    if H is None: return out
    inl=inl.ravel().astype(bool); n=int(inl.sum()); out['inl']=n
    if n<15: return out
    if np.isnan(gx): return out
    # local refinement around gaze point
    s_in,d_in=src[inl],dst[inl]
    d=np.hypot(s_in[:,0]-gx,s_in[:,1]-gy)
    Hl=None
    for rad in (350,550):
        sel=d<rad
        if sel.sum()>=12:
            Hl,li=cv2.findHomography(s_in[sel],d_in[sel],cv2.RANSAC,6.0)
            if Hl is not None and li.sum()>=10: break
            Hl=None
    Huse=Hl if Hl is not None else H
    p=cv2.perspectiveTransform(np.float32([[[gx,gy]]]),Huse)[0,0]
    # sanity: global vs local should agree roughly
    pg=cv2.perspectiveTransform(np.float32([[[gx,gy]]]),H)[0,0]
    if Hl is not None and np.hypot(*(p-pg))>250: p=pg; Hl=None
    h,w=_g['shape'][:2]
    if -50<=p[0]<=w+50 and -50<=p[1]<=h+50:
        out['rx'],out['ry']=float(p[0]),float(p[1]); out['local']=int(Hl is not None)
    return out

def frames_P1():
    g=pd.read_csv(W+'_working/P1_gaze_window.csv')
    ok=(g.worn==1)&g.blink_id.isna(); g=g[ok]
    cap=cv2.VideoCapture(W+'_working/P1_alarm_10fps.mp4'); i=0
    tg=g.t.values; xs=g.x.values; ys=g.y.values
    while True:
        r,fr=cap.read()
        if not r: break
        t=378+i/10.0
        a,b=np.searchsorted(tg,t-0.05),np.searchsorted(tg,t+0.05)
        gx,gy=(float(np.median(xs[a:b])),float(np.median(ys[a:b]))) if b-a>=5 else (np.nan,np.nan)
        yield (i,t,fr,gx,gy,False); i+=1
def frames_A():
    cap=cv2.VideoCapture(W+'_working/PA_alarm_30fps.mp4'); i=0
    while True:
        r,fr=cap.read()
        if not r: break
        if i%3==0:
            x,y,s=find_ring(fr)
            gx,gy=(float(x),float(y)) if s>0.6 else (np.nan,np.nan)
            yield (i//3,655+i/30.0,fr,gx,gy,True)
        i+=1
if __name__=='__main__':
    who=sys.argv[1]; gen=frames_P1() if who=='P1' else frames_A()
    res=[]
    with Pool(int(sys.argv[2]),initializer=init) as pool:
        batch=[]
        for item in gen:
            batch.append(item)
            if len(batch)==24:
                res+=pool.map(map_frame,batch); batch=[]
                if len(res)%240==0: print(who,len(res),flush=True)
        if batch: res+=pool.map(map_frame,batch)
    pd.DataFrame(res).to_csv(f'/home/claude/cs/{who}_mapped_frames.csv',index=False)
    print('done',who)
