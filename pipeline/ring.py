import cv2, numpy as np
R_MID, TH = 44, 13
def make_tmpl():
    s=2*(R_MID+TH)+11; c=s//2
    t=np.full((s,s),-0.35,np.float32)
    cv2.circle(t,(c,c),R_MID,1.0,TH)
    yy,xx=np.mgrid[:s,:s]; d=np.hypot(xx-c,yy-c)
    t[d>R_MID+TH/2+4]=0   # ignore outside
    t-=t[t!=0].mean()*0  # keep
    return t,c
TMPL,TC=make_tmpl()
RING_PIX=(TMPL>0.5).sum()
def red_mask(bgr):
    b,g,r=[bgr[:,:,i].astype(np.int16) for i in range(3)]
    return (((r>165)&(g<90)&(b<100)&(r-g>110))).astype(np.float32)
def find_ring(bgr):
    m=red_mask(bgr)
    m[:215,1185:]=0  # eye video inset
    sc=cv2.filter2D(m,-1,TMPL,borderType=cv2.BORDER_CONSTANT)
    _,mx,_,loc=cv2.minMaxLoc(sc)
    return loc[0],loc[1],mx/RING_PIX
