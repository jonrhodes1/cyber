import cv2,numpy as np,pandas as pd,sys
key,vid,fps,step,seed=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5])
W='/mnt/user-data/uploads/Cyber_Visualisations/'
ref=cv2.imread(W+'Cyber-SHIP_Images/Reference_Point.jpg')
d=pd.read_csv(f'{key}_mapped_frames.csv'); m=d[d.rx.notna()].sample(12,random_state=seed).sort_values('frame')
cap=cv2.VideoCapture(W+'_working/'+vid); tiles=[]
for _,r in m.iterrows():
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(r.frame)*step); ok,fr=cap.read()
    cv2.circle(fr,(int(r.sx),int(r.sy)),40,(0,255,0),6)
    a=cv2.resize(fr,(400,300))
    x,y=int(r.rx),int(r.ry); pad=600
    big=cv2.copyMakeBorder(ref,pad,pad,pad,pad,cv2.BORDER_CONSTANT)
    crop=big[y+pad-450:y+pad+450,x+pad-600:x+pad+600].copy()
    cv2.circle(crop,(600,450),40,(0,255,0),6)
    b=cv2.resize(crop,(400,300))
    cv2.putText(a,f"t={r.t:.1f} inl={int(r.inl)} L={int(r.local)}",(6,22),0,0.6,(255,255,255),2)
    tiles.append(np.hstack([a,b,np.zeros((300,8,3),np.uint8)]))
g=np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,12,2)])
cv2.imwrite(f'/tmp/check_{key}.jpg',g)
