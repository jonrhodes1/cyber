import pandas as pd, numpy as np, json, base64, cv2, sys
sys.path.insert(0,'.'); from aois import AOIS
W='/mnt/user-data/uploads/Cyber_Visualisations/'
OUT='/mnt/user-data/outputs/'
import os; os.makedirs(OUT,exist_ok=True)
cfg=[('Participant 1','P1',408.0,'#ff8a3d','Raw Neon export (gaze.csv), 10 Hz, mapped by feature matching'),
     ('Participant A','A',685.0,'#3cc7ff','PROVISIONAL: gaze read from overlay video red circle, 10 Hz')]
parts=[]
for label,key,onset,col,meta in cfg:
    f=f'/home/claude/cs/{key}_mapped_frames.csv'
    if not os.path.exists(f): continue
    d=pd.read_csv(f).sort_values('t')
    d['t_rel_s']=(d.t-onset).round(2)
    out=pd.DataFrame({'t_rel_s':d.t_rel_s,'t_recording_s':d.t.round(2),'x_ref':d.rx.round(1),'y_ref':d.ry.round(1),
        'scene_x':d.sx.round(1),'scene_y':d.sy.round(1),'match_inliers':d.inl,'local_fit':d.local})
    name=f"{key}_gaze_on_Reference_Point.csv"; out.to_csv(OUT+name,index=False)
    mapped=out.x_ref.notna().mean(); gazeok=out.scene_x.notna().mean()
    print(label,len(out),'gaze present %.1f%%'%(100*gazeok),'mapped %.1f%%'%(100*mapped))
    parts.append(dict(label=label,color=col,meta=f"{meta} · {100*mapped:.0f}% of samples mapped",
        t=out.t_rel_s.tolist(),x=[None if np.isnan(v) else v for v in out.x_ref],y=[None if np.isnan(v) else v for v in out.y_ref]))
ref=cv2.imread(W+'Cyber-SHIP_Images/Reference_Point.jpg'); H,Wd=ref.shape[:2]
small=cv2.resize(ref,(2600,round(2600*H/Wd)),interpolation=cv2.INTER_AREA)
b64=base64.b64encode(cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,84])[1]).decode()
emb=dict(refW=Wd,refH=H,tMin=-30,tMax=150,parts=parts,aois=AOIS,alarmBanner=True,
         onsets={c[0]:c[2] for c in cfg},
         subtitle="NY/NJ Harbour container-ship scenario · alarm and geohack at 0 s (P1 6:48, A 11:25) · gaze mapped onto Reference_Point · 30 s before to 150 s after")
html=open('template.html').read().replace('/*__EMBED__*/null',json.dumps(emb,separators=(',',':'))).replace('/*__IMG__*/','data:image/jpeg;base64,'+b64)
open(OUT+'Cyber-SHIP_gaze_comparison.html','w').write(html)
json.dump(dict(refW=Wd,refH=H,aois=AOIS),open(OUT+'cybership_aois.json','w'),indent=1)
print('html MB',len(html)/1e6)
