import pandas as pd, numpy as np, sys, json
sys.path.insert(0,'/home/claude/cs'); from aois import AOIS
W='/mnt/user-data/uploads/Cyber_Visualisations/_working/'; O='/mnt/user-data/outputs/'
order=sorted(range(len(AOIS)),key=lambda i:(AOIS[i]['x1']-AOIS[i]['x0'])*(AOIS[i]['y1']-AOIS[i]['y0']))
def hit(x,y):
    for i in order:
        a=AOIS[i]
        if a['x0']<=x<=a['x1'] and a['y0']<=y<=a['y1']: return i
    return -1
GROUPS=["Navigation displays","Instruments","Controls & panels","Outside view"]
def grp(i): return AOIS[i]['group'] if i>=0 else 'Other'
P={'P1':dict(on=408,map='P1_gaze_on_Reference_Point.csv',fix='P1_fix_window.csv',sac='P1_saccades_window.csv',bl='P1_blinks_window.csv'),
   'A':dict(on=685,map='A_gaze_on_Reference_Point.csv',fix='PA_fix_window.csv',sac='PA_saccades_window.csv',bl='PA_blinks_window.csv')}
PH={'pre':(-30,0),'alarm_0_30':(0,30),'alarm_30_150':(30,150),'alarm_all':(0,150)}
def ent(seq,n):
    seq=[s for s in seq if s is not None]
    if len(seq)<3: return np.nan,np.nan
    cats=sorted(set(seq)); idx={c:k for k,c in enumerate(cats)}
    p=np.bincount([idx[s] for s in seq],minlength=len(cats))/len(seq)
    sge=-(p[p>0]*np.log2(p[p>0])).sum()/np.log2(n)
    T=np.zeros((len(cats),len(cats)))
    for a,b in zip(seq[:-1],seq[1:]): T[idx[a],idx[b]]+=1
    rows=T.sum(1); gte=0
    pi=rows/rows.sum()
    for i in range(len(cats)):
        if rows[i]==0: continue
        q=T[i]/rows[i]; q=q[q>0]; gte+= -pi[i]*(q*np.log2(q)).sum()
    return sge, gte/np.log2(n)
out={}; series=[]
for k,c in P.items():
    m=pd.read_csv(O+c['map']); m['aoi']=[hit(x,y) if not np.isnan(x) else -2 for x,y in zip(m.x_ref,m.y_ref)]
    f=pd.read_csv(W+c['fix']); f['s']=f.start-c['on']; f['e']=f.end-c['on']
    tr=m.t_rel_s.values
    fa=[]
    for s,e in zip(f.s,f.e):
        sel=m[(tr>=s-0.05)&(tr<=e+0.05)&m.x_ref.notna()]
        fa.append(hit(sel.x_ref.median(),sel.y_ref.median()) if len(sel) else -2)
    f['aoi']=fa
    sac=pd.read_csv(W+c['sac']); bl=pd.read_csv(W+c['bl'])
    res={}
    for ph,(a,b) in PH.items():
        dur=b-a
        mm=m[(m.t_rel_s>=a)&(m.t_rel_s<b)]; mp=mm[mm.aoi!=-2]
        ff=f[(f.s>=a)&(f.s<b)]; fm=ff[ff.aoi!=-2]
        share={g:float((mp.aoi.map(grp)==g).mean()*100) for g in GROUPS+['Other']}
        aoishare={AOIS[i]['name']:float((mp.aoi==i).mean()*100) for i in range(len(AOIS))}
        # glances: runs of same AOI in 10Hz mapped samples (unmapped breaks runs)
        runs=[];prev=None;L=0
        for v in mm.aoi:
            if v==prev: L+=1
            else:
                if prev is not None and prev>=-1: runs.append((prev,L))
                prev=v;L=1
        if prev is not None and prev>=-1: runs.append((prev,L))
        gl=[L*0.1 for v,L in runs if v>=0]
        seqA=[x for x in fm.aoi if x>=0]; seqG=[grp(x) for x in seqA]
        sgeG,gteG=ent(seqG,4); sgeA,gteA=ent(seqA,len(AOIS))
        sw=sum(1 for x,y in zip(seqA[:-1],seqA[1:]) if x!=y)
        ss=sac[(sac.start_rel>=a)&(sac.start_rel<b)]; bb=bl[(bl.start_rel>=a)&(bl.start_rel<b)]
        res[ph]=dict(placed_pct=float(mp.shape[0]/max(1,mm.shape[0])*100),
            fix_n=int(len(ff)),fix_rate=len(ff)/dur,fix_mean_ms=float(ff.dur_ms.mean()),fix_median_ms=float(ff.dur_ms.median()),
            sac_rate=len(ss)/dur,sac_amp_deg=float(ss['amplitude [deg]'].mean()),sac_amp_med=float(ss['amplitude [deg]'].median()),
            blink_per_min=len(bb)/dur*60, blink_ms=float(bb['duration [ms]'].mean()) if len(bb) else np.nan,
            group_share=share, aoi_share=aoishare,
            glance_n=len(gl),glance_mean_s=float(np.mean(gl)) if gl else np.nan,glance_per_min=len(gl)/dur*60,
            aois_visited=int(len(set(seqA))), aoi_switch_per_min=sw/dur*60,
            sge_group=sgeG,gte_group=gteG,sge_aoi=sgeA,gte_aoi=gteA,n_fix_mapped=len(seqA),
            long_fix_pct=float((ff.dur_ms>500).mean()*100))
    # first look after alarm
    fl={}
    post=m[m.t_rel_s>=0]
    for i,a in enumerate(AOIS):
        r=post[post.aoi==i]; fl[a['name']]=float(r.t_rel_s.iloc[0]) if len(r) else None
    res['first_look']=fl
    # time course 30s bins of GTE group + outside share
    for b0 in range(-30,150,30):
        ff=f[(f.s>=b0)&(f.s<b0+30)]; seq=[grp(x) for x in ff.aoi if x>=0]
        sg,gt=ent(seq,4); mm=m[(m.t_rel_s>=b0)&(m.t_rel_s<b0+30)&(m.aoi!=-2)]
        series.append(dict(who=k,bin=b0,sge=round(float(sg),3),gte=round(float(gt),3),outside=round(float((mm.aoi.map(grp)=='Outside view').mean()*100),1),
            nav=round(float((mm.aoi.map(grp)=='Navigation displays').mean()*100),1),fixrate=round(len(ff)/30,2)))
    out[k]=res
json.dump(out,open('metrics.json','w'),indent=1,default=float)
pd.DataFrame(series).to_csv('timecourse.csv',index=False)
for ph in PH:
    print('\n==',ph)
    for key in ['placed_pct','fix_rate','fix_mean_ms','fix_median_ms','long_fix_pct','sac_rate','sac_amp_deg','blink_per_min','glance_per_min','glance_mean_s','aois_visited','aoi_switch_per_min','sge_group','gte_group','sge_aoi','gte_aoi','n_fix_mapped']:
        print(f"{key:20s} P1 {out['P1'][ph][key]:8.2f}   A {out['A'][ph][key]:8.2f}")
    print('groups P1',{g:round(v) for g,v in out['P1'][ph]['group_share'].items()}); print('groups A ',{g:round(v) for g,v in out['A'][ph]['group_share'].items()})
print(json.dumps({k:{a:v for a,v in out[k]['first_look'].items() if v is not None} for k in out},indent=0))
print(pd.DataFrame(series))
