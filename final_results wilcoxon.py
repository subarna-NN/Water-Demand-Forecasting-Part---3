# =====================================================================
# STEP 6 : PROVE THE DIFFERENCES ARE REAL  (the main results table)
# =====================================================================
import os, sys, subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import wilcoxon
import xgboost as xgb, matplotlib.pyplot as plt, warnings
warnings.filterwarnings('ignore')
TAG=sys.argv[1] if len(sys.argv)>1 else 'main'
A=0.10; H=168; CALW=8; LAWWEEKS=52; HISTWEEKS=12
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
pd.set_option('display.width',240)
fn=f'fc_{TAG}.npz'
if not os.path.exists(fn): sys.exit(f'[step6] {fn} not found. Run Step 0 first:  !python gen.py {TAG} 52')

d=WF.load_complete_dataset(); Y=d['dma-inflows'].astype(float); W=d['weather'].astype(float); C=d['calendar']
idx=Y.index; K=Y.shape[1]; Yv=Y.values; names=list(Y.columns)
cal=pd.DataFrame({'hour':idx.hour,'dow':idx.dayofweek,'hol':C['Holiday'].astype(int).values},index=idx)
HOW=cal['dow'].values*24+cal['hour'].values; hod=cal['hour'].values
OFFICIAL=[pd.Timestamp(s,tz=idx.tz) for s in ['2022-07-25','2022-10-31','2023-01-16','2023-03-06']]
D=np.load(fn); O=D['origins']; yt=D['yt']; yh_=D['yh']; q05_=D['q05']; q95_=D['q95']
times=idx[O]; start=int(np.searchsorted(times,pd.Timestamp('2021-10-04',tz=idx.tz)))

def cq(s):
    s=s[~np.isnan(s)]; n=len(s); return np.nan if n==0 else np.quantile(s,min(1.0,np.ceil((n+1)*(1-A))/n),method='higher')
def law_b(end,weeks):
    lo=max(0,end-weeks*168); xs=[];zs=[]
    for k in range(K):
        y=Yv[lo:end,k]; hh=HOW[lo:end]
        for j in range(168):
            v=y[(hh==j)&~np.isnan(y)]
            if len(v)>=4 and v.mean()>1e-3 and v.var(ddof=1)>0: xs.append(np.log(v.mean()));zs.append(np.log(v.var(ddof=1)))
    return float(stats.linregress(xs,zs)[0]) if len(xs)>=10 else 1.0
def M(y,lo,hi):
    ok=~np.isnan(y)&~np.isnan(lo)&~np.isnan(hi); y=y[ok];lo=lo[ok];hi=hi[ok]
    cov=((y>=lo)&(y<=hi)).astype(float); w=hi-lo
    wink=w+2/A*(lo-y)*(y<lo)+2/A*(y-hi)*(y>hi)
    pin=np.maximum(A/2*(y-lo),(A/2-1)*(y-lo))+np.maximum((1-A/2)*(y-hi),(1-A/2-1)*(y-hi))
    return cov,w,wink,pin,ok

order=['Const','Learned','CQR','Law','Law(b=1)','Law(b=1)+ToD']
rows=[]; ls_cache={}
for i in range(start,len(O)):
    o=O[i]; ci=list(range(i-CALW,i)); ref=O[i-CALW]; b=law_b(ref,LAWWEEKS); off=times[i] in OFFICIAL
    pos=np.arange(o,min(o+H,len(idx))); n=len(pos)
    for k in range(K):
        yh=yh_[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh))or np.all(np.isnan(y)): continue
        Rc=yt[ci,k]-yh_[ci,k]; Yc=np.clip(yh_[ci,k],1e-2,None); yhp=np.clip(yh,1e-2,None)
        sig=lambda v,bb: np.power(v,bb/2)
        ints={}
        q=cq(np.abs(Rc).ravel()); ints['Const']=(yh-q,yh+q)
        qb=cq((np.abs(Rc)/sig(Yc,b)).ravel());   ints['Law']=(yh-qb*sig(yhp,b),yh+qb*sig(yhp,b))
        s1=sig(yhp,1.0); scl=(np.abs(Rc)/sig(Yc,1.0)).ravel(); q1=cq(scl); ints['Law(b=1)']=(yh-q1*s1,yh+q1*s1)
        # Law(b=1)+ToD : per 6h-block conformal level
        cpos=np.concatenate([np.arange(O[j],O[j]+H) for j in ci]); cblk=hod[cpos]//6; hb=hod[pos]//6
        loT=(yh-q1*s1).copy(); hiT=(yh+q1*s1).copy()
        for bb in range(4):
            scb=scl[cblk==bb]; qbk=cq(scb) if len(scb)>10 else q1; mb=(hb==bb)
            loT[:n][mb]=yh[:n][mb]-qbk*s1[:n][mb]; hiT[:n][mb]=yh[:n][mb]+qbk*s1[:n][mb]
        ints['Law(b=1)+ToD']=(loT,hiT)
        # Learned scale (XGB on |resid|)
        key=(k,i//4)
        if key not in ls_cache:
            hist=[j for j in range(max(0,i-CALW-HISTWEEKS),i-CALW) if not np.all(np.isnan(yh_[j,k]))]
            if len(hist)>=2:
                Xs=[];Zs=[]
                for j in hist:
                    p2=np.arange(O[j],O[j]+H); Xs.append(np.c_[cal['hour'].values[p2],cal['dow'].values[p2],cal['hol'].values[p2],W.values[p2],yh_[j,k]]); Zs.append(np.abs(yt[j,k]-yh_[j,k]))
                Xs=np.vstack(Xs);Zs=np.concatenate(Zs);ok=~np.isnan(Zs)&~np.isnan(Xs[:,1])
                ls_cache[key]=xgb.XGBRegressor(n_estimators=100,max_depth=4,learning_rate=0.1,nthread=-1,verbosity=0,objective='reg:absoluteerror').fit(Xs[ok],Zs[ok])
            else: ls_cache[key]=None
        mdl=ls_cache[key]
        if mdl is not None:
            sf=lambda p2,FCv: np.clip(mdl.predict(np.c_[cal['hour'].values[p2],cal['dow'].values[p2],cal['hol'].values[p2],W.values[p2],FCv]),1e-2,None)
            sc=np.concatenate([np.abs(yt[j,k]-yh_[j,k])/sf(np.arange(O[j],O[j]+H),yh_[j,k]) for j in ci]); q=cq(sc); s=sf(np.arange(o,o+H),yh)
            ints['Learned']=(yh-q*s,yh+q*s)
        q5=q05_[i,k];q9=q95_[i,k]; scq=np.maximum(q05_[ci,k]-yt[ci,k],yt[ci,k]-q95_[ci,k]).ravel(); qc=cq(scq); ints['CQR']=(q5-qc,q9+qc)
        for mn,(lo,hi) in ints.items():
            lo=np.maximum(lo,0); cov,w,wink,pin,ok=M(y,lo,hi); hrs=hod[o:o+H][ok]
            rows.append(dict(method=mn,t=times[i],dma=k,official=off,cov=cov.mean(),mpiw=w.mean(),wink=wink.mean(),pinball=pin.mean(),
                **{f'cov_h{g}':cov[(hrs//6)==g].mean() for g in range(4)}))
    if i%15==0: print('[step6]',i,len(O),flush=True)
R=pd.DataFrame(rows); R.to_csv(f'step6_results_{TAG}.csv',index=False)

def summ(S):
    T=S.groupby('method')[['cov','mpiw','wink','pinball']].mean()
    hc=S.groupby('method')[[f'cov_h{i}' for i in range(4)]].mean(); T['hourgap']=(hc-0.9).abs().max(axis=1)
    z=S.groupby(['method','dma'])['cov'].mean().unstack(); T['zone_min']=z.min(axis=1); T['zone_mean']=z.mean(axis=1)
    return T.reindex(order).round(3)
print('\n================  STEP 6 : MAIN RESULTS (XGBoost)  ================')
print('\n--- ROLLING (all eval weeks, PRIMARY) ---'); print(summ(R).to_string())
print('\n--- OFFICIAL 4 weeks (SECONDARY) ---');       print(summ(R[R.official]).to_string())

print('\n--- coverage by time-of-day block (rolling) ---')
tod=R.groupby('method')[[f'cov_h{i}' for i in range(4)]].mean().reindex(order).round(3)
tod.columns=['night0-5','morning6-11','afternoon12-17','evening18-23']; print(tod.to_string())

print('\n--- per-zone coverage (rolling) ---')
pz=R.groupby(['method','dma'])['cov'].mean().unstack().reindex(order); pz.columns=[names[k] for k in pz.columns]; print(pz.round(3).to_string())

print('\n--- paired Wilcoxon on Winkler (rolling, zone-weeks), Holm-corrected ---')
def pair(a,b):
    Aa=R[R.method==a].set_index(['t','dma'])['wink']; Bb=R[R.method==b].set_index(['t','dma'])['wink']
    j=Aa.index.intersection(Bb.index); dd=Aa[j]-Bb[j]
    return 100*dd.mean()/Bb[j].mean(),100*(dd<0).mean(),wilcoxon(Aa[j],Bb[j]).pvalue
best='Law(b=1)+ToD'; comps=[(best,m) for m in order if m!=best]
res=[]
for a,b in comps:
    try: imp,bet,p=pair(a,b); res.append([a,b,imp,bet,p])
    except Exception as e: res.append([a,b,np.nan,np.nan,np.nan])
ps=[r[4] for r in res]; o_=np.argsort(ps); m=len(ps); holm=[None]*m
for rank,ix in enumerate(o_): holm[ix]=min(1.0,ps[ix]*(m-rank))
for (a,b,imp,bet,p),hp in zip(res,holm):
    sig='***' if hp<1e-3 else '**' if hp<1e-2 else '*' if hp<0.05 else 'ns'
    print(f'  {a} vs {b:>12}: Winkler {imp:+.1f}%, better in {bet:.0f}% zone-weeks, p={p:.1g}, Holm={hp:.1g} {sig}')
T=summ(R); print(f'\n[step6] best method = {T["wink"].idxmin()} (Winkler {T["wink"].min():.3f}, coverage {T["cov"][T["wink"].idxmin()]:.3f}).')

# figures
cols=plt.cm.tab10(np.linspace(0,1,10))
plt.figure(figsize=(8,4.2)); x=np.arange(len(order))
plt.bar(x,[T['wink'][m] for m in order],color=cols[:len(order)])
for i,m in enumerate(order): plt.text(i,T['wink'][m],f"{T['cov'][m]:.2f}",ha='center',va='bottom',fontsize=8)
plt.xticks(x,order,rotation=20,fontsize=8); plt.ylabel('Winkler (lower=better)'); plt.title('Main results: interval quality by method (coverage labelled)'); plt.tight_layout(); plt.show()

plt.figure(figsize=(8,4.2))
for mi,m in enumerate(['Const','CQR','Law(b=1)','Law(b=1)+ToD']):
    plt.plot(range(4),tod.loc[m].values,'o-',color=cols[order.index(m)],label=m)
plt.axhline(0.9,color='r',ls='--',lw=1.2,label='nominal'); plt.xticks(range(4),tod.columns,rotation=12,fontsize=8)
plt.ylabel('coverage'); plt.title('Coverage by time-of-day'); plt.legend(fontsize=7); plt.tight_layout(); plt.show()

print(f'\n[step6] saved step6_results_{TAG}.csv  —  STEP 6 COMPLETE.')
