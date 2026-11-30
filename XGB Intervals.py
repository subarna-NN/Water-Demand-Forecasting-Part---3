# =====================================================================
# STEP 2 : TURN THE LAW INTO INTERVALS, TESTED ON ONE MODEL (XGBoost)
# =====================================================================
import os, sys, subprocess
try:
    import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import wilcoxon
import xgboost as xgb, matplotlib.pyplot as plt, warnings
warnings.filterwarnings('ignore')

TAG   = sys.argv[1] if len(sys.argv)>1 else 'main'
A=0.10; H=168; CALW=8; LAWWEEKS=52; HISTWEEKS=12         # locked config
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
pd.set_option('display.width',200)

fn=f'fc_{TAG}.npz'
if not os.path.exists(fn):
    sys.exit(f'[step2] {fn} not found. Run Step 0 first:  !python gen.py {TAG} 52   (then re-run this).')

# ---------- data (same convention as data.py) ----------
d=WF.load_complete_dataset()
Y=d['dma-inflows'].astype(float); W=d['weather'].astype(float); C=d['calendar']
idx=Y.index; K=Y.shape[1]; Yv=Y.values
cal=pd.DataFrame({'hour':idx.hour,'dow':idx.dayofweek,'hol':C['Holiday'].astype(int).values},index=idx)
HOW=cal['dow'].values*24+cal['hour'].values
OFFICIAL=[pd.Timestamp(s,tz=idx.tz) for s in ['2022-07-25','2022-10-31','2023-01-16','2023-03-06']]

# ---------- forecasts from Step 0 ----------
D=np.load(fn); O=D['origins']; yt=D['yt']; yh_=D['yh']; q05_=D['q05']; q95_=D['q95']
times=idx[O]; start=np.searchsorted(times,pd.Timestamp('2021-10-04',tz=idx.tz))

def cq(s,alpha=A):
    s=s[~np.isnan(s)]; n=len(s)
    if n==0: return np.nan
    lev=min(1.0,np.ceil((n+1)*(1-alpha))/n); return np.quantile(s,lev,method='higher')
def law_b(end,weeks):
    lo=max(0,end-weeks*168); xs=[];zs=[]
    for k in range(K):
        y=Yv[lo:end,k]; h=HOW[lo:end]
        for j in range(168):
            v=y[(h==j)&~np.isnan(y)]
            if len(v)>=4 and v.mean()>1e-3 and v.var(ddof=1)>0: xs.append(np.log(v.mean())); zs.append(np.log(v.var(ddof=1)))
    if len(xs)<10: return 1.0
    return float(stats.linregress(xs,zs)[0])
def metrics(y,lo,hi):
    ok=~np.isnan(y)&~np.isnan(lo)&~np.isnan(hi); y=y[ok];lo=lo[ok];hi=hi[ok]
    cov=((y>=lo)&(y<=hi)).astype(float); w=hi-lo
    wink=w+2/A*(lo-y)*(y<lo)+2/A*(y-hi)*(y>hi)
    pin=np.maximum(A/2*(y-lo),(A/2-1)*(y-lo))+np.maximum((1-A/2)*(y-hi),(1-A/2-1)*(y-hi))
    return cov,w,wink,pin,ok

rows=[]; wlog={m:[] for m in ['Const','CQR','Law']}; llog=[]  # width-vs-level logs
ls_cache={}
for i in range(start,len(O)):
    o=O[i]; cal_i=list(range(i-CALW,i)); ref=O[i-CALW]; b=law_b(ref,LAWWEEKS); official=times[i] in OFFICIAL
    for k in range(K):
        yh=yh_[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh)) or np.all(np.isnan(y)): continue
        Rc=(yt[cal_i,k]-yh_[cal_i,k]); Yc=np.clip(yh_[cal_i,k],1e-2,None); yhp=np.clip(yh,1e-2,None)
        sig=lambda v,bb: np.power(v,bb/2)
        ints={}
        q=cq(np.abs(Rc).ravel()); ints['Const']=(yh-q,yh+q)
        qb=cq((np.abs(Rc)/sig(Yc,b)).ravel());  ints['Law']=(yh-qb*sig(yhp,b),yh+qb*sig(yhp,b))
        q1=cq((np.abs(Rc)/sig(Yc,1.0)).ravel());ints['Law(b=1)']=(yh-q1*sig(yhp,1.0),yh+q1*sig(yhp,1.0))
        # learned scale (XGB on |resid|), refit every 4 weeks
        key=(k,i//4)
        if key not in ls_cache:
            hist=[j for j in range(max(0,i-CALW-HISTWEEKS),i-CALW) if not np.all(np.isnan(yh_[j,k]))]
            if len(hist)>=2:
                Xs=[];Zs=[]
                for j in hist:
                    pos=np.arange(O[j],O[j]+H); Xs.append(np.c_[cal['hour'].values[pos],cal['dow'].values[pos],cal['hol'].values[pos],W.values[pos],yh_[j,k]]); Zs.append(np.abs(yt[j,k]-yh_[j,k]))
                Xs=np.vstack(Xs);Zs=np.concatenate(Zs);ok=~np.isnan(Zs)&~np.isnan(Xs[:,1])
                ls_cache[key]=xgb.XGBRegressor(n_estimators=100,max_depth=4,learning_rate=0.1,nthread=-1,verbosity=0,objective='reg:absoluteerror').fit(Xs[ok],Zs[ok])
            else: ls_cache[key]=None
        mdl=ls_cache[key]
        if mdl is not None:
            sfun=lambda pos,FCv: np.clip(mdl.predict(np.c_[cal['hour'].values[pos],cal['dow'].values[pos],cal['hol'].values[pos],W.values[pos],FCv]),1e-2,None)
            sc=np.concatenate([np.abs(yt[j,k]-yh_[j,k])/sfun(np.arange(O[j],O[j]+H),yh_[j,k]) for j in cal_i]); q=cq(sc); s=sfun(np.arange(o,o+H),yh)
            ints['Learned']=(yh-q*s,yh+q*s)
        q5=q05_[i,k];q9=q95_[i,k]; scq=np.maximum(q05_[cal_i,k]-yt[cal_i,k],yt[cal_i,k]-q95_[cal_i,k]).ravel(); qc=cq(scq)
        ints['CQR']=(q5-qc,q9+qc)
        for mn,(lo,hi) in ints.items():
            lo=np.maximum(lo,0); cov,w,wink,pin,ok=metrics(y,lo,hi)
            hrs=cal['hour'].values[o:o+H][ok]
            rows.append(dict(t=times[i],official=official,method=mn,dma=k,cov=cov.mean(),mpiw=w.mean(),wink=wink.mean(),pinball=pin.mean(),
                **{f'cov_h{g}':cov[(hrs//6)==g].mean() for g in range(4)}))
            if mn in wlog:
                lvl=yhp[ok]; wlog[mn].append(np.c_[lvl,(hi-lo)[ok]/2.0])
    if i%10==0: print('[step2]',i,len(O),flush=True)

R=pd.DataFrame(rows); R.to_csv(f'step2_xgb_{TAG}.csv',index=False)
order=['Const','Learned','CQR','Law','Law(b=1)']
def summ(S):
    T=S.groupby('method')[['cov','mpiw','wink','pinball']].mean()
    hc=S.groupby('method')[[f'cov_h{i}' for i in range(4)]].mean(); T['hourgap']=(hc-0.9).abs().max(axis=1)
    z=S.groupby(['method','dma'])['cov'].mean().unstack(); T['zone_min']=z.min(axis=1)
    return T.reindex(order).round(3)
print('\n================  STEP 2  (XGBoost only)  ================')
print(f'pooled demand exponent used for Law: b~{law_b(O[start],LAWWEEKS):.2f}  (Law(b=1) is parameter-free)')
print('\n--- ROLLING (all eval weeks) ---'); print(summ(R).to_string())
print('\n--- OFFICIAL 4 weeks ---');         print(summ(R[R.official]).to_string())

def pw(a,b):
    Aa=R[R.method==a].set_index(['t','dma']).wink; Bb=R[R.method==b].set_index(['t','dma']).wink
    j=Aa.index.intersection(Bb.index); dd=Aa[j]-Bb[j]
    return f'{a} vs {b}: Winkler {dd.mean():+.3f} ({100*dd.mean()/Bb[j].mean():+.1f}%), {a} better in {100*(dd<0).mean():.0f}% zone-weeks, p={wilcoxon(Aa[j],Bb[j]).pvalue:.2g}'
print('\n--- paired Wilcoxon on Winkler (rolling) ---')
for a,b in [('Law','Const'),('Law','Learned'),('Law','CQR'),('Law(b=1)','Const'),('Law','Law(b=1)')]:
    try: print(pw(a,b))
    except Exception as e: print(a,b,e)

T=summ(R); best=T['wink'].idxmin()
print(f'\n[step2] VERDICT: lowest Winkler = {best} (wink={T["wink"][best]:.3f}, cov={T["cov"][best]:.3f}). '
      f"Law beats Const/Learned/CQR = {all(T['wink']['Law']<T['wink'][m] for m in ['Const','Learned','CQR'])}.")

# ---------- figures ----------
cols=plt.cm.tab10(np.linspace(0,1,10)); mc={m:cols[i] for i,m in enumerate(order)}
plt.figure(figsize=(7,4))
plt.bar(range(len(order)),[T['wink'][m] for m in order],color=[mc[m] for m in order])
for i,m in enumerate(order): plt.text(i,T['wink'][m],f"cov {T['cov'][m]:.2f}",ha='center',va='bottom',fontsize=8)
plt.xticks(range(len(order)),order); plt.ylabel('Winkler score (lower=better)'); plt.title('XGBoost: interval quality by method'); plt.tight_layout(); plt.show()

plt.figure(figsize=(7,4))
plt.bar(range(len(order)),[T['cov'][m] for m in order],color=[mc[m] for m in order])
plt.axhline(0.90,color='r',ls='--',lw=1.5,label='nominal 0.90'); plt.ylim(0.8,0.95)
plt.xticks(range(len(order)),order); plt.ylabel('empirical coverage'); plt.title('XGBoost: coverage vs nominal'); plt.legend(); plt.tight_layout(); plt.show()

plt.figure(figsize=(6.5,4.5))
for m in ['Const','CQR','Law']:
    D2=np.vstack(wlog[m]); lv=D2[:,0]; hw=D2[:,1]; qs=np.quantile(lv,np.linspace(0,1,16)); mid=[];mw=[]
    for i in range(15):
        s=(lv>=qs[i])&(lv<qs[i+1])
        if s.sum()>30: mid.append(lv[s].mean()); mw.append(hw[s].mean())
    plt.plot(mid,mw,'o-',color=mc[m],label=m,ms=4)
plt.xlabel('predicted demand level (L/s)'); plt.ylabel('interval half-width (L/s)')
plt.title('Interval width adapts to level (Law) vs flat (Const)'); plt.legend(); plt.tight_layout(); plt.show()

print(f'\n[step2] saved step2_xgb_{TAG}.csv  —  STEP 2 COMPLETE.')
