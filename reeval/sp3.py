import numpy as np,pandas as pd,json,time,warnings;warnings.filterwarnings('ignore')
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold,GroupKFold,StratifiedKFold
from sklearn.metrics import accuracy_score,f1_score
d=np.load('feats.npz');X,y,n,h,T=d['X'],d['y'],d['n'],d['h'],d['t']
corp=np.array(['TESS' if s[:3] in('OAF','YAF') else s.split('_')[0] for s in n])
def spk(s):
    if s.startswith('RAVDESS'):return 'R'+s.split('-')[-1][:2]
    if s[:3] in('OAF','YAF'):return 'T'+s[:2]
    if s.startswith('TESS'):return 'T'+s.split('_')[1][:2].upper()
    return 'C'+s
sp=np.array([spk(s) for s in n]);R={}
R['composition']=pd.crosstab(y,corp).to_dict()
_,first=np.unique(h,return_index=True);keep=np.zeros(len(h),bool);keep[first]=True
R['dups']=int((~keep).sum());X,y,sp,corp,T=X[keep],y[keep],sp[keep],corp[keep],T[keep];R['n']=len(y);R['speakers']=int(len(set(sp)))
M={'KNN':lambda:make_pipeline(StandardScaler(),PCA(50,random_state=0),KNeighborsClassifier(7,weights='distance')),
 'SVM':lambda:make_pipeline(StandardScaler(),SVC(C=10)),'RF':lambda:RandomForestClassifier(300,random_state=0,n_jobs=-1),
 'MLP':lambda:make_pipeline(StandardScaler(),MLPClassifier((256,128),max_iter=600,random_state=0))}
# speaker-independent CV over all corpora (groups = speakers)
P={}
for name,spl in [('random',StratifiedKFold(5,shuffle=True,random_state=0).split(X,y)),('speaker_indep',StratifiedGroupKFold(5,shuffle=True,random_state=0).split(X,y,sp))]:
    spl=list(spl)
    for k,f in M.items():
        pr=np.empty(len(y),object)
        for tr,te in spl: pr[te]=f().fit(X[tr],y[tr]).predict(X[te])
        P[(name,k)]=pr;R[f'{name}|{k}']=[float(accuracy_score(y,pr)),float(f1_score(y,pr,average='macro'))];print(name,k,R[f'{name}|{k}'],flush=True)
# speaker-level cluster bootstrap of accuracy difference vs KNN (speaker-independent predictions)
rng=np.random.default_rng(0);S=np.array(sorted(set(sp)));idx={s:np.where(sp==s)[0] for s in S};boot={}
for k in ['SVM','RF','MLP']:
    c1=(P[('speaker_indep',k)]==y).astype(float);c0=(P[('speaker_indep','KNN')]==y).astype(float);diffs=[]
    for b in range(2000):
        ii=np.concatenate([idx[s] for s in rng.choice(S,len(S))]);diffs.append(c1[ii].mean()-c0[ii].mean())
    lo,hi=np.percentile(diffs,[2.5,97.5]);boot[k]={'diff':float(c1.mean()-c0.mean()),'ci95':[float(lo),float(hi)],'p_two_sided':float(2*min(np.mean(np.array(diffs)<=0),np.mean(np.array(diffs)>=0)))}
R['speaker_bootstrap_vs_KNN']=boot;print(boot)
# cross-corpus with chance = majority-class rate in the target corpus restricted to shared labels
cc={}
for a,b in [('TESS','RAVDESS'),('RAVDESS','TESS')]:
    tr=corp==a;te=(corp==b)&np.isin(y,np.unique(y[tr]))
    vc=pd.Series(y[te]).value_counts(normalize=True)
    for k in ['KNN','SVM','RF']:
        p=M[k]().fit(X[tr],y[tr]).predict(X[te]);cc[f'{a}->{b}|{k}']=float(accuracy_score(y[te],p))
    cc[f'{a}->{b}|majority_chance']=float(vc.iloc[0]);cc[f'{a}->{b}|uniform_chance']=float(1/len(vc));cc[f'{a}->{b}|n_test']=int(te.sum())
R['cross_corpus']=cc;print(cc)
# latency: feature extraction per 3-s clip + KNN predict
m=M['KNN']().fit(X,y);t0=time.perf_counter()
for i in range(500): m.predict(X[i:i+1])
R['latency_ms']={'feature_extraction_median':float(np.median(T)*1000),'feature_extraction_p95':float(np.percentile(T,95)*1000),'knn_predict_median':float((time.perf_counter()-t0)/500*1000)}
print(R['latency_ms']);json.dump(R,open('speech_results3.json','w'),indent=1,default=str)
