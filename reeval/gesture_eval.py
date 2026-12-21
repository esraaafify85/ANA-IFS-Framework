# Hand-gesture re-evaluation: notebook protocol (test used for early stopping) vs independent test splits.
import numpy as np,pandas as pd,json,warnings;warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,f1_score
d=pd.read_csv('HandGesturesDataset.csv',header=None);y=d[0].values;X=d.iloc[:,1:].values
Xtr,Xte,ytr,yte=train_test_split(X,y,train_size=.75,random_state=42)
m=MLPClassifier((20,10),max_iter=1,warm_start=True,random_state=0);best=0
for e in range(400): m.fit(Xtr,ytr);best=max(best,accuracy_score(yte,m.predict(Xte)))
R={'leaky_best_epoch_on_test':best};res={k:[] for k in ['MLP','RF','SVM']}
for s in range(5):
    Xa,Xt,ya,yt=train_test_split(X,y,test_size=.2,stratify=y,random_state=s)
    M={'MLP':MLPClassifier((20,10),alpha=1e-3,max_iter=1000,early_stopping=True,validation_fraction=0.15,random_state=s),'RF':RandomForestClassifier(300,random_state=s,n_jobs=-1),'SVM':SVC(C=10)}
    for k,f in M.items(): p=f.fit(Xa,ya).predict(Xt);res[k].append((accuracy_score(yt,p),f1_score(yt,p,average='macro')))
R['independent']={k:[float(np.mean([a for a,_ in v])),float(np.std([a for a,_ in v])),float(np.mean([b for _,b in v]))] for k,v in res.items()}
json.dump(R,open('gesture.json','w'),indent=1);print(R)
