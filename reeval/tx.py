import pandas as pd,numpy as np,json,sys,re
sys.path.insert(0,'/home/claude/ANA_AI_Models')
import importlib.util
sp=importlib.util.spec_from_file_location('g','/home/claude/ANA_AI_Models/text_dataset_english.py');g=importlib.util.module_from_spec(sp);sp.loader.exec_module(g)
P=g.CHARACTER_PATTERNS
d=pd.read_csv('text/ifs_high_quality_dataset.csv');t=d.input_text.str.lower().values;y=d.inner_char.values
grp=[]
for s,c in zip(t,y):
    ph=sorted(P[c]['core_phrases'],key=len,reverse=True);m=next((p for p in ph if p.lower() in s),'NONE');grp.append(c+'|'+m)
grp=np.array(grp);print('unmatched',np.mean([x.endswith('NONE') for x in grp]),'groups',len(set(grp)))
print('unique texts',len(set(t)),'of',len(t))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.metrics import accuracy_score,f1_score
M={'TF-IDF + Logistic Regression':lambda:make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2),LogisticRegression(max_iter=2000,C=5)),
'TF-IDF + Linear SVM':lambda:make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2),LinearSVC()),
'TF-IDF + Multinomial NB':lambda:make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2),MultinomialNB())}
# keyword lookup rule (no training): predict class whose core phrase occurs
lex=[(p.lower(),c) for c in P for p in P[c]['core_phrases']];lex.sort(key=lambda x:-len(x[0]))
kp=np.array([next((c for p,c in lex if p in s),'?') for s in t]);R={'keyword_lookup_acc':accuracy_score(y,kp)}
splits={'random 5-fold':list(StratifiedKFold(5,shuffle=True,random_state=0).split(t,y)),'held-out core phrases (GroupKFold)':list(GroupKFold(5).split(t,y,grp))}
for sn,sps in splits.items():
    for k,f in M.items():
        a=[];f1=[]
        for tr,te in sps:
            p=f().fit(t[tr],y[tr]).predict(t[te]);a.append(accuracy_score(y[te],p));f1.append(f1_score(y[te],p,average='macro'))
        R[f'{sn}|{k}']=(np.mean(a),np.std(a),np.mean(f1),np.std(f1));print(sn,k,R[f'{sn}|{k}'],flush=True)
R['n']=len(t);R['groups']=len(set(grp))
json.dump(R,open('text_results.json','w'),indent=1)
print(R['keyword_lookup_acc'])
