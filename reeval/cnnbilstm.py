import os;os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import pandas as pd,numpy as np,json,importlib.util,tensorflow as tf
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.metrics import accuracy_score,f1_score
sp=importlib.util.spec_from_file_location('g','/home/claude/ANA_AI_Models/text_dataset_english.py');g=importlib.util.module_from_spec(sp);sp.loader.exec_module(g);P=g.CHARACTER_PATTERNS
d=pd.read_csv('text/ifs_high_quality_dataset.csv');t=d.input_text.astype(str).values;y=d.inner_char.values
cls=sorted(set(y));yi=np.array([cls.index(c) for c in y])
grp=[]
for s,c in zip(t,y):
    ph=sorted(P[c]['core_phrases'],key=len,reverse=True);grp.append(c+'|'+next((p for p in ph if p.lower() in s.lower()),'NONE'))
grp=np.array(grp)
def model(train_text):
    import re,collections
    tok=lambda x:re.sub(r'[^\w\s]','',x.lower()).split()
    c=collections.Counter(w for x in train_text for w in tok(x));voc={w:i+2 for i,(w,_) in enumerate(c.most_common(11998))}
    def v(arr):
        out=np.zeros((len(arr),120),dtype='int32')
        for i,x in enumerate(arr):
            ids=[voc.get(w,1) for w in tok(x)][:120];out[i,:len(ids)]=ids
        return out
    m=tf.keras.Sequential([tf.keras.Input((120,),dtype='int32'),tf.keras.layers.Embedding(12000,128),
      tf.keras.layers.Conv1D(128,3,activation='relu'),tf.keras.layers.MaxPooling1D(),tf.keras.layers.Conv1D(128,5,activation='relu'),tf.keras.layers.MaxPooling1D(),
      tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64)),tf.keras.layers.Dropout(.4),tf.keras.layers.Dense(128,activation='relu'),tf.keras.layers.Dropout(.3),tf.keras.layers.Dense(18,activation='softmax')])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss='sparse_categorical_crossentropy',metrics=['accuracy']);return m,v
R={}
for name,spl in [('random',StratifiedKFold(5,shuffle=True,random_state=0).split(t,yi)),('phrase_heldout',GroupKFold(5).split(t,yi,grp))]:
    a=[];f=[]
    for tr,te in spl:
        tf.keras.utils.set_random_seed(0);m,v=model(t[tr]);V=lambda z:v(z.astype(str))
        m.fit(V(t[tr]),yi[tr],epochs=4,batch_size=128,verbose=0)
        p=m.predict(V(t[te]),verbose=0).argmax(1);a.append(accuracy_score(yi[te],p));f.append(f1_score(yi[te],p,average='macro'))
        print(name,a[-1],flush=True)
    R[name]=[float(np.mean(a)),float(np.std(a)),float(np.mean(f)),float(np.std(f))]
json.dump(R,open('cnnbilstm_results.json','w'),indent=1);print(R)
