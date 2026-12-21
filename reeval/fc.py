import numpy as np,os,json
from skimage.io import imread
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,f1_score
B='/home/claude/ANA-IFS-Data/FacialEmotionsDataset'
def load(s):
    X=[];Y=[];P=[]
    for c in sorted(os.listdir(f'{B}/{s}')):
        for f in os.listdir(f'{B}/{s}/{c}'):
            im=imread(f'{B}/{s}/{c}/{f}',as_gray=True).astype(np.float32)
            X.append(hog(im,orientations=9,pixels_per_cell=(6,6),cells_per_block=(2,2)));Y.append(c);P.append(im.ravel())
    return np.array(X),np.array(Y),np.array(P)
Xtr,ytr,Ptr=load('train');Xte,yte,Pte=load('test');print(Xtr.shape,Xte.shape,flush=True)
R={'train_n':len(ytr),'test_n':len(yte),'classes':sorted(set(ytr))}
sc=StandardScaler().fit(Xtr)
m=LinearSVC(C=0.01,max_iter=3000).fit(sc.transform(Xtr),ytr);p=m.predict(sc.transform(Xte))
R['HOG+LinearSVM']=(accuracy_score(yte,p),f1_score(yte,p,average='macro'))
R['majority']=float(np.mean(yte=='happy'))
print(R);json.dump(R,open('face_results.json','w'),indent=1)
