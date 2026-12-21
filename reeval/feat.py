import os,numpy as np,librosa,hashlib,warnings,time;warnings.filterwarnings("ignore")
D='/home/claude/ANA-IFS-Data/emotions/emotions';SR=22050
def f(a,sr):
    return np.hstack([np.mean(librosa.feature.mfcc(y=a,sr=sr,n_mfcc=13).T,0),np.mean(librosa.feature.chroma_stft(y=a,sr=sr).T,0),
    np.mean(librosa.feature.melspectrogram(y=a,sr=sr).T,0),np.mean(librosa.feature.zero_crossing_rate(a).T,0),np.mean(librosa.feature.rms(y=a).T,0),
    np.mean(librosa.feature.spectral_centroid(y=a,sr=sr).T,0),np.mean(librosa.feature.spectral_bandwidth(y=a,sr=sr).T,0),
    np.mean(librosa.feature.spectral_rolloff(y=a,sr=sr).T,0),np.mean(librosa.feature.spectral_flatness(y=a).T,0)])
X=[];Y=[];N=[];H=[];T=[]
for e in sorted(os.listdir(D)):
    for fn in sorted(os.listdir(f'{D}/{e}')):
        p=f'{D}/{e}/{fn}';t0=time.perf_counter()
        a,sr=librosa.load(p,sr=SR,duration=3);X.append(f(a,sr));T.append(time.perf_counter()-t0)
        Y.append(e);N.append(fn);H.append(hashlib.md5(open(p,'rb').read()).hexdigest())
np.savez('feats.npz',X=np.array(X),y=np.array(Y),n=np.array(N),h=np.array(H),t=np.array(T));print('done',len(X))
