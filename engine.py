"""Audio processing and supervised pump-condition classification."""
from pathlib import Path
from datetime import datetime
from math import gcd, ceil
import hashlib
import io
import os
import tempfile
import numpy as np
import pandas as pd
import soundfile as sf
import joblib
from scipy.signal import resample_poly, spectrogram
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
try:
    import pywt
except ImportError:
    pywt = None

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('PUMPSENSE_DATA', ROOT / 'data')).expanduser()
DATASET = DATA / 'dataset'
MODEL = DATA / 'model.joblib'
HISTORY = DATA / 'history.csv'
TARGET_SR = 16000
FRAME_S, HOP_S = 1.0, 0.5
BANDS = ['A5', 'D5', 'D4', 'D3', 'D2', 'D1']
FEATURE_NAMES = [f'relE_{b}' for b in BANDS] + [f'logE_{b}' for b in BANDS]
LABELS = ['normal', 'abnormal']
HISTORY_COLS = ['waktu','file','skor','status','frame_anomali','total_frame','model_id','sumber']
VERSION = 1
# Orthogonal Daubechies-4 decomposition filters. Fallback uses symmetric
# extension and the same decimation convention as PyWavelets.
_LO = np.array([-0.010597401785069032, 0.0328830116668852, 0.030841381835560764, -0.18703481171909309, -0.027983769416859854, 0.6308807679298587, 0.7148465705529157, 0.2303778133088965])
_HI = _LO[::-1] * np.array([-1,1,-1,1,-1,1,-1,1])

def wavelet_coeffs(x):
    if pywt is not None:
        return pywt.wavedec(x, 'db4', mode='symmetric', level=5)
    details = []
    a = np.asarray(x, dtype=float)
    for _ in range(5):
        p = np.pad(a, (7,7), mode='symmetric')
        n = (len(a)+7)//2
        details.append(np.convolve(p, _HI, 'valid')[1:1+2*n:2])
        a = np.convolve(p, _LO, 'valid')[1:1+2*n:2]
    return [a] + details[::-1]

def read_wav(src):
    if isinstance(src, bytes): src = io.BytesIO(src)
    try:
        with sf.SoundFile(src) as f:
            if f.format not in ('WAV','WAVEX','RF64'):
                raise ValueError('Format harus WAV.')
            sr, channels = f.samplerate, f.channels
            duration = len(f)/sr
            if sr < 8000: raise ValueError('Sampling rate minimal 8000 Hz.')
            if duration < FRAME_S: raise ValueError('Durasi minimal 1 detik.')
            if duration > 300: raise ValueError('Durasi maksimum 300 detik per file.')
            y = f.read(dtype='float32', always_2d=True).mean(axis=1)
    except Exception as e:
        raise ValueError(f'WAV tidak dapat diproses: {e}') from e
    if not np.isfinite(y).all(): raise ValueError('Audio mengandung nilai tidak valid.')
    if sr != TARGET_SR:
        g = gcd(sr,TARGET_SR)
        y = resample_poly(y,TARGET_SR//g,sr//g).astype('float32')
    return y, {'sr_asli':sr,'kanal':channels,'durasi_s':round(duration,2)}

def file_features(y):
    n,h = int(FRAME_S*TARGET_SR),int(HOP_S*TARGET_SR)
    if len(y)<n: raise ValueError('Audio terlalu pendek.')
    out=[]
    for i in range(0,len(y)-n+1,h):
        e=np.array([np.sum(np.asarray(c,dtype=float)**2) for c in wavelet_coeffs(y[i:i+n])])
        out.append(np.r_[e/(e.sum()+1e-12),np.log10(e+1e-12)])
    return np.asarray(out)

def list_files(folder, max_per_class=None):
    folder=Path(folder).expanduser()
    if not folder.is_dir(): return []
    files=[]
    for i,label in enumerate(LABELS):
        paths=sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower()=='.wav' and p.parent.name.lower()==label)
        if max_per_class and len(paths)>max_per_class:
            rng=np.random.default_rng(42)
            paths=[paths[j] for j in sorted(rng.choice(len(paths),max_per_class,replace=False))]
        files.extend((p,i) for p in paths)
    return files

def counts(folder):
    f=list_files(folder)
    return {label:sum(y==i for _,y in f) for i,label in enumerate(LABELS)}

def train(folder, max_per_class=60, test_size=.3, k=5, progress=lambda *args:None, feature_loader=None):
    files=list_files(folder,max_per_class)
    feats={}; labels={}; skipped=[]; seen=set()
    for i,(p,l) in enumerate(files):
        try:
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            if digest in seen: raise ValueError('Duplikat audio identik')
            feat=feature_loader(p) if feature_loader else file_features(read_wav(p)[0])
            feats[str(p)]=feat; labels[str(p)]=l; seen.add(digest)
        except Exception as e: skipped.append(f'{p.name}: {e}')
        progress((i+1)/max(1,len(files)),f'Ekstraksi fitur {i+1}/{len(files)}')
    valid={l:sum(v==i for v in labels.values()) for i,l in enumerate(LABELS)}
    if min(valid.values())<4: raise ValueError(f'Minimal 4 WAV valid unik per kelas. Tersedia: {valid}.')
    paths=list(feats); ntest=ceil(len(paths)*test_size)
    if ntest<2 or len(paths)-ntest<2: raise ValueError('Porsi uji tidak cukup untuk kedua kelas. Tambahkan data atau ubah porsi.')
    tr,te=train_test_split(paths,test_size=test_size,stratify=[labels[p] for p in paths],random_state=42)
    if len({labels[p] for p in tr})<2 or len({labels[p] for p in te})<2: raise ValueError('Kedua kelas harus ada di data latih dan uji. Tambahkan data.')
    def combine(ps): return np.vstack([feats[p] for p in ps]),np.concatenate([np.full(len(feats[p]),labels[p]) for p in ps])
    Xtr,ytr=combine(tr); Xte,yte=combine(te)
    if not 1<=k<=len(Xtr): raise ValueError('Nilai k melebihi jumlah frame latih.')
    model=make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=k,weights='distance'))
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    pr,re,f1,_=precision_recall_fscore_support(yte,pred,labels=[0,1],zero_division=0)
    true_file=[labels[p] for p in te]; pred_file=[int(abnormal_prob(model,feats[p]).mean()>=.5) for p in te]
    return dict(version=VERSION,model=model,k=k,counts=valid,n_train_files=len(tr),n_test_files=len(te),n_train_frames=len(Xtr),n_test_frames=len(Xte),cm=confusion_matrix(yte,pred,labels=[0,1]),cm_file=confusion_matrix(true_file,pred_file,labels=[0,1]),acc_frame=accuracy_score(yte,pred),acc_file=accuracy_score(true_file,pred_file),prec=pr,rec=re,f1=f1,trained_at=datetime.now().isoformat(timespec='seconds'),model_id=datetime.now().strftime('%Y%m%d%H%M%S%f'),skipped=skipped,folder=str(folder),test_size=test_size,test_files=te)

def abnormal_prob(model,X):
    col=np.flatnonzero(np.asarray(model.classes_)==1)
    if len(col)!=1: raise ValueError('Model tidak memiliki kelas abnormal.')
    return np.clip(model.predict_proba(X)[:,int(col[0])],0,1)

def predict(model,y):
    X=file_features(y); p=abnormal_prob(model,X)
    score=float(np.clip(np.round(100*np.mean(1-p),1),0,100))
    status='NORMAL' if score>=70 else 'WASPADA' if score>=40 else 'INDIKASI ANOMALI'
    return X,p,score,status

def feature_table(X,p):
    df=pd.DataFrame(X,columns=FEATURE_NAMES)
    df.insert(0,'waktu_s',np.arange(len(X))*HOP_S)
    df.insert(0,'frame',np.arange(len(X))+1)
    df['p_anomali']=p
    return df

def save_model(res):
    DATA.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=DATA,delete=False) as f: tmp=Path(f.name)
    try: joblib.dump(res,tmp); os.replace(tmp,MODEL)
    finally: tmp.unlink(missing_ok=True)

def load_model():
    if not MODEL.exists(): return None
    res=joblib.load(MODEL) # only the app's own local model; no external model uploads
    if res.get('version')!=VERSION: raise ValueError('Versi model berbeda. Latih ulang.')
    return res

def history():
    if HISTORY.exists(): return pd.read_csv(HISTORY).reindex(columns=HISTORY_COLS)
    return pd.DataFrame(columns=HISTORY_COLS)

def log_result(row):
    DATA.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([row],columns=HISTORY_COLS).to_csv(HISTORY,index=False,mode='a',header=not HISTORY.exists() or HISTORY.stat().st_size==0)
