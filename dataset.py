"""Selective MIMII pump downloads (no multi-GB download without explicit user choice)."""
from pathlib import Path, PurePosixPath
import random, zipfile, shutil, io

BASE='https://zenodo.org/records/3384388'
ARCHIVES=['6_dB_pump.zip','0_dB_pump.zip','-6_dB_pump.zip']

def choose(names,n):
    rng=random.Random(42); out=[]
    for label in ('normal','abnormal'):
        groups={}
        for name in sorted(names):
            p=PurePosixPath(name)
            if p.suffix.lower()=='.wav' and p.parent.name==label:
                key=next((x for x in p.parts if x.startswith('id_')),'id_x')
                groups.setdefault(key,[]).append(name)
        for g in groups.values(): rng.shuffle(g)
        selected=[]
        while len(selected)<n and any(groups.values()):
            for key in sorted(groups):
                if groups[key] and len(selected)<n: selected.append(groups[key].pop())
        if len(selected)<n: raise ValueError(f'Zip hanya berisi {len(selected)} WAV untuk {label}; diperlukan {n}.')
        out.extend(selected)
    return out

def extract_one(z,name,dest):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name: raise ValueError('Path ZIP tidak aman.')
    dst=Path(dest).joinpath(*p.parts)
    if dst.exists() and dst.stat().st_size==z.getinfo(name).file_size: return
    if z.getinfo(name).file_size>100*1024*1024: raise ValueError('File WAV melebihi 100 MB.')
    dst.parent.mkdir(parents=True,exist_ok=True)
    temp=dst.with_suffix('.part')
    try:
        with z.open(name) as src,temp.open('wb') as f: shutil.copyfileobj(src,f)
        temp.replace(dst)
    finally: temp.unlink(missing_ok=True)

def extract_subset(z,dest,n,progress):
    picked=choose(z.namelist(),n)
    for i,name in enumerate(picked,1):
        extract_one(z,name,dest); progress(i/len(picked),f'File {i}/{len(picked)}')
    return len(picked)

def download_subset(archive,dest,n,progress):
    from remotezip import RemoteZip
    if archive not in ARCHIVES: raise ValueError('Arsip tidak dikenal.')
    url=f'{BASE}/files/{archive}?download=1'
    with RemoteZip(url, timeout=45) as z:
        return extract_subset(z,dest,n,progress)

def import_zip(path,dest,n,progress):
    with zipfile.ZipFile(io.BytesIO(path) if isinstance(path,bytes) else path) as z:
        return extract_subset(z,dest,n,progress)
