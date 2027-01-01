"""Build the Mordred descriptor matrix for unique ionizable lipids."""
import sys, json, time, warnings
from pathlib import Path
import numpy as np
from multiprocessing import Pool
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO, WORK_ROOT
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
FEAT=WORK_ROOT/'features'; REPO=Path(REPO)
def chunk(smiles):
    from mordred import Calculator, descriptors
    calc=Calculator(descriptors, ignore_3D=True)
    out=np.zeros((len(smiles),len(calc.descriptors)),dtype=np.float32)
    for i,s in enumerate(smiles):
        try:
            m=Chem.MolFromSmiles(s)
            if m is None: continue
            for j,v in enumerate(calc(m)):
                try:
                    f=float(v)
                    if np.isfinite(f): out[i,j]=f
                except Exception: pass
        except Exception: pass
    return out
def main():
    from mordred import Calculator, descriptors
    calc=Calculator(descriptors, ignore_3D=True); names=[str(d) for d in calc.descriptors]
    smis=json.load(open(REPO/'cache_regime'/'il_smiles.json')); n=len(smis)
    print('n',n,'d',len(names),flush=True)
    chunks=np.array_split(np.arange(n),4); tasks=[[smis[i] for i in ch] for ch in chunks]
    t0=time.time()
    with Pool(4) as pool: parts=pool.map(chunk,tasks)
    out=np.zeros((n,len(names)),dtype=np.float32)
    for ch,part in zip(chunks,parts): out[ch]=part
    out=np.nan_to_num(out,nan=0.0,posinf=0.0,neginf=0.0); out=np.clip(out,-1e6,1e6)
    np.save(FEAT/'mordred_il.npy',out.astype(np.float32))
    json.dump({'dim':len(names),'names':names},open(FEAT/'mordred_meta.json','w'))
    print('saved',out.shape,'time',round(time.time()-t0,1),flush=True)
if __name__=='__main__': main()
