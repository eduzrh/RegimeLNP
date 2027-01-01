"""Build extended fragment descriptors and PCA embeddings for the expert bank."""
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO, WORK_ROOT
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from lnpbench import featurize
from regimelnp.units import whole_il_protonation
from sklearn.decomposition import PCA
FEAT=WORK_ROOT/'features'; REPO=Path(REPO)
def canon(s):
    if not isinstance(s,str) or s.strip() in {'','NA','nan','None'}: return None
    m=Chem.MolFromSmiles(s); return Chem.MolToSmiles(m) if m is not None else None
df=pd.read_parquet(REPO/'cache_regime'/'samples.parquet')
raw=pd.read_csv(REPO/'data'/'LNPDB.csv',low_memory=False)
raw=raw.drop_duplicates('LNP_ID').set_index('LNP_ID').loc[df['LNP_ID'].astype(str)]
slots=['head','linker','tail1','tail2']; cols={'head':'IL_head_SMILES','linker':'IL_linker_SMILES','tail1':'IL_tail1_SMILES','tail2':'IL_tail2_SMILES'}
# collect unique smiles
allu=set()
for c in cols.values():
    for s in raw[c].map(canon): 
        if isinstance(s,str) and s: allu.add(s)
allu=sorted(allu); mp={s:i for i,s in enumerate(allu)}
print('unique frags',len(allu),flush=True)
rd=[]; mac=[]; fp=[]; q=[]
t0=time.time()
from rdkit.Chem import MACCSkeys
gen=__import__('rdkit.Chem.AllChem',fromlist=['AllChem']).GetMorganGenerator(radius=2,fpSize=2048)
for i,s in enumerate(allu):
    m=Chem.MolFromSmiles(s)
    a=np.asarray(featurize.rdkit_descriptors(s),dtype=np.float32); rd.append(np.clip(np.nan_to_num(a,nan=0,posinf=0,neginf=0),-1e6,1e6))
    mac.append(np.asarray(MACCSkeys.GenMACCSKeys(m),dtype=np.float32))
    fp.append(gen.GetFingerprintAsNumPy(m).astype(np.float32))
    try: q.append(whole_il_protonation(s))
    except Exception: q.append((np.nan,np.nan,np.nan))
    if (i+1)%200==0: print('feat',i+1,round(time.time()-t0,1),flush=True)
rd=np.stack(rd); mac=np.stack(mac); fp=np.stack(fp); q=np.nan_to_num(np.stack(q),nan=0.0)
pca=PCA(n_components=64,random_state=0,svd_solver='randomized').fit(fp); fp64=pca.transform(fp).astype(np.float32)
print('built',rd.shape,mac.shape,fp64.shape,q.shape,round(time.time()-t0,1),flush=True)
n=len(df); blocks=[]; names=[]
# per slot maps
for slot in slots:
    vals=[canon(x) for x in raw[cols[slot]].tolist()]
    idx=np.array([mp.get(v,-1) if v is not None else -1 for v in vals],dtype=np.int64)
    for nm,A in [('rd',rd),('maccs',mac),('mfp',fp64),('q',q)]:
        Z=np.zeros((n,A.shape[1]),dtype=np.float32); ok=idx>=0; Z[ok]=A[idx[ok]]; blocks.append(Z); names += [f'{slot}_{nm}{j}' for j in range(A.shape[1])]
    blocks.append((idx>=0).astype(np.float32)[:,None]); names.append(f'{slot}_present')
    if slot in ['tail1','tail2']:
        globals()[f'idx_{slot}']=idx
# tail aggregates (present tails)
ok1=idx_tail1>=0; ok2=idx_tail2>=0
def tail_map(A,op):
    Z=np.zeros((n,A.shape[1]),dtype=np.float32)
    if op=='mean':
        for r in range(n):
            inds=[i for i in (idx_tail1[r],idx_tail2[r]) if i>=0]
            if inds: Z[r]=A[inds].mean(0)
    elif op=='max':
        for r in range(n):
            inds=[i for i in (idx_tail1[r],idx_tail2[r]) if i>=0]
            if inds: Z[r]=A[inds].max(0)
    elif op=='min':
        for r in range(n):
            inds=[i for i in (idx_tail1[r],idx_tail2[r]) if i>=0]
            if inds: Z[r]=A[inds].min(0)
    return Z
for op in ['mean','max','min']:
    for nm,A in [('rd',rd),('maccs',mac)]:
        blocks.append(tail_map(A,op)); names += [f'tailagg_{op}_{nm}{j}' for j in range(A.shape[1])]
blocks.append((ok1.astype(np.float32)+ok2.astype(np.float32))[:,None]); names.append('tail_present_count')
X=np.concatenate(blocks,1).astype(np.float32)
np.save(FEAT/'frag_ext_feats.npy',X)
import json; json.dump({'dim':int(X.shape[1]),'names':names},open(FEAT/'frag_ext_meta.json','w'))
print('saved',X.shape,'na',int(np.isnan(X).sum()),flush=True)
