from pathlib import Path
import json,sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from qgd_mis.fixtures import HISTORICAL_SPARSE_10
from qgd_mis.qaoa import run_qaoa,run_pfs

def main():
    ps=list(range(1,12)); rows=[]
    for p in ps:
        print('QAOA',p,flush=True); rows.append({'p':p,'qaoa':run_qaoa(HISTORICAL_SPARSE_10,p=p,maxiter=60,seed=0,shots=1000)})
        print('PFS-C',p,flush=True); rows[-1]['pfs_c']=run_pfs(HISTORICAL_SPARSE_10,p=p,candidates=10,maxiter=25,seed=0,shots=1000)
        print('PFS-A',p,flush=True); rows[-1]['pfs_a']=run_pfs(HISTORICAL_SPARSE_10,p=p,candidates=10,optimizer='Adam',maxiter=25,seed=0,shots=1000)
    out=Path(__file__).resolve().parents[1]/'results'/'raw'/'tex_rerun';out.mkdir(parents=True,exist_ok=True)
    (out/'layer_sweep_rerun.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    keys=['0011101001','0011101000']
    freq={k:{'qaoa':[],'pfs_c':[],'pfs_a':[]} for k in keys}; counts={'qaoa':[],'pfs_c':[],'pfs_a':[]}
    for r in rows:
        for name in counts:
            c=r[name]['counts'];counts[name].append(len(c));
            for k in keys: freq[k][name].append(c.get(k,0)/1000)
    fig,ax=plt.subplots(2,2,figsize=(10,7)); x=np.array(ps)
    ax[0,0].plot(x,freq[keys[0]]['qaoa'],label='QAOA(COBYLA)');ax[0,0].set_title('Target solution frequency');ax[0,0].legend()
    ax[0,1].plot(x,counts['qaoa'],label='QAOA');ax[0,1].plot(x,counts['pfs_c'],label='PFS(COBYLA)');ax[0,1].plot(x,counts['pfs_a'],label='PFS(Adam)');ax[0,1].set_title('Unique sampled solutions');ax[0,1].legend()
    ax[1,0].plot(x,freq[keys[0]]['qaoa'],label='QAOA');ax[1,0].plot(x,freq[keys[0]]['pfs_c'],label='PFS-C');ax[1,0].plot(x,freq[keys[0]]['pfs_a'],label='PFS-A');ax[1,0].set_title('Key solution frequency');ax[1,0].legend()
    for name,label in [('qaoa','QAOA+COBYLA'),('pfs_c','QAOA+PFS+COBYLA'),('pfs_a','QAOA+PFS+Adam')]: ax[1,1].plot([z[name]['energy'] for z in rows],label=label)
    ax[1,1].set_title('Objective comparison');ax[1,1].legend()
    fig.tight_layout();fig.savefig(out/'layer_sweep_rerun.png',dpi=180);print(out/'layer_sweep_rerun.png')

if __name__=='__main__':main()
