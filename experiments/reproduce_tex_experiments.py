from pathlib import Path
import json,sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from qgd_mis.legacy import historical_hamiltonian, initial_plus_state, qgd
from qgd_mis.mis import ground_states, is_independent_set, bitstring_to_vertices
from qgd_mis.fixtures import HISTORICAL_SPARSE_10
from qgd_mis.qaoa import run_qaoa, run_pfs

DENSE_TEX = np.array([
 [0,0,1,1,1,1,1,0,0,0],[0,0,1,1,0,1,1,0,1,0],
 [1,1,0,1,0,1,1,0,1,0],[1,1,1,0,1,0,1,0,1,1],
 [1,0,0,1,0,0,0,0,1,1],[1,1,1,0,0,0,1,1,1,1],
 [1,1,1,1,0,1,0,1,1,0],[0,0,0,0,0,1,1,0,0,1],
 [0,1,1,1,1,1,1,0,0,1],[0,0,0,1,1,1,0,1,1,0]],dtype=int)

def qgd_report(a,gamma,iterations):
    h,probs=qgd(a,gamma=gamma,iterations=iterations); e=np.diag(h); idx=np.flatnonzero(np.isclose(e,e.min())); n=len(a)
    return {'gamma':gamma,'iterations':iterations,'edges':int(a.sum()//2),'ground_energy':float(e.min()),'ground_state_bitstrings':[format(int(i),f'0{n}b') for i in idx],'ground_state_count':int(len(idx)),'probabilities':[float(probs[i]) for i in idx]}

def main():
    out=Path(__file__).resolve().parents[1]/'results'/'raw'/'tex_rerun';out.mkdir(parents=True,exist_ok=True)
    dense={'source':'paper/main.tex','graph':DENSE_TEX.tolist(),'qgd':qgd_report(DENSE_TEX,0.02,500),'clean_exact':ground_states(DENSE_TEX).__dict__}
    sparse={'source':'paper/main.tex','graph':HISTORICAL_SPARSE_10.tolist(),'qgd':qgd_report(HISTORICAL_SPARSE_10,0.02,200),'clean_exact':ground_states(HISTORICAL_SPARSE_10).__dict__}
    sparse['baselines']=[]
    t=time.perf_counter()
    for result in [run_qaoa(HISTORICAL_SPARSE_10,p=9,maxiter=100,seed=0,shots=1000),
                   run_pfs(HISTORICAL_SPARSE_10,p=8,candidates=10,maxiter=40,seed=0,shots=1000),
                   run_pfs(HISTORICAL_SPARSE_10,p=9,candidates=10,optimizer='Adam',maxiter=40,seed=0,shots=1000)]:
        sparse['baselines'].append(result); print(result['method'],result['energy'],flush=True)
    sparse['baseline_runtime_s']=time.perf_counter()-t
    (out/'dense_validation_tex.json').write_text(json.dumps(dense,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'sparse_comparison_tex.json').write_text(json.dumps(sparse,indent=2,ensure_ascii=False),encoding='utf-8')
    print('wrote',out)

if __name__=='__main__':main()
