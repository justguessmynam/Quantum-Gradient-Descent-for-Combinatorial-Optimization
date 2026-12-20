from pathlib import Path
import json, sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from qgd_mis.fixtures import HISTORICAL_SPARSE_10
from qgd_mis.legacy import historical_hamiltonian, initial_plus_state
from qgd_mis.qaoa import run_qaoa, run_pfs

def qgd_trace(a, gamma=0.02, iterations=300):
    h=historical_hamiltonian(a); state=initial_plus_state(len(a)); d=np.eye(h.shape[0])-2*gamma*h
    trace=[]
    for _ in range(iterations):
        state=d@state; state/=np.linalg.norm(state)
        trace.append(float(np.real((state.T@h@state)[0,0])))
    return trace

def main():
    qgd=qgd_trace(HISTORICAL_SPARSE_10)
    qaoa=run_qaoa(HISTORICAL_SPARSE_10,p=9,maxiter=100,seed=0,shots=1000)
    pfs_c=run_pfs(HISTORICAL_SPARSE_10,p=8,candidates=10,maxiter=40,seed=0,shots=1000)
    pfs_a=run_pfs(HISTORICAL_SPARSE_10,p=9,candidates=10,optimizer='Adam',maxiter=40,seed=0,shots=1000)
    result={'settings':{'qgd_iterations':300,'qaoa_p':9,'pfs_cobyla_p':8,'pfs_cobyla_C':10,'pfs_adam_p':9,'pfs_adam_C':10},'qgd':qgd,'qaoa':qaoa,'pfs_cobyla':pfs_c,'pfs_adam':pfs_a}
    out=Path(__file__).resolve().parents[1]/'results'/'raw'/'tex_rerun';out.mkdir(parents=True,exist_ok=True)
    (out/'convergence_tex_rerun.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    plt.figure(figsize=(7,4.5));
    for values,label,color in [(qgd,'QGD','#1f77b4'),(qaoa['history'],'QAOA+COBYLA','#d62728'),(pfs_c['history'],'QAOA+PFS+COBYLA','#2ca02c'),(pfs_a['history'],'QAOA+PFS+Adam','#ff7f0e')]:
        plt.plot(np.asarray(values)[:300],label=label,color=color)
    plt.legend();plt.xlabel('Step');plt.ylabel('Value');plt.title('Convergence comparison on the sparse report graph');plt.grid(True);plt.tight_layout()
    fig=out/'convergence_tex_rerun.png';plt.savefig(fig,dpi=180);plt.close();print(fig)

if __name__=='__main__':main()
