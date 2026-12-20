from pathlib import Path
import sys,json
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0,'src')
from qgd_mis.fixtures import HISTORICAL_SPARSE_10
from qgd_mis.qaoa import run_qaoa,run_pfs
from qgd_mis.legacy import historical_hamiltonian,initial_plus_state
A=HISTORICAL_SPARSE_10
# QGD trace: 300 steps using the experiment's descent direction
H=historical_hamiltonian(A); d=np.diag(H); Emax=float(d.max()); s=initial_plus_state(10); D=np.eye(1024)-.04*(H-Emax*np.eye(1024)); qgd=[]
for _ in range(300): s=D@s; s/=np.linalg.norm(s); qgd.append(float((s.T@H@s)[0,0]))
print('QAOA p9'); q=run_qaoa(A,p=9,maxiter=300,seed=0,shots=1000)
print('PFS COBYLA p8 C10'); c=run_pfs(A,p=8,candidates=10,maxiter=300,seed=0,shots=1000)
print('PFS Adam p9 C10'); a=run_pfs(A,p=9,candidates=10,optimizer='Adam',maxiter=300,seed=0,shots=1000)
curves={'QGD':qgd,'QAOA(COBYLA)':q['history'][:300],'QAOA+PFS(COBYLA)':c['history'][:300],'QAOA+PFS(Adam)':a['history'][:300]}
# pad if optimizer history shorter, matching notebook's first 300 plotting convention
for k,v in curves.items():
 if len(v)<300: curves[k]=v+[v[-1]]*(300-len(v))
plt.figure(figsize=(10,6)); colors={'QGD':'#1f77b4','QAOA(COBYLA)':'#d62728','QAOA+PFS(COBYLA)':'#2ca02c','QAOA+PFS(Adam)':'#ff7f0e'}
for k,v in curves.items(): plt.plot(range(300),v,color=colors[k],label=k)
plt.legend();plt.xlabel('Step');plt.ylabel('Value');plt.title('Convergence comparison on G(10,0.1)');plt.grid(True);plt.tight_layout();plt.savefig('paper/figures/G10_01_convergence_notebook_style.png',dpi=180);plt.close()
out=Path('results/raw/tex_rerun/G10_01_convergence_notebook_style.json');out.write_text(json.dumps({'graph':A.tolist(),'steps_plotted':300,'settings':{'qaoa_p':9,'pfs_cobyla_p':8,'pfs_cobyla_C':10,'pfs_adam_p':9,'pfs_adam_C':10},'final_energies':{'QGD':qgd[-1],'QAOA(COBYLA)':q['energy'],'QAOA+PFS(COBYLA)':c['energy'],'QAOA+PFS(Adam)':a['energy']},'curves':curves},indent=2),encoding='utf-8');print(out)
