from pathlib import Path
import sys,json
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import torch
sys.path.insert(0,'src')
from qgd_mis.fixtures import HISTORICAL_SPARSE_10
from qgd_mis.qaoa import ansatz, notebook_cost_operator
from qgd_mis.legacy import historical_hamiltonian, initial_plus_state
from mindquantum.core.operators import Hamiltonian
from mindquantum.core.gates import H
from mindquantum.core.circuit import UN
from mindquantum.simulator import Simulator
A=HISTORICAL_SPARSE_10; n=10; ham=Hamiltonian(notebook_cost_operator(A))
# QGD: same direct operator and gamma used by notebook sparse comparison setup.
Hq=historical_hamiltonian(A); s=initial_plus_state(n); D=np.eye(2**n)-2*0.02*Hq; qgd=[]
for _ in range(300): s=D@s; s/=np.linalg.norm(s); qgd.append(float((s.T@Hq@s)[0,0]))
sim=Simulator('mqvector',n); rng=np.random.default_rng(0)

def qaoa_p9():
 circ=ansatz(n,A,9); grad=sim.get_expectation_with_grad(ham,circ); hist=[]
 def f(x):
  v,_=grad(x);v=float(np.real(v));hist.append(v);return v
 x0=np.ones(18);res=minimize(f,x0,method='COBYLA'); meas=circ.measure_all(); counts=sim.sampling(meas,pr=dict(zip(meas.params_name,res.x)),shots=1000).data
 return hist,float(res.fun),counts

def pfs(P,opt='COBYLA',C=10):
 fixed=[]; selected_hist=[]; final_params=None; final_value=None
 for depth in range(1,P+1):
  best=np.inf;bestx=None;besth=None
  circ=ansatz(n,A,depth);grad=sim.get_expectation_with_grad(ham,circ)
  for c in range(C):
   x0=np.r_[fixed[:depth-1],rng.uniform(0,2*np.pi),fixed[depth-1:],rng.uniform(0,np.pi)]
   h=[]
   if opt=='Adam':
    x=torch.tensor(x0,dtype=torch.float32,requires_grad=True); optimizer=torch.optim.Adam([x],lr=0.001)
    for _ in range(500):
     optimizer.zero_grad();v,g=grad(x.detach().numpy()); h.append(float(np.real(v))); x.grad=torch.tensor(np.real(g).reshape(x.shape),dtype=torch.float32);optimizer.step()
    val=float(h[-1]); xx=x.detach().numpy()
   else:
    def f(z):
     v,_=grad(z);v=float(np.real(v));h.append(v);return v
    res=minimize(f,x0,method='COBYLA'); val=float(res.fun);xx=res.x
   if val<best:best,bestx,besth=val,xx,h
  fixed=list(bestx);final_value=best;final_params=fixed;selected_hist=besth
 circ=ansatz(n,A,P).measure_all();counts=sim.sampling(circ,pr=dict(zip(circ.params_name,final_params)),shots=1000).data
 return selected_hist,final_value,counts
print('running QAOA'); hq,eq,cq=qaoa_p9();print(eq,len(hq))
print('running PFS C'); hc,ec,cc=pfs(8,'COBYLA',10);print(ec,len(hc))
print('running PFS Adam'); ha,ea,ca=pfs(9,'Adam',10);print(ea,len(ha))
curves={'QGD':qgd,'QAOA(COBYLA)':hq[:300],'QAOA+PFS(COBYLA)':hc[:300],'QAOA+PFS(Adam)':ha[:300]}
for k,v in curves.items():
 if len(v)<300:curves[k]=v+[v[-1]]*(300-len(v))
plt.figure(figsize=(10,6)); cols={'QGD':'#1f77b4','QAOA(COBYLA)':'#d62728','QAOA+PFS(COBYLA)':'#2ca02c','QAOA+PFS(Adam)':'#ff7f0e'}
for k,v in curves.items():plt.plot(range(300),v,label=k,color=cols[k])
plt.legend();plt.xlabel('Step');plt.ylabel('Value');plt.title('Notebook-style convergence on G(10,0.1)');plt.grid(True);plt.tight_layout();plt.savefig('paper/figures/G10_01_convergence_notebook_exact.png',dpi=180);plt.close()
out=Path('results/raw/tex_rerun/G10_01_convergence_notebook_exact.json');out.write_text(json.dumps({'graph':A.tolist(),'settings':{'steps_plotted':300,'qgd_gamma':0.02,'qaoa_p':9,'pfs_cobyla_p':8,'pfs_C':10,'pfs_adam_p':9,'adam_lr':0.001,'adam_max_iters':500},'final_energies':{'QGD':qgd[-1],'QAOA(COBYLA)':eq,'QAOA+PFS(COBYLA)':ec,'QAOA+PFS(Adam)':ea},'history_lengths':{'QAOA':len(hq),'PFS_COBYLA':len(hc),'PFS_Adam':len(ha)},'curves':curves,'counts':{'QAOA':{str(k):int(v) for k,v in cq.items()},'PFS_COBYLA':{str(k):int(v) for k,v in cc.items()},'PFS_Adam':{str(k):int(v) for k,v in ca.items()}}},indent=2),encoding='utf-8');print(out)
