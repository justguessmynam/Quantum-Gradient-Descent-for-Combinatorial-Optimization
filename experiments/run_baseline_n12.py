from pathlib import Path
import json,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'));sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_mis_statistics import random_graph
from qgd_mis.qaoa import run_qaoa,run_pfs
out=Path(__file__).resolve().parents[1]/'results'/'raw'/'baselines'
p=out/'baseline_statistics_n6_n10.json'
rows=json.loads(p.read_text()) if p.exists() else []
for gp in (0.2,0.5,0.8):
    for seed in range(3):
        a=random_graph(12,gp,seed); t=time.perf_counter()
        methods=[run_qaoa(a,p=1,maxiter=20,seed=seed,shots=300), run_pfs(a,p=2,candidates=1,maxiter=15,seed=seed,shots=300), run_pfs(a,p=2,candidates=1,optimizer='Adam',maxiter=15,seed=seed,shots=300)]
        for r in methods: rows.append({'n':12,'graph_p':gp,'seed':seed,'runtime_s':time.perf_counter()-t,**r})
        print('done',gp,seed,flush=True)
p.write_text(json.dumps(rows,indent=2),encoding='utf-8')
print('runs=',len(rows))
