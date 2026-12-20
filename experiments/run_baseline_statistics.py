from pathlib import Path
import json, sys, time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_mis_statistics import random_graph
from qgd_mis.qaoa import run_qaoa, run_pfs


def main():
    rows=[]
    for n in (6, 8, 10, 12):
        for p in (0.2, 0.5, 0.8):
            for seed in range(3):
                a=random_graph(n,p,seed); started=time.perf_counter()
                methods=[run_qaoa(a,p=1,maxiter=40,seed=seed,shots=500),
                         run_pfs(a,p=2,candidates=1,maxiter=25,seed=seed,shots=500),
                         run_pfs(a,p=2,candidates=1,optimizer='Adam',maxiter=25,seed=seed,shots=500)]
                for r in methods: rows.append({'n':n,'graph_p':p,'seed':seed,'runtime_s':time.perf_counter()-started,**r})
                print('done',n,p,seed,flush=True)
    out=Path(__file__).resolve().parents[1]/'results'/'raw'/'baselines';out.mkdir(parents=True,exist_ok=True)
    (out/'baseline_statistics_n6_n10.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('runs=',len(rows))

if __name__=='__main__': main()
