from pathlib import Path
import json, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qgd_mis.fixtures import HISTORICAL_SPARSE_10
from qgd_mis.qaoa import run_qaoa, run_pfs

out = Path(__file__).resolve().parents[1] / "results" / "raw" / "baselines"
out.mkdir(parents=True, exist_ok=True)
results = [run_qaoa(HISTORICAL_SPARSE_10, p=1, maxiter=100, seed=0, shots=1000),
           run_pfs(HISTORICAL_SPARSE_10, p=2, candidates=2, maxiter=40, seed=0, shots=1000),
           run_pfs(HISTORICAL_SPARSE_10, p=2, candidates=2, optimizer='Adam', maxiter=40, seed=0, shots=1000)]
for r in results:
    name = r['method'].replace('+','_').replace('(','_').replace(')','').replace(' ','_').lower()
    (out / f"{name}_sparse.json").write_text(json.dumps(r, indent=2), encoding='utf-8')
    print(r['method'], 'energy=', r['energy'], 'nfev=', r.get('nfev'))
