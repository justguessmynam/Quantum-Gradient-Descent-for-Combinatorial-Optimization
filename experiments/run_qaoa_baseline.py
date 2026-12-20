from pathlib import Path
import json, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qgd_mis.fixtures import HISTORICAL_SPARSE_10
from qgd_mis.qaoa import run_qaoa

out = Path(__file__).resolve().parents[1] / "results" / "raw" / "baselines"
out.mkdir(parents=True, exist_ok=True)
result = run_qaoa(HISTORICAL_SPARSE_10, p=1, maxiter=100, seed=0, shots=1000)
(out / "qaoa_sparse_p1.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k not in {'history','counts'}}, indent=2))
