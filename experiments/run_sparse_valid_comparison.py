from pathlib import Path
import json,sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from qgd_mis.fixtures import HISTORICAL_SPARSE_10
from qgd_mis.qaoa import run_qaoa,run_pfs
from qgd_mis.mis import bitstring_to_vertices,is_independent_set,ground_states

def valid_top12(counts,a):
    top=sorted(counts.items(),key=lambda kv:(-kv[1],kv[0]))[:12]
    valid=[]
    for bits,c in top:
        verts=bitstring_to_vertices(bits)
        ok=is_independent_set(a,verts) and len(verts)==max_size
        if ok: valid.append({'bitstring':bits,'vertices':list(verts),'count':int(c)})
    return top,valid

max_size=max(len(v) for v in ground_states(HISTORICAL_SPARSE_10).vertex_sets)
rows=[]
for p in range(1,12):
    print('QAOA',p,flush=True); q=run_qaoa(HISTORICAL_SPARSE_10,p=p,maxiter=60,seed=0,shots=1000)
    print('PFS-C',p,flush=True); c=run_pfs(HISTORICAL_SPARSE_10,p=p,candidates=10,maxiter=25,seed=0,shots=1000)
    print('PFS-A',p,flush=True); a=run_pfs(HISTORICAL_SPARSE_10,p=p,candidates=10,optimizer='Adam',maxiter=25,seed=0,shots=1000)
    row={'p':p}
    for name,res in [('qaoa',q),('pfs_c',c),('pfs_a',a)]:
        top,valid=valid_top12(res['counts'],HISTORICAL_SPARSE_10); row[name]={'energy':res['energy'],'history':res['history'],'top12':top,'valid_maximum_independent_sets':valid,'valid_count':len(valid),'counts':res['counts']}
    rows.append(row)
out=Path(__file__).resolve().parents[1]/'results'/'raw'/'tex_rerun';out.mkdir(parents=True,exist_ok=True)
result={'graph':HISTORICAL_SPARSE_10.tolist(),'edge_count':int(HISTORICAL_SPARSE_10.sum()//2),'maximum_independent_set_cardinality':max_size,'qgd_valid_count':len(ground_states(HISTORICAL_SPARSE_10).bitstrings),'qgd_ground_states':list(ground_states(HISTORICAL_SPARSE_10).bitstrings),'layers':rows}
(out/'G10_01_layer_valid_counts.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
# graph drawing
try:
 import networkx as nx
 G=nx.from_numpy_array(HISTORICAL_SPARSE_10); pos=nx.spring_layout(G,seed=7)
 plt.figure(figsize=(6,5));nx.draw_networkx(G,pos,node_color='#9dc3e6',edge_color='#555555',node_size=850,font_size=12);plt.title('Sparse test graph G(10,0.1)');plt.axis('off');plt.tight_layout();plt.savefig(Path(__file__).resolve().parents[1]/'paper'/'figures'/'G10_01_graph.png',dpi=220);plt.close()
except Exception as e: print('graph drawing failed',e)
# valid counts
x=np.arange(1,12);plt.figure(figsize=(8,4.8));
for n,label,color in [('qaoa','QAOA(COBYLA)','#d62728'),('pfs_c','QAOA+PFS(COBYLA)','#2ca02c'),('pfs_a','QAOA+PFS(Adam)','#ff7f0e')]: plt.plot(x,[r[n]['valid_count'] for r in rows],marker='o',label=label,color=color)
plt.axhline(result['qgd_valid_count'],color='#1f77b4',linestyle='--',label=f"QGD ({result['qgd_valid_count']} valid solutions)");plt.xticks(x);plt.xlabel('Circuit depth p');plt.ylabel('Valid maximum independent sets in Top-12');plt.title('Valid-solution count by depth on G(10,0.1)');plt.grid(True,alpha=.3);plt.legend();plt.tight_layout();plt.savefig(Path(__file__).resolve().parents[1]/'paper'/'figures'/'G10_01_valid_counts_by_depth.png',dpi=220);plt.close()
print('saved',out/'G10_01_layer_valid_counts.json')
