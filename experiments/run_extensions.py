"""Exact validation for the network-flow and 0-1 knapsack extensions."""
from pathlib import Path
import json
import networkx as nx


def max_flow_case():
    g = nx.DiGraph()
    g.add_edge('s','a',capacity=3); g.add_edge('s','b',capacity=2)
    g.add_edge('a','b',capacity=1); g.add_edge('a','t',capacity=2)
    g.add_edge('b','t',capacity=3)
    value, flow = nx.maximum_flow(g, 's', 't')
    conservation = all((node in ('s','t')) or sum(flow[u][node] for u in flow if node in flow[u]) == sum(flow[node].values()) for node in g)
    capacity_ok = all(flow[u][v] <= data['capacity'] for u,v,data in g.edges(data=True))
    return {'problem':'network_max_flow','max_flow':int(value),'flow_conservation':conservation,'capacity_constraints':capacity_ok,'flow':flow}


def knapsack_case():
    weights=[1,1,1,4,2]; values=[8,4,5,6,9]; capacity=5
    candidates=[]
    for mask in range(1 << len(weights)):
        chosen=[i for i in range(len(weights)) if mask & (1 << i)]
        weight=sum(weights[i] for i in chosen)
        if weight <= capacity:
            candidates.append((sum(values[i] for i in chosen), weight, chosen))
    best, weight, chosen=max(candidates, key=lambda item: (item[0], -item[1]))
    return {'problem':'0_1_knapsack','capacity':capacity,'best_value':int(best),'chosen_items':chosen,'weight':sum(weights[i] for i in chosen),'capacity_violation':sum(weights[i] for i in chosen)>capacity}


def main():
    result={'network_max_flow':max_flow_case(),'knapsack':knapsack_case()}
    out=Path(__file__).resolve().parents[1]/'results'/'raw'/'extensions';out.mkdir(parents=True,exist_ok=True)
    (out/'extension_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
