"""Net-index clusters of singularities: singularities closer than rho (single linkage, Euclidean) form one cluster;
a cluster's net index is the sum of its indices. Reports, per rho, the clusters with a non-zero net index and the sum
of |net| (in quarters). Dipoles (+1/4 next to -1/4 within rho) cancel: below the quad size they do not survive
extraction. python -I sing_clusters_v01.py <field dir> [rho_mm,...]"""
import json
import sys

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

S = json.load(open(sys.argv[1] + "/singularities.json"))["singularities"]
rhos = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,2,5,10,20,40").split(",")]
P = np.array([s["position"] for s in S]).reshape(-1, 3)
I = np.array([s["index4"] for s in S])
res = {"singularities": len(S), "sum_abs_quarters": int(np.abs(I).sum()), "net_quarters": int(I.sum()), "rho": {}}
for r in rhos:
    if len(P) == 0:
        break
    pairs = cKDTree(P).query_pairs(r / 1000.0, output_type="ndarray")
    from scipy.sparse import coo_matrix
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
    n, lab = connected_components(g, directed=False)
    net = np.bincount(lab, weights=I, minlength=n).round().astype(int)
    res["rho"]["%g mm" % r] = {"clusters": int(n), "nonzero_clusters": int((net != 0).sum()), "sum_abs_net_quarters": int(np.abs(net).sum())}
print(json.dumps(res))
