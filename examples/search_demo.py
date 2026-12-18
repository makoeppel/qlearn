"""Hardware-aware model search across native, tree (conifer) and NN (HGQ2 / qkeras-v3) families."""
from sklearn.datasets import make_classification
import qlearn

X, y = make_classification(3000, 8, n_informative=6, n_redundant=0, n_classes=3, n_clusters_per_class=1,
                           random_state=0)
print("available families:", qlearn.list_families("classify"))
res = qlearn.search(X, y, input_type="ap_fixed<12,4>", n_trials=60, budget={"luts": 20000, "latency": 20},
                    cost_metric="lut_eq", qat_epochs=40, nn_epochs=30)
print(res.table())
best = res.best(luts=3000)
print("best under 3000 LUTs:", best.family, best.score, best.cost)
if hasattr(best.model, "export"):
    best.model.export("vhdl" if best.family not in ("hgq2_mlp",) else "hls", "out/best")
