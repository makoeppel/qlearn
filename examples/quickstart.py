"""Quantize a few sklearn models, compare PTQ vs QAT, export firmware."""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from qlearn import QModel, QConfig, QATConfig

X, y = make_classification(3000, 10, n_informative=6, n_redundant=0, n_classes=3, n_clusters_per_class=1,
                           random_state=3)
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
cfg = QConfig(input_type="ap_fixed<10,4>", weight_bits=3, act_bits=10)

for est in (LogisticRegression(max_iter=1000), GaussianNB(), SVC(C=3)):
    pipe = make_pipeline(StandardScaler(), est)
    flt = pipe.fit(Xtr, ytr).score(Xte, yte)
    ptq = QModel(pipe, cfg).fit(Xtr, ytr)
    qat = QModel(pipe, cfg, qat=QATConfig(epochs=60)).fit(Xtr, ytr)
    print(f"{type(est).__name__:20s} float {flt:.3f}  PTQ {ptq.score(Xte, yte):.3f}  QAT {qat.score(Xte, yte):.3f}  "
          f"{qat.cost()}")

qm = QModel(make_pipeline(StandardScaler(), GaussianNB()), cfg, qat=True).fit(Xtr, ytr)
print(qm.summary())
for backend in ("c", "hls", "vhdl"):
    print(backend, qm.export(backend, f"out/gnb_{backend}"))
