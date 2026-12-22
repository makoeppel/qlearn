# shared by both scripts (not counted): the hls4ml jet-tagging data, standardized, 80/20 split
import os
import numpy as np
from sklearn.datasets import fetch_openml, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load():
    if os.environ.get("QUICK"):  # synthetic stand-in of the same shape, for a quick test run
        X, y = make_classification(4000, 16, n_informative=10, n_classes=5, random_state=0)
    else:
        X, y = fetch_openml(data_id=42468, return_X_y=True, as_frame=False)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    y = LabelEncoder().fit_transform(y)
    return train_test_split(X, y, test_size=0.2, random_state=0)
