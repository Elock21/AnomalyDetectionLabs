import warnings
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from pyod.models.iforest import IForest
from pyod.models.loda import LODA
from pyod.models.dif import DIF
from pyod.utils.utility import standardizer

data = loadmat('shuttle.mat')
X = data['X']
y = data['y'].ravel()

contamination = y.mean()   # rata reala de anomalii (~0.07)
print("samples =", X.shape[0], "| features =", X.shape[1],
      "| contamination =", round(contamination, 3))

names = ['IForest', 'LODA', 'DIF']
ba = {name: [] for name in names}
auc = {name: [] for name in names}

n_splits = 10   # pune 2 ca sa testezi rapid

for split in range(n_splits):
    np.random.seed(split)

    # 40% din date pentru test, impartire stratificata
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=split, stratify=y)

    # normalizare cu media si varianta din train
    X_train, X_test = standardizer(X_train, X_test)

    models = {
        'IForest': IForest(contamination=contamination, random_state=split),
        'LODA': LODA(contamination=contamination),
        'DIF': DIF(contamination=contamination, random_state=split),
    }

    line = "split " + str(split)
    for name in names:
        clf = models[name]

        # ascundem warning-urile de la torch (pin_memory, nu avem GPU)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            clf.fit(X_train)
            y_pred = clf.predict(X_test)              # 0 / 1
            scores = clf.decision_function(X_test)    # scor mare = anomalie

        ba[name].append(balanced_accuracy_score(y_test, y_pred))
        auc[name].append(roc_auc_score(y_test, scores))

        line += " | " + name + " BA=" + str(round(ba[name][-1], 3)) + \
                " AUC=" + str(round(auc[name][-1], 3))
    print(line)

print()
print("Media pe", n_splits, "split-uri:")
for name in names:
    print(name, "| mean BA =", round(np.mean(ba[name]), 3),
          "| mean AUC =", round(np.mean(auc[name]), 3))