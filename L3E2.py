import warnings
import numpy as np
from sklearn.datasets import make_blobs
from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA
from pyod.utils.utility import standardizer
from matplotlib import pyplot

np.random.seed(42)
contamination = 0.02

# diferite valori pentru neuronii din DIF si bin-urile din LODA
settings = [([16, 8], 5), ([64, 32], 20), ([500, 100], 100)]


def plot_all(X_train, X_test, title):
    dim = X_train.shape[1]

    # normalizare (media 0, varianta 1) - important pentru DIF (tanh)
    X_train_n, X_test_n = standardizer(X_train, X_test)

    # o singura fereastra: 3 randuri (setari) x 3 coloane (modele)
    fig = pyplot.figure(figsize=(18, 15))

    for row, (neurons, bins) in enumerate(settings):
        models = [
            ('IForest', IForest(contamination=contamination, random_state=42)),
            ('DIF ' + str(neurons), DIF(contamination=contamination,
                                        hidden_neurons=neurons, random_state=42)),
            ('LODA bins=' + str(bins), LODA(contamination=contamination, n_bins=bins)),
        ]

        for col, (name, clf) in enumerate(models):
            # ascundem warning-urile de la torch (pin_memory, nu avem GPU)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                clf.fit(X_train_n)
                scores = clf.decision_function(X_test_n)   # scor mare = anomalie

            pos = row * 3 + col + 1
            # desenam cu coordonatele originale
            if dim == 2:
                ax = fig.add_subplot(3, 3, pos)
                sc = ax.scatter(X_test[:, 0], X_test[:, 1], c=scores,
                                cmap='coolwarm', s=10)
            else:
                ax = fig.add_subplot(3, 3, pos, projection='3d')
                sc = ax.scatter(X_test[:, 0], X_test[:, 1], X_test[:, 2],
                                c=scores, cmap='coolwarm', s=10)
            ax.set_title(name)
            fig.colorbar(sc, ax=ax)

    fig.suptitle(title)
    fig.tight_layout()


# ---------- 2D ----------
X_train, _ = make_blobs(n_samples=[500, 500], n_features=2,
                        centers=[(10, 0), (0, 10)], cluster_std=1, random_state=42)
X_test = np.random.uniform(-10, 20, size=(1000, 2))
plot_all(X_train, X_test, '2D')

# ---------- 3D ----------
X_train, _ = make_blobs(n_samples=[500, 500], n_features=3,
                        centers=[(0, 10, 0), (10, 0, 10)], cluster_std=1, random_state=42)
X_test = np.random.uniform(-10, 20, size=(1000, 3))
plot_all(X_train, X_test, '3D')

# ambele ferestre apar odata, la final
pyplot.show()