import numpy as np
from sklearn.datasets import make_blobs
from matplotlib import pyplot

np.random.seed(42)

# date de antrenare: 500 puncte dintr-o normala standard centru (0,0)
X_train, _ = make_blobs(n_samples=500, n_features=2, centers=[(0, 0)],
                        cluster_std=1.0, random_state=42)

# date de test: 500 puncte uniforme in [-3, 3] x [-3, 3]
X_test = np.random.uniform(-3, 3, size=(500, 2))

# 5 vectori de proiectie aleatori, normalizati la lungime 1
n_proj = 5
proj = np.random.multivariate_normal([0, 0], np.eye(2), n_proj)
proj = proj / np.linalg.norm(proj, axis=1, keepdims=True)


def loda_score(X_train, X_test, proj, bins):
    scores = np.zeros(X_test.shape[0])
    for w in proj:
        # proiectam punctele pe dreapta data de w (1D)
        p_train = X_train @ w
        p_test = X_test @ w

        # range mai mare decat valorile proiectate
        low = min(p_train.min(), p_test.min()) - 1
        high = max(p_train.max(), p_test.max()) + 1

        counts, edges = np.histogram(p_train, bins=bins, range=(low, high))
        probs = counts / counts.sum()   # probabilitatea fiecarui bin

        # in ce bin cade fiecare punct de test
        idx = np.digitize(p_test, edges) - 1
        idx = np.clip(idx, 0, bins - 1)

        scores += probs[idx]

    # media probabilitatilor: probabilitate mica = anomalie
    return scores / len(proj)


fig, axes = pyplot.subplots(2, 2, figsize=(10, 9))

for ax, bins in zip(axes.ravel(), [3, 10, 50, 200]):
    scores = loda_score(X_train, X_test, proj, bins)
    # coolwarm_r: rosu = probabilitate mica (anomalie), albastru = normal
    sc = ax.scatter(X_test[:, 0], X_test[:, 1], c=scores, cmap='coolwarm_r')
    ax.set_title('bins = ' + str(bins))
    fig.colorbar(sc, ax=ax)

fig.suptitle('LODA simplu - media probabilitatilor (rosu = anomalie)')
pyplot.tight_layout()
pyplot.show()