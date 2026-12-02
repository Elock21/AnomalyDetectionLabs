from sklearn.datasets import make_blobs
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from matplotlib import pyplot

contamination = 0.07

# 2 clustere: 200 puncte dense si 100 puncte imprastiate
X, _ = make_blobs(
    n_samples=[200, 100],
    n_features=2,
    centers=[(-10, -10), (10, 10)],
    cluster_std=[2, 6],
    random_state=42
    )

for k in [5, 10, 20, 50]:
    knn = KNN(contamination=contamination, n_neighbors=k)
    knn.fit(X)
    lof = LOF(contamination=contamination, n_neighbors=k)
    lof.fit(X)

    # labels_ = predictiile pe datele de antrenare (1 = outlier, 0 = inlier)
    y_knn = knn.labels_
    y_lof = lof.labels_

    print("n_neighbors =", k,
          "| outliers KNN in clusterul dens =", y_knn[:200].sum(),
          "| in clusterul rar =", y_knn[200:].sum(),
          "|| outliers LOF in clusterul dens =", y_lof[:200].sum(),
          "| in clusterul rar =", y_lof[200:].sum())

    fig, axes = pyplot.subplots(1, 2, figsize=(12, 6))

    axes[0].scatter(X[:, 0], X[:, 1], c=y_knn, cmap='coolwarm')
    axes[0].set_title('KNN')

    axes[1].scatter(X[:, 0], X[:, 1], c=y_lof, cmap='coolwarm')
    axes[1].set_title('LOF')

    fig.suptitle('n_neighbors = ' + str(k))
    pyplot.tight_layout()
    pyplot.show()