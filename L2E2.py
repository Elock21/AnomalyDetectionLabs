from pyod.utils.data import generate_data_clusters
from pyod.models.knn import KNN
from sklearn.metrics import confusion_matrix
from matplotlib import pyplot

contamination = 0.1

X_train, X_test, Y_train, Y_test = generate_data_clusters(
    n_train=400,
    n_test=200,
    n_clusters=2,
    n_features=2,
    contamination=contamination,
    random_state=42
    )

for k in [1, 5, 20, 50]:
    # model cu parametri impliciti, except contamination si n_neighbors
    clf = KNN(contamination=contamination, n_neighbors=k)
    clf.fit(X_train)

    # predictii (pyod: 1 = outlier, 0 = inlier)
    Y_train_pred = clf.predict(X_train)
    Y_test_pred = clf.predict(X_test)

    # balanced accuracy pe train si pe test
    tn, fp, fn, tp = confusion_matrix(Y_train, Y_train_pred).ravel()
    ba_train = (tp / (tp + fn) + tn / (tn + fp)) / 2

    tn, fp, fn, tp = confusion_matrix(Y_test, Y_test_pred).ravel()
    ba_test = (tp / (tp + fn) + tn / (tn + fp)) / 2

    print("n_neighbors =", k,
          "| balanced accuracy train =", round(ba_train, 3),
          "| test =", round(ba_test, 3))

    # 4 subplot-uri: ground truth / predictii, pentru train si test
    fig, axes = pyplot.subplots(2, 2, figsize=(10, 8))

    axes[0, 0].scatter(X_train[:, 0], X_train[:, 1], c=Y_train, cmap='coolwarm')
    axes[0, 0].set_title('Train - ground truth')

    axes[0, 1].scatter(X_train[:, 0], X_train[:, 1], c=Y_train_pred, cmap='coolwarm')
    axes[0, 1].set_title('Train - predicted')

    axes[1, 0].scatter(X_test[:, 0], X_test[:, 1], c=Y_test, cmap='coolwarm')
    axes[1, 0].set_title('Test - ground truth')

    axes[1, 1].scatter(X_test[:, 0], X_test[:, 1], c=Y_test_pred, cmap='coolwarm')
    axes[1, 1].set_title('Test - predicted')

    fig.suptitle('KNN, n_neighbors = ' + str(k) +
                 ' (balanced acc. test = ' + str(round(ba_test, 3)) + ')')
    pyplot.tight_layout()
    pyplot.show()
    
