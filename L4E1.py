import warnings
import numpy as np
from pyod.utils.data import generate_data
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from matplotlib import pyplot

contamination = 0.15

X_train, X_test, y_train, y_test = generate_data(
    n_train=300,
    n_test=200,
    n_features=3,
    contamination=contamination,
    random_state=42
    )

models = [
    ('OCSVM linear', OCSVM(kernel='linear', contamination=contamination)),
    ('OCSVM rbf', OCSVM(kernel='rbf', contamination=contamination)),
    ('DeepSVDD', DeepSVDD(n_features=3, contamination=contamination,
                          epochs=50, verbose=0, random_state=42)),
]

for name, clf in models:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        clf.fit(X_train)
        y_train_pred = clf.labels_                  # predictii pe train
        y_test_pred = clf.predict(X_test)           # predictii pe test
        scores = clf.decision_function(X_test)      # scor mare = anomalie

    ba = balanced_accuracy_score(y_test, y_test_pred)
    auc = roc_auc_score(y_test, scores)
    print(name, "| BA test =", round(ba, 3), "| AUC test =", round(auc, 3))

    # 4 subplot-uri 3D: ground truth / predictii, pentru train si test
    fig = pyplot.figure(figsize=(12, 10))
    plots = [
        (X_train, y_train, 'Train - ground truth'),
        (X_train, y_train_pred, 'Train - predicted'),
        (X_test, y_test, 'Test - ground truth'),
        (X_test, y_test_pred, 'Test - predicted'),
    ]
    for i, (X, labels, title) in enumerate(plots):
        ax = fig.add_subplot(2, 2, i + 1, projection='3d')
        ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=labels, cmap='coolwarm', s=10)
        ax.set_title(title)

    fig.suptitle(name + ' (BA test = ' + str(round(ba, 3)) +
                 ', AUC = ' + str(round(auc, 3)) + ')')
    fig.tight_layout()

# toate cele 3 ferestre apar odata
pyplot.show()