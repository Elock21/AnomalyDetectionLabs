import warnings
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from pyod.utils.utility import standardizer

data = loadmat('shuttle.mat')
X = data['X']
y = data['y'].ravel()

contamination = y.mean()
print("contamination =", round(contamination, 3))

# 50% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42, stratify=y)

X_train, X_test = standardizer(X_train, X_test)
n_features = X_train.shape[1]


def evaluate(name, clf):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        clf.fit(X_train)
        y_pred = clf.predict(X_test)
        scores = clf.decision_function(X_test)

    ba = balanced_accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, scores)
    print(name, "| BA =", round(ba, 3), "| AUC =", round(auc, 3))


# OCSVM
evaluate('OCSVM rbf', OCSVM(kernel='rbf', contamination=contamination))

# DeepSVDD cu diferite arhitecturi (neuronii din straturile ascunse)
architectures = [[16, 8], [32, 16], [64, 32], [128, 64, 32]]

for arch in architectures:
    print("building DeepSVDD", arch)
    clf = DeepSVDD(n_features=n_features, hidden_neurons=arch,
                   contamination=contamination, epochs=20,
                   verbose=0, random_state=42)
    evaluate('DeepSVDD ' + str(arch), clf)