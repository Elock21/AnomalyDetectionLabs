import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.utils.utility import standardizer
from pyod.models.combination import average, maximization

data = loadmat('cardio.mat')
X = data['X']
y = data['y'].ravel()

contamination = y.mean()   # rata reala de anomalii 
print("contamination =", round(contamination, 3))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

# normalizare (media 0, varianta 1), parametrii calculati doar cu train
X_train, X_test = standardizer(X_train, X_test)

model_type = 'KNN'   # schimba in 'LOF' pentru celalalt ensemble
neighbors = np.linspace(30, 120, 10).astype(int)   # 30, 40, ..., 120

train_scores = np.zeros((X_train.shape[0], len(neighbors)))
test_scores = np.zeros((X_test.shape[0], len(neighbors)))

for i, k in enumerate(neighbors):
    if model_type == 'KNN':
        clf = KNN(contamination=contamination, n_neighbors=k)
    else:
        clf = LOF(contamination=contamination, n_neighbors=k)
    clf.fit(X_train)

    ba_train = balanced_accuracy_score(y_train, clf.labels_)
    ba_test = balanced_accuracy_score(y_test, clf.predict(X_test))
    print(model_type, "n_neighbors =", k,
          "| BA train =", round(ba_train, 3),
          "| BA test =", round(ba_test, 3))

    # salvam scorurile pentru ensemble
    train_scores[:, i] = clf.decision_scores_
    test_scores[:, i] = clf.decision_function(X_test)

# normalizam scorurile (fiecare model cu scara lui)
train_scores_norm, test_scores_norm = standardizer(train_scores, test_scores)

for name, combine in [('average', average), ('maximization', maximization)]:
    train_final = combine(train_scores_norm)
    test_final = combine(test_scores_norm)

    # pragul = cuantila (1 - contamination) din scorurile de train
    threshold = np.quantile(train_final, 1 - contamination)

    y_train_pred = (train_final > threshold).astype(int)
    y_test_pred = (test_final > threshold).astype(int)

    print(name,
          "| threshold =", round(threshold, 3),
          "| BA train =", round(balanced_accuracy_score(y_train, y_train_pred), 3),
          "| BA test =", round(balanced_accuracy_score(y_test, y_test_pred), 3))