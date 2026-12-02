import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics import balanced_accuracy_score

data = loadmat('cardio.mat')
X = data['X']
y = data['y'].ravel()          # format pyod: 1 = anomalie, 0 = normal

# 40% train, 60% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.4, random_state=42, stratify=y)

# conversie pyod -> sklearn: 1 (anomalie) -> -1, 0 (normal) -> 1
y_train_sk = -2 * y_train + 1
y_test_sk = -2 * y_test + 1

contamination = y_train.mean()
print("contamination train =", round(contamination, 3))

# pipeline: standardizare + OneClassSVM
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('ocsvm', OneClassSVM()),
])

nus = [0.01, 0.05, contamination, 0.2, 0.5]
gammas = ['scale', 'auto', 0.001, 0.01, 0.1, 1]

param_grid = [
    {'ocsvm__kernel': ['linear'], 'ocsvm__nu': nus},                 # linear nu are gamma
    {'ocsvm__kernel': ['rbf', 'sigmoid'], 'ocsvm__gamma': gammas, 'ocsvm__nu': nus},
]

grid = GridSearchCV(
    pipe,
    param_grid,
    scoring='balanced_accuracy',
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1
    )
grid.fit(X_train, y_train_sk)

print("best params =", grid.best_params_)
print("best BA (cross-validation pe train) =", round(grid.best_score_, 3))

# best_estimator_ e deja antrenat pe tot train-ul cu parametrii cei mai buni
y_test_pred = grid.best_estimator_.predict(X_test)
print("BA test =", round(balanced_accuracy_score(y_test_sk, y_test_pred), 3))