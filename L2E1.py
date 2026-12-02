import numpy as np
from matplotlib import pyplot

np.random.seed(42)

a = 2
b = 1
n = 30          # puncte pentru fiecare tip
k = 10          # de cate ori cresc varianta la "high variance"
noise_params = [(0, 0.1), (1, 0.5), (2, 2)]    # (mu, sigma^2)
colors = ['blue', 'green', 'orange', 'red']
names = ['regular', 'high var x', 'high var y', 'high var x and y']

fig, axes = pyplot.subplots(2, 3, figsize=(15, 8))

for j, (mu, sigma2) in enumerate(noise_params):
    # varianta pe x si varianta zgomotului pentru fiecare dintre cele 4 tipuri
    var_x = [1, k, 1, k]
    var_e = [sigma2, sigma2, k * sigma2, k * sigma2]

    x = np.concatenate([np.random.normal(0, np.sqrt(v), n) for v in var_x])
    noise = np.concatenate([np.random.normal(mu, np.sqrt(v), n) for v in var_e])
    y = a * x + b + noise
    types = np.repeat([0, 1, 2, 3], n)

    # matricea de design (coloana de 1 pentru termenul liber b)
    X = np.column_stack((x, np.ones(len(x))))

    # hat matrix si leverage scores = diagonala ei
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    leverage = np.diag(H)
    print("mu =", mu, "sigma2 =", sigma2, "| suma leverage =", leverage.sum())

    # cele mai mari 5 leverage scores
    top = np.argsort(leverage)[-5:]

    # grafic sus: datele
    for t in range(4):
        axes[0, j].scatter(x[types == t], y[types == t], c=colors[t], label=names[t])
    axes[0, j].scatter(x[top], y[top], s=250, facecolors='none',
                       edgecolors='black', linewidths=2, label='top leverage')
    axes[0, j].set_title('mu = ' + str(mu) + ', sigma^2 = ' + str(sigma2))
    axes[0, j].set_xlabel('x')
    axes[0, j].set_ylabel('y')

    # grafic jos: leverage score pentru fiecare punct
    axes[1, j].scatter(range(len(x)), leverage, c=[colors[t] for t in types])
    axes[1, j].scatter(top, leverage[top], s=250, facecolors='none',
                       edgecolors='black', linewidths=2)
    axes[1, j].axhline(2 * 2 / len(x), linestyle='--', color='gray', label='2p/n')
    axes[1, j].set_xlabel('point index')
    axes[1, j].set_ylabel('leverage score')

axes[0, 0].legend()
axes[1, 0].legend()
pyplot.tight_layout()
pyplot.show()