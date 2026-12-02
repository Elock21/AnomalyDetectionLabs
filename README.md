L1

E1

Red ones are anomalies and blue ones are noramal data


E2

The ROC curve does not change when the value of the contamination differs i also added randomstate = 42 to keep the data constant so i can observe if the curve changes

E3

The Z-score is a good algorithm to identify the anomalies that are further from the normal data but it kinda gives false positives at the edge of the normal data "cluster"(not so much a cluster because of the representation in a straight line) so it misses the closer anomalies and it being unidimenisonal it is repesented in a straight line ( only on one axis)

E4

The multidimensional Z-score has the same limitation as the unidimeniosnal one, it detects well the anomalies that are far from the center of the normal data, it also misses anomalies inside it and produces false positives at the edge of normal data cluster, the balanced accuracy = 0.7333333333333334

L2

E1

Points with high variance on x (far from the others on the x axis) get the highest leverage scores. Points with high variance only on y are not marked as high leverage because leverage only looks at x, not at y. In 2D it is the same, the points far away in the (x1, x2) plane get the highest scores

E2

Red ones are anomalies and blue ones are normal data. With a small n_neighbors KNN misses the small groups of anomalies that are close to each other (they are neighbours to each other so they look normal), with a bigger n_neighbors it finds them better,
n_neighbors = 1  -> balanced accuracy train = 0.5,   test = 0.904
n_neighbors = 5  -> balanced accuracy train = 0.963, test = 1.0
n_neighbors = 20 -> balanced accuracy train = 0.988, test = 1.0
n_neighbors = 50 -> balanced accuracy train = 0.988, test = 1.0

From n_neighbors = 20 the results don't get better anymore. The test is easier than the train (1.0) because it has fewer points, so there are fewer anomalies close to each other

E3

KNN only looks at distance so it marks as anomalies almost only points from the big spread cluster and almost nothing from the small dense one. LOF compares each point with the density of its neighbours so it finds anomalies in both clusters, also on the edge of the dense one

E4

I used the cardio dataset and made 10 KNN models with n_neighbors from 30 to 120. The balanced accuracy gets better when n_neighbors gets bigger and stops growing around 80-90

n_neighbors = 30  -> BA train = 0.707, test = 0.674
n_neighbors = 40  -> BA train = 0.716, test = 0.686
n_neighbors = 50  -> BA train = 0.725, test = 0.715
n_neighbors = 60  -> BA train = 0.725, test = 0.724
n_neighbors = 70  -> BA train = 0.734, test = 0.743
n_neighbors = 80  -> BA train = 0.748, test = 0.752
n_neighbors = 90  -> BA train = 0.752, test = 0.752
n_neighbors = 100 -> BA train = 0.752, test = 0.752
n_neighbors = 110 -> BA train = 0.748, test = 0.753
n_neighbors = 120 -> BA train = 0.752, test = 0.764

Then I normalized the scores of all 10 models and combined them:
average      -> BA train = 0.73 
maximization -> BA train = 0.752

Maximization is a bit better than average here because the models with small n_neighbors are weaker and they pull the average down, while the maximum is decided mostly by the better models. The ensemble is not better than the best single model, but you don't need to know in advance which n_neighbors is the best


L3

E1

The points in the middle (where the normal data is) are blue and the ones in the corners are red. I used bins = 3, 10, 50, 200 so the difference is easier to see. With 3 bins the map is made of big blocks because every bin is wide, so all the points in the same stripe get the same score and the blue zone is very big. With 10 and 50 bins the blue zone gets smaller and more round, closer to the real normal data around (0, 0). With 200 bins it gets noisy, a lot of bins are almost empty so even points close to the middle get a low score (red/orange) and the map looks random. So too few bins = too rough, too many bins = too noisy

E2

IForest finds the two clusters (blue) but it has artifacts: there are lighter horizontal and vertical bands going through the clusters because IForest only cuts parallel to the x and y axes, so points that have the same x or y as a cluster get a lower anomaly score even if they are far from the data

DIF doesn't have these straight artifacts, the map is smooth, but it marks as normal a whole diagonal band in the direction of the two clusters, even far away from them. Changing the number of neurons almost doesn't change anything because the networks in DIF are random.

LODA looks strange: the red points are between the clusters and the points far away are blue. This is because in 2D pyod LODA projects only on the x axis or only on the y axis, and on each axis the data is 2 bumps with a gap between them, so the gap (x or y around 5) gets a low density. 

In 3D it is the same thing but it is harder to see in the pictures

E3

I used the shuttle dataset (49097 samples, 9 features, contamination = 0.072) with 40% test and computed the mean BA and ROC AUC for 10 different train test splits

IForest -> mean BA = 0.971, mean AUC = 0.997
LODA    -> mean BA = 0.598, mean AUC = 0.574
DIF     -> mean BA = 0.817, mean AUC = 0.971

IForest is the best and it is almost the same on every split, the anomalies in shuttle are far from the normal data on single features so the axis parallel cuts find them easily. DIF ranks the points well (AUC 0.97) but the BA is lower so the threshold doesn't cut in the right place, and it is much slower. LODA is very unstable, the AUC goes from 0.086 to 0.97 depending on the split, because it uses random projections and only 10 bins by default, so a lot of anomalies fall in the same bin as the normal data and look normal. When the AUC is under 0.5 it means LODA gives the anomalies lower scores than the normal points

samples = 49097 | features = 9 | contamination = 0.072
split 0 | IForest BA=0.982 AUC=0.998 | LODA BA=0.477 AUC=0.086 | DIF BA=0.86 AUC=0.978
split 1 | IForest BA=0.952 AUC=0.996 | LODA BA=0.599 AUC=0.348 | DIF BA=0.837 AUC=0.972
split 2 | IForest BA=0.976 AUC=0.998 | LODA BA=0.599 AUC=0.425 | DIF BA=0.794 AUC=0.971
split 3 | IForest BA=0.975 AUC=0.998 | LODA BA=0.488 AUC=0.735 | DIF BA=0.808 AUC=0.97
split 4 | IForest BA=0.979 AUC=0.998 | LODA BA=0.467 AUC=0.509 | DIF BA=0.787 AUC=0.97
split 5 | IForest BA=0.972 AUC=0.996 | LODA BA=0.632 AUC=0.853 | DIF BA=0.763 AUC=0.959
split 6 | IForest BA=0.961 AUC=0.997 | LODA BA=0.888 AUC=0.97 | DIF BA=0.804 AUC=0.971
split 7 | IForest BA=0.966 AUC=0.996 | LODA BA=0.552 AUC=0.321 | DIF BA=0.779 AUC=0.96
split 8 | IForest BA=0.978 AUC=0.995 | LODA BA=0.631 AUC=0.742 | DIF BA=0.894 AUC=0.98
split 9 | IForest BA=0.973 AUC=0.997 | LODA BA=0.652 AUC=0.752 | DIF BA=0.84 AUC=0.974

L4

E1

OCSVM linear -> BA test = 0.983, AUC test = 1.0
OCSVM rbf    -> BA test = 0.98,  AUC test = 1.0
DeepSVDD     -> BA test = 0.854, AUC test = 0.962

Both OCSVM kernels work almost perfect because the normal data is one small cluster in the corner and the anomalies are spread around it, so even a straight plane (linear) can separate them. DeepSVDD is worse, it marks some far anomalies as normal and some edge points of the cluster as anomalies, because with only 300 points the network doesn't learn the sphere around the data so well

E2

contamination train = 0.096
best params -> kernel = rbf, gamma = 0.001, nu = 0.2
best BA (cross-validation on train) = 0.868
BA test = 0.868

The grid search picked rbf with a small gamma, so the border around the normal data is smooth and not too tight. The best nu (0.2) is bigger than the real contamination (0.096), so the model marks more points as anomalies, which catches more real anomalies and gives a better balanced accuracy. The BA on test is the same as in cross-validation so the model doesn't overfit, and it is better than the KNN ensemble from L2 E4 (0.752)

 E3

shuttle dataset, 50% test, contamination = 0.072

OCSVM rbf                -> BA = 0.975, AUC = 0.991
DeepSVDD [16, 8]         -> BA = 0.852, AUC = 0.961
DeepSVDD [32, 16]        -> BA = 0.855, AUC = 0.925
DeepSVDD [64, 32]        -> BA = 0.732, AUC = 0.95
DeepSVDD [128, 64, 32]   -> BA = 0.499, AUC = 0.391

OCSVM is the best. For DeepSVDD the small networks work best, and the bigger the network the worse the results. The biggest one ([128, 64, 32]) fails completely (BA = 0.5, like guessing), because a big network can map all the points, anomalies included, to almost the same spot near the center of the sphere, so it can't tell them apart anymore
