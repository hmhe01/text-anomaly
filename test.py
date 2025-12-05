
import sys
import getopt
import string
import itertools
import numpy as np
import pandas as pd

from collections import Counter
from sklearn.neighbors import NearestNeighbors


def main():
	X = [[1, 1], [2, 1], [3, 1], [5, 1], [7, 1], [10, 1]]
	knn = NearestNeighbors(n_neighbors=3, algorithm='ball_tree', metric='euclidean').fit(X)
	distances, indices = knn.kneighbors(X)
	print(distances)
	r_dist, r_idx = knn.radius_neighbors([[1, 1]], 2)
	print(r_dist)

if __name__ == '__main__':
    main()
