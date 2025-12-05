
import sys
import getopt
import string
import itertools
import numpy as np
import pandas as pd

from collections import Counter
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import precision_score, recall_score

def load_data():
	argv = sys.argv[1:]

	for idx, c in enumerate(argv):
		if c == '--input_path':
			input_path = argv[idx+1]
		elif c == '--output_path':
			output_path = argv[idx+1]
		elif c == '-k':
			k = int(argv[idx+1])
		elif c == '-cutoff':
			cutoff = float(argv[idx+1])

	data = pd.read_csv(input_path, header=None).iloc[:,1:]
	y_true = np.loadtxt('conn100K_anomaly.csv', dtype='float', delimiter=",")

	return data, y_true[:,1], k, cutoff, output_path

def LOF(X, k, cutoff):
	knn = NearestNeighbors(n_neighbors=k+1, algorithm='_tree', metric='euclidean').fit(X)
	distances, indices = knn.kneighbors(X)
	Vkx = distances[:,k]

	Lk = {}
	Dist = {}
	ARk = {}
	for i, row in X.iterrows():
		r_dist, r_idx = knn.radius_neighbors([row], Vkx[i]+0.000001)
		Lk[i] = r_idx[0]
		Dist[i] = r_dist[0]
		Rx = 0
		for idx, j in enumerate(Lk[i]):
			if j != i:
				Rx += max(Dist[i][idx], Vkx[j])
		ARk[i] = Rx/(len(Lk[i])-1)

	output = np.zeros((len(X),2))

	for i in range(len(X)):
		output[i][0] = i+1
		fac = 0
		for y in Lk[i]:
			if y != i:
				if (ARk[y] != 0):
					fac += ARk[i]/ARk[y]
				elif (ARk[y] == 0 and ARk[i] == 0):
					fac += 1.0
				elif (ARk[y] == 0 and ARk[i] != 0):
					fac == 1000*(len(Lk[i])-1)
					break
		if fac/(len(Lk[i])-1) > cutoff:
			output[i][1] = 1.0
	return output

def evaluate(y_true, y_pred):
	precision = precision_score(y_true, y_pred)
	recall = recall_score(y_true, y_pred)
	return precision, recall


def main():
	X, y_true, k, cutoff, output_path = load_data()
	output = LOF(X, k, cutoff)
	# np.savetxt(output_path, output, delimiter=",", fmt='%0.0f')
	# precision, recall = evaluate(y_true, output[:,1])
	# print("precision: ", precision)
	# print("recall: ", recall)

if __name__ == '__main__':
    main()
