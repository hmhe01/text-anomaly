
import sys
import os
import zlib
import time
import hashlib
import random
import string
import itertools
import numpy as np
import pandas as pd
from operator import xor

from collections import Counter, defaultdict

def init_hash(nperm):
    randInt = np.zeros(nperm).astype(int)
    for i in range(nperm):
        random.seed(i)
        randInt[i] = int(random.getrandbits(32))
    return randInt

def xor_hash(randInt, r):
    return int((r ^ randInt))

def randCoef(k):
    maxID = 2**32-1
    randList = []
    random.seed(4444)

    while k > 0:
        randIndex = random.randint(0, maxID) 
        while randIndex in randList:
            randIndex = random.randint(0, maxID) 
        randList.append(randIndex)
        k -= 1
    
    return randList

def minhash(shingles, nperm):
    p = 4294967311
    A = randCoef(nperm)
    B = randCoef(nperm)
    signature = []
    # randInt = init_hash(nperm)

    for i in range(0, nperm):
        temp = p + 1
        # first = hash(shingles[0])
        # signatures[i] = first
        # signature.append(first)
        for r in shingles:
            # h = xor_hash(randInt[i], first) % hc
            h = (A[i] * r + B[i]) % p
            if h < temp:
                temp = h
        signature.append(temp)
    return np.array(signature)

def load_signiture(root, nperm=20):
    k = 3
    signatures = []

    for path, dirs, files in os.walk(root):
        for f in sorted(files, key=lambda x: int(x[ : -4])):
            doc_id = f[:-4]
            print("Evaluating doc ", doc_id)
            with open(os.path.join(root, f), 'r') as doc:
                data = doc.read().replace("\n", " ")
                table = str.maketrans("", "", string.punctuation)
                words = data.translate(table).split()
                shingles = []
                for index in range(0, len(words) - k + 1):
                    shingle = words[index] + " " + words[index + 1] + " " + words[index + 2]
                    crc = zlib.crc32(shingle.encode()) & 0xffffffff
                    shingles.append(crc)
                signature = minhash(shingles, nperm)
            signatures.append(signature)
            doc.close()

    np.savetxt('signatures.csv', signatures, delimiter=",", fmt='%s')
    return signatures

def get_bandwidth(n, t):
        best_r = n, 1
        minerr  = float("inf")
        for r in range(1, n + 1):
            try:
                b = 1. / (t ** r)
            except:
                return best_r
            err = abs(n - b * r)
            if err < minerr:
                best_r = r
                minerr = err
        return best_r

def LSH(sig, b, r): # b=20, r=5
    print("Start LSH")
    similar_list = []
    buckets = defaultdict(list)
    for i, band in enumerate(range(b)):
        similar = set()
        for did, doc in enumerate(sig):
            item = doc[i * r : i * r + r]
            bucket = "".join(str(i) for i in item)
            buckets[bucket].append(did)
            if (len(buckets[str(bucket)]) > 1):
                for i in buckets[str(bucket)]:
                    similar.add(i)
        similar_list.append(similar)
    np.savetxt('simiarDoc.csv', similar_list, delimiter=",", fmt='%s')
    return(similar_list)

def getIndex(i, j, n):
    if i == j:
        sys.stderr.write("Can not access matrix")
        sys.exit(1)
    if j < i:
        temp = i
        i = j
        j = temp
    k = int(i * (n - (i + 1) / 2.0) + j - i) - 1
    return k

def Tri_matrix(similar_list, signatures):
    n = len(similar_list)
    numElems = int(n * (n - 1) / 2)
    sim = [0 for x in range(numElems)]

    for idx, i in enumerate(similar_list):
        signature1 = signatures[i]
        for j in similar_list[idx + 1 : n]:
            signature2 = signatures[j]
            count = 0
            for k in range(0, len(signature1)):
                count += (signature1[k] == signature2[k])   
    sim[getTriangleIndex(i, j)] = (count / len(signature1))
    return sim

def Weighted_minhash(v, sample_size, beta, rs, ln_cs):
        hashvalues = np.zeros((sample_size, 2), dtype=np.int)
        for i in range(sample_size):
            t = np.floor((np.log(v) / rs[i]) + betas[i])
            ln_y = (t - betas[i]) * rs[i]
            ln_a = ln_cs[i] - ln_y - rs[i]
            k = np.argmin(ln_a)
            hashvalues[i][0], hashvalues[i][1] = k, int(t[k])
        return hashvalues

def findSim(similar_list, sim, threshold=0.5):
    n = len(similar_list)
    result = defaultdict(set)
    for i in range(0, n):
        i_sim = set()
        for j in range(i + 1, n):
            estJ = sim[getTriangleIndex(i, j)]
            if estJ > threshold:
                i_sim.add(j)
                result[j].add(i)
        result[i] = i_sim
    return result

def getIndex(i, j, n):
    if i == j:
        sys.stderr.write("Can not access matrix")
        sys.exit(1)
    if j < i:
        temp = i
        i = j
        j = temp
    k = int(i * (n - (i + 1) / 2.0) + j - i) - 1
    return k

def Tri_matrix(signatures, n):
    print("Generating matrix...")
    # n = len(similar_list)
    results = [[i] for i in range(n)]
    numElems = int(n * (n - 1) / 2)
    # sim = [0 for x in range(numElems)]

    for i in range(n):
        print("Generating matrix for doc ", i)
        signature1 = signatures[i]
        for j in range(i + 1, n):
            signature2 = signatures[j]
            count = 0
            for k in range(0, len(signature1)):
                count += (signature1[k] == signature2[k])
            if (count > 50):
                # print(count)
                # print(i, j)
                results[i].append(j)
                results[j].append(i)
        # print(results)
    # sim[getTriangleIndex(i, j)] = (count / len(signature1))
    # np.savetxt('sim.csv', sim, delimiter=",", fmt='%s')
    return results

def main():
    t = time.time()
    root = 'all_docs'
    # root = 'text_sample'
    signatures = load_signiture(root, nperm=100)
    LSH(signatures, b=20, r=5)

    print(time.time() - t)

    t = time.time()
    # signatures = np.genfromtxt('signatures.csv', delimiter=',')
    result = Tri_matrix(signatures, n=4419)
    np.savetxt('output.csv', result, delimiter=",", fmt='%s')

    
    # root = 'text_sample'
    # signatures = load_signiture(root, nperm=100)
    # LSH(signatures, b=20, r=5)
    
    print(time.time() - t)

if __name__ == '__main__':
    main()