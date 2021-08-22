import math
import numpy as np
from scipy.stats import bernoulli

def bernoulliSampling(gamma):
    if gamma <= 1:
        k = 0
        A = 1
        while A == 1:
            k = k+1
            X = bernoulli(gamma/k)
            A = X.rvs(size=1)[0]
        if k%2 == 0:
            return 0
        else:
            return 1
    else:
        for k in range(math.floor(gamma)):
            X = bernoulli(math.exp(-1))
            B = X.rvs(size = 1)[0]
            if B == 0:
                return 0
        X = bernoulli(math.exp(math.floor(gamma) - gamma))
        return X.rvs(size=1)[0]

def laplaceSampling(s,t):
    while True:
        U = np.random.randint(0,max(1,t-1))
        D = bernoulliSampling(math.exp(-U/t))
        if D == 0:
            continue
        V = 0
        while True:
            A = bernoulliSampling(math.exp(-1))
            if A == 0:
                break
            if A == 1:
                V = V + 1
        X = U + t*V
        Y = math.floor(X/s)
        P = bernoulli(1/2)
        B = P.rvs(size=1)[0]
        if B == 1 and Y == 0:
            continue
        return (1-2*B)*Y

def gaussianSampling(sigma):
    t = math.floor(sigma) + 1
    while True:
        Y = laplaceSampling(t,1)
        C = bernoulliSampling(math.exp( (-1*pow( (abs(Y) - pow(sigma,2)/t) , 2 ) )/( 2*pow(sigma,2) ) ))
        if C == 0:
            continue
        return Y
