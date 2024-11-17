import math
import numpy as np

def utilityFunction(c):
    return lambda mu: math.exp(mu*c)

def mean(a):
    return sum(a) / len(a)  

def regret(D,picked,theta_actual):
    rewards = [sum([x*y for x, y in zip(D[j], theta_actual)]) for j in range(len(D))]
    return max(rewards) - rewards[picked]

def rewardRegret(D,p,utilityVar,theta_actual):
    meritFunc = utilityFunction(utilityVar)
    rewards = [sum([x*y for x, y in zip(D[j], theta_actual)]) for j in range(len(D))]
    p_actual  = [meritFunc(rew)/sum([meritFunc(re) for re in rewards]) for rew in rewards]
    return sum([abs(p_actual[i] - p[i])*rewards[i] for i in range(len(p))])
    
def fairnessRegret(D,p,utilityVar,theta_actual):
    meritFunc = utilityFunction(utilityVar)
    rewards = [sum([x*y for x, y in zip(D[j], theta_actual)]) for j in range(len(D))]
    p_actual  = [meritFunc(rew)/sum([meritFunc(re) for re in rewards]) for rew in rewards]
    return sum([abs(p_actual[i] - p[i]) for i in range(len(p))])

def addNoise(X,Y,epsilon=1,delta=0.001):
    L = 0.1
    return [[X[i][j] + np.random.normal(0,2*math.pow(L,2)*math.log(1.25/delta)/pow(epsilon,2)) for j in range(len(X[i]))] for i in range(len(X))] , [Y[j] + np.random.normal(0,2*math.pow(L,2)*math.log(1.25/delta)/pow(epsilon,2)) for j in range(len(Y))]
