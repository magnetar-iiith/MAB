from oracle import dpss, gss
import numpy as np
from scipy.stats import bernoulli
from noiseGenerator import *
import math

def perfectSync(producers,learners,learnerIndex,currentRound):
    currentLearner = None
    for learner in learners:
        if learner.index == learnerIndex:
            currentLearner = learner
    for learner in learners:
        if learner.index != learnerIndex:
            learner.playAllocationExternal(
                currentLearner.observedQuality,
                currentLearner.unitsProcured,
                currentLearner.numberOfTimesArmPulled,
                currentRound,
                learnerIndex)
    currentLearner.resetUnreported()


def noisyLaplacianSync(producers, learners, learnerIndex, currentRound,epsilon,subsampling,gamma):
    currentLearner = None
    for learner in learners:
        if learner.index == learnerIndex:
            currentLearner = learner
    for learner in learners:
        if learner.index != learnerIndex:
            unitsProcured = []
            observed = []
            # Adding Laplacian noise
            for prod in producers:
                if currentLearner.unitsProcured[prod.index] != 0:
                    if subsampling == True and bernoulli.rvs(gamma,size=1)[0] == 0:
                        noise = np.random.laplace(loc=0, scale=(prod.getCapacity(learnerIndex)/(epsilon)))
                        noise = int(noise) + np.random.binomial(size=1,n=1,p=(noise%1))[0]
                        unitsProcured.append(max(0,currentLearner.unitsProcured[prod.index] + noise))
                        q = np.random.random_sample()
                        observed.append(round(q*unitsProcured[prod.index]))
                    else:
                        noise = np.random.laplace(loc=0, scale=(prod.getCapacity(learnerIndex)/(epsilon)))
                        noise = int(noise) + np.random.binomial(size=1,n=1,p=(noise%1))[0]
                        unitsProcured.append(max(0,currentLearner.unitsProcured[prod.index] + noise))
                        ratio  = unitsProcured[prod.index] / currentLearner.unitsProcured[prod.index]
                        observed.append(round(currentLearner.observedQuality[prod.index]*ratio))
                else:
                    unitsProcured.append(currentLearner.unitsProcured[prod.index])
                    observed.append(currentLearner.observedQuality[prod.index])
            # Sync using noisy values
            learner.playAllocationExternal(
                observed,
                unitsProcured,
                currentLearner.numberOfTimesArmPulled,
                currentRound,
                learnerIndex)
    currentLearner.resetUnreported()


# def noisyGaussianSync(producers, learners, learnerIndex, currentRound, epsilon, delta,subsampling,gamma):
#     currentLearner = None
#     for learner in learners:
#         if learner.index == learnerIndex:
#             currentLearner = learner
#     for learner in learners:
#         if learner.index != learnerIndex:
#             unitsProcured = []
#             observed = []
#             # Adding Gaussian noise
#             for prod in producers:
#                 if currentLearner.unitsProcured[prod.index] != 0:
#                     if subsampling == True and bernoulli.rvs(gamma,size=1)[0] == 0:
#                         sigma = (np.sqrt(2 * np.log(1.25 / delta)) * prod.getCapacity(learnerIndex))/ (epsilon)
#                         noise = np.random.normal(scale=sigma)
#                         noise = int(noise) + np.random.binomial(size=1, n=1, p=(noise % 1))[0]
#                         unitsProcured.append(max(0,currentLearner.unitsProcured[prod.index] + noise))
#                         q = np.random.random_sample()
#                         observed.append(round(q*unitsProcured[prod.index]))
#                     else:
#                         sigma = (np.sqrt(2 * np.log(1.25 / delta)) * prod.getCapacity(learnerIndex))/ (epsilon)
#                         noise = np.random.normal(scale=sigma)
#                         noise = int(noise) + np.random.binomial(size=1, n=1, p=(noise % 1))[0]
#                         unitsProcured.append(max(0,currentLearner.unitsProcured[prod.index] + noise))
#                         # unitsProcured.append(round(currentLearner.unreportedUnitsProcured[prod.index] + gaussianSampling(sigma)))
#                         ratio = unitsProcured[prod.index] / currentLearner.unitsProcured[prod.index]
#                         observed.append(round(currentLearner.observedQuality[prod.index]*ratio))
#                 else:
#                     unitsProcured.append(currentLearner.unitsProcured[prod.index])
#                     observed.append(currentLearner.observedQuality[prod.index])
#             # Sync using noisy values
#             learner.playAllocationExternal(
#                 observed,
#                 unitsProcured,
#                 currentLearner.numberOfTimesArmPulled,
#                 currentRound,
#                 learnerIndex)
#     currentLearner.resetUnreported()


def noisyGaussianSync(producers, learners, learnerIndex, currentRound, epsilon, delta,subsampling,gamma):
    currentLearner = None
    for learner in learners:
        if learner.index == learnerIndex:
            currentLearner = learner
    for learner in learners:
        if learner.index != learnerIndex:
            unitsProcured = []
            observed = []
            # Adding Gaussian noise
            for prod in producers:
                if currentLearner.unitsProcured[prod.index] != 0:
                    if subsampling == True:
                        sigma = (np.sqrt(2 * np.log(1.25 / delta)) * prod.getCapacity(learnerIndex))/ (epsilon)
                        noise = np.random.normal(scale=sigma)
                        noise = int(noise) + np.random.binomial(size=1, n=1, p=(noise % 1))[0]
                        unitsProcured.append(max(0,currentLearner.unitsProcured[prod.index] + noise))
                        q = np.random.random_sample()
                        q = q - 0.5
                        q = q*0.01
                        # q = q*(1/currentRound)
                        # q = q*(1/(5*currentRound))
                        observed.append(round(q*unitsProcured[prod.index]))
                    else:
                        sigma = (np.sqrt(2 * np.log(1.25 / delta)) * prod.getCapacity(learnerIndex))/ (epsilon)
                        noise = np.random.normal(scale=sigma)
                        noise = int(noise) + np.random.binomial(size=1, n=1, p=(noise % 1))[0]
                        unitsProcured.append(max(0,currentLearner.unitsProcured[prod.index] + noise))
                        # unitsProcured.append(round(currentLearner.unreportedUnitsProcured[prod.index] + gaussianSampling(sigma)))
                        ratio = unitsProcured[prod.index] / currentLearner.unitsProcured[prod.index]
                        observed.append(round(currentLearner.observedQuality[prod.index]*ratio))
                else:
                    unitsProcured.append(currentLearner.unitsProcured[prod.index])
                    observed.append(currentLearner.observedQuality[prod.index])
            # Sync using noisy values
            learner.playAllocationExternal(
                observed,
                unitsProcured,
                currentLearner.numberOfTimesArmPulled,
                currentRound,
                learnerIndex)
    currentLearner.resetUnreported()

def estimatedRewardForAllocation(actualQuality, allocation,costs):
    reward = 0
    for i in range(len(actualQuality)):
        reward += (actualQuality[i]-costs[i])*allocation[i]
    return reward

def calculateRegret(quality,optimalAllocation,playedAllocation,costs):
    regret = 0
    optimalRewardEstimation = estimatedRewardForAllocation(quality,optimalAllocation,costs)
    choosenRewardEstimation = estimatedRewardForAllocation(quality,playedAllocation,costs)
    return optimalRewardEstimation - choosenRewardEstimation

def averageQualityForAllocation(quality, allocation):
    totalQuality = 0
    totalQuantity = 0
    for i in range(len(allocation)):
        totalQuantity += allocation[i]
        totalQuality += allocation[i]*quality[i]
    return totalQuality/max(1,totalQuantity)

def optimalAllocation(producers, alpha, quality, contR, noOfLearners):
    optimalAllocations = []
    for i in range(noOfLearners):
        temp = gss(producers,alpha,quality,contR, i)
        optimalAllocations.append(temp)
    return optimalAllocations


