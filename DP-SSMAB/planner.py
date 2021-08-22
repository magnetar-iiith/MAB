from oracle import dpss, gss
import numpy as np
from scipy.stats import bernoulli

def perfectSync(producers,learners,learnerIndex,currentRound):
    currentLearner = None
    for learner in learners:
        if learner.index == learnerIndex:
            currentLearner = learner
    for learner in learners:
        if learner.index != learnerIndex:
            learner.playAllocationExternal(
                currentLearner.unreportedObservedQualities,
                currentLearner.unreportedUnitsProcured,
                currentLearner.unreportedNumberOfTimesArmPulled,
                currentRound)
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
                if currentLearner.unreportedUnitsProcured[prod.index] != 0:
                    if subsampling == True and bernoulli.rvs(gamma,size=1)[0] == 0:
                        unitsProcured.append(round(currentLearner.unreportedUnitsProcured[prod.index] + np.random.laplace(loc=0, scale=(prod.getCapacity(currentLearner.index)/epsilon))))
                        ratio  = unitsProcured[prod.index] / currentLearner.unreportedUnitsProcured[prod.index]
                        # observed.append(round(currentLearner.unreportedObservedQualities[prod.index] + np.random.laplace(loc=0, scale=(prod.getCapacity()/(epsilon/10)))))
                        observed.append(round(currentLearner.unreportedObservedQualities[prod.index]*ratio))
                    else:
                        unitsProcured.append(round(currentLearner.unreportedUnitsProcured[prod.index] + np.random.laplace(loc=0, scale=(prod.getCapacity(currentLearner.index)/epsilon))))
                        ratio  = unitsProcured[prod.index] / currentLearner.unreportedUnitsProcured[prod.index]
                        # observed.append(round(currentLearner.unreportedObservedQualities[prod.index] + np.random.laplace(loc=0, scale=(prod.getCapacity()/(epsilon/10)))))
                        observed.append(round(currentLearner.unreportedObservedQualities[prod.index]*ratio))
                else:
                    unitsProcured.append(currentLearner.unreportedUnitsProcured[prod.index])
                    observed.append(currentLearner.unreportedObservedQualities[prod.index])
            # Sync using noisy values
            learner.playAllocationExternal(
                observed,
                unitsProcured,
                currentLearner.unreportedNumberOfTimesArmPulled,
                currentRound)
    currentLearner.resetUnreported()

def bothNoisyLaplacianSync(producers, learners, learnerIndex, currentRound,epsilon,subsampling,gamma):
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
                if currentLearner.unreportedUnitsProcured[prod.index] != 0:
                    if subsampling == True and bernoulli.rvs(gamma,size=1)[0] == 0:
                        unitsProcured.append(currentLearner.unreportedUnitsProcured[prod.index])
                        observed.append(currentLearner.unreportedObservedQualities[prod.index])
                    else:
                        unitsProcured.append(round(currentLearner.unreportedUnitsProcured[prod.index] + np.random.laplace(loc=0, scale=(prod.getCapacity(currentLearner.index)/epsilon))))
                        ratio  = unitsProcured[prod.index] / currentLearner.unreportedUnitsProcured[prod.index]
                        # observed.append(round(currentLearner.unreportedObservedQualities[prod.index] + np.random.laplace(loc=0, scale=(prod.getCapacity()/(epsilon/10)))))
                        observed.append(round(currentLearner.unreportedObservedQualities[prod.index]*ratio))
                else:
                    unitsProcured.append(currentLearner.unreportedUnitsProcured[prod.index])
                    observed.append(currentLearner.unreportedObservedQualities[prod.index])
            # Sync using noisy values
            learner.playAllocationExternal(
                observed,
                unitsProcured,
                currentLearner.unreportedNumberOfTimesArmPulled,
                currentRound)
    currentLearner.resetUnreported()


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
                if currentLearner.unreportedUnitsProcured[prod.index] != 0:
                    if subsampling == True and bernoulli.rvs(gamma,size=1)[0] == 0:
                        sigma = np.sqrt(2 * np.log(1.25 / delta)) * prod.getCapacity(currentLearner.index) / epsilon
                        unitsProcured.append(round(currentLearner.unreportedUnitsProcured[prod.index] + np.random.normal(loc=0, scale=sigma^2)))
                        ratio = unitsProcured[prod.index] / currentLearner.unreportedUnitsProcured[prod.index]
                        observed.append(round(currentLearner.unreportedObservedQualities[prod.index]*ratio))
                    else:
                        sigma = np.sqrt(2 * np.log(1.25 / delta)) * prod.getCapacity(currentLearner.index) / epsilon
                        unitsProcured.append(round(currentLearner.unreportedUnitsProcured[prod.index] + np.random.normal(loc=0, scale=sigma^2)))
                        ratio = unitsProcured[prod.index] / currentLearner.unreportedUnitsProcured[prod.index]
                        observed.append(round(currentLearner.unreportedObservedQualities[prod.index]*ratio))
                else:
                    unitsProcured.append(currentLearner.unreportedUnitsProcured[prod.index])
                    observed.append(currentLearner.unreportedObservedQualities[prod.index])
            # Sync using noisy values
            learner.playAllocationExternal(
                observed,
                unitsProcured,
                currentLearner.unreportedNumberOfTimesArmPulled,
                currentRound)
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


