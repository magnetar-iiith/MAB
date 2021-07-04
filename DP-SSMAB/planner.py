from oracle import dpss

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


def noisySync(producers, learners, learnerIndex, allocation, realizations, currentRound):
    for learner in learners:
        if learner.index != learnerIndex:
            # Add noise to the allocation and realization here
            learner.playAllocationExternal(allocation,currentRound,producers,realizations)

def estimatedRewardForAllocation(actualQuality, allocation):
    reward = 0
    for i in range(len(actualQuality)):
        reward += actualQuality[i]*allocation[i]
    return reward

def calculateRegret(quality,optimalAllocation,playedAllocation):
    regret = 0
    optimalRewardEstimation = estimatedRewardForAllocation(quality,optimalAllocation)
    choosenRewardEstimation = estimatedRewardForAllocation(quality,playedAllocation)
    return optimalRewardEstimation - choosenRewardEstimation

def averageQualityForAllocation(quality, allocation):
    totalQuality = 0
    totalQuantity = 0
    for i in range(len(allocation)):
        totalQuantity += allocation[i]
        totalQuality += allocation[i]*quality[i]
    return totalQuality/totalQuantity

def optimalAllocation(producers, alpha, quality, contR):
    return dpss(producers,alpha,quality,contR)


