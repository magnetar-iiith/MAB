def perfectSync(producers,learners,learnerIndex,allocation,realizations,currentRound):
    for learner in learners:
        if learner.index != learnerIndex:
            learner.playAllocationExternal(allocation,currentRound,producers,realizations)


def noisySync(producers, learners, learnerIndex, allocation, realizations, currentRound):
    for learner in learners:
        if learner.index != learnerIndex:
            # Add noise to the allocation and realization here
            learner.playAllocationExternal(allocation,currentRound,producers,realizations)
