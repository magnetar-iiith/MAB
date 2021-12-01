import math
from learner import Learner
from producer import Producer
from planner import *
from generator import generatProducers
import matplotlib.pyplot as plt
import numpy as np
sync = 0
outname = "/home/mll/plots/final4/unsync"
# outname = "./out2"
ep = 0.01
gamma = 0.9
subs = True
noThreshold = False
def initializeLearnersProducers(producerFileName,numberOfProducers,numberOfLearners,targetQuality,tau): #Initializing producers and learners
    learners = []
    producers = []
    Quality = []
    costs = []
    for i in range( numberOfLearners ):
        learners.append(Learner(i,numberOfProducers,tau,targetQuality,numberOfLearners))
    f = open(producerFileName, 'r')
    for i in range(numberOfProducers):
        index = ""
        cost = ""
        quality = ""
        capacity = []
        for j in range(numberOfLearners):
            index, cost, quality, temp = f.readline().split(",")
            capacity.append(int(temp))
        producers.append(Producer(int(index),int(cost),capacity,int(quality),numberOfLearners))
        Quality.append(int(quality))
        costs.append(int(cost))
    return producers, learners, Quality, costs


def playRounds(noOfRounds, Learners, tau, noOfProducers, Producers, constR, ActualQuality, allocationOptimal,targetQuality,noOfLearners,Synchronisation,costs,epsilon,delta,subsampling,gamma):
    roundWiseRegret = [0 for i in range(noOfRounds)]
    roundWiseQuality = [0 for i in range(noOfRounds)]
    for i in range(noOfRounds):
        # print("Round " + str(i))
        j = 0
        deviation = 0
        for learner in Learners:
            if i <= tau:
                allocation = [k.getCapacity(learner.index) for k in Producers]
            else:
                allocation = learner.getOptimalAllocation(Producers, constR)
                # print(allocation)
            realization = learner.playAllocationOwn(allocation,i,Producers)
            regret = max(0,calculateRegret(ActualQuality,allocationOptimal[learner.index],allocation,costs))
            avgQuality = averageQualityForAllocation(ActualQuality,allocation)
            if avgQuality <= targetQuality:
                regret = estimatedRewardForAllocation(ActualQuality,allocationOptimal[learner.index],costs)
            roundWiseRegret[i] += regret
            roundWiseQuality[i] += (avgQuality - targetQuality)/noOfLearners
            if i > learner.getThreshold() or noThreshold == True:
                if Synchronisation == 1:
                    perfectSync(Producers,Learners,learner.index,i)
                elif Synchronisation == 2:
                    noisyLaplacianSync(Producers,Learners,learner.index,i,epsilon,subsampling,gamma)
                elif Synchronisation == 3:
                    noisyGaussianSync(Producers,Learners,learner.index,i,epsilon,delta,subsampling,gamma)
                learner.updateThreshold(noOfRounds)
            j += 1       
            diff = [(abs(learner.qualityEstimates[k] - ActualQuality[k])/ActualQuality[k]) for k in range(noOfProducers)]
            avgDiff = sum(diff)/len(diff)
            deviation += avgDiff
    return roundWiseRegret, roundWiseQuality

def main():
    #Initializing parameters, learners and producers
    parameterFileName = "parameters.txt"
    producerFileName = "producers.txt"
    f = open(parameterFileName, 'r')
    try:
        noOfRounds, noOfProducers, noOfLearners, targetQuality, tau, constR = f.readline().split(",")
        noOfRounds = int(noOfRounds)
        noOfProducers = int(noOfProducers)
        noOfLearners = int(noOfLearners)
        targetQuality = int(targetQuality)
        tau = int(tau)
        constR = int(constR)
    except:
        print("parameters.txt doesn't contain parameters in right format. Format - <noOfRounds>,<noOfProducers>,<noOfLearners>,<targetQuality>,<tau>")
        return
    epsilon = 0.5
    delta = 10e-2
    # tau = 18
    tau = 3 * math.log(noOfLearners*noOfRounds) / (2 * 0.1 * noOfLearners)
    numberOfSimulations = 5
    # generatProducers()

    indivisualTotalRegrets = [0 for i in range(noOfRounds)]
    perfectTotalRegrets = [0 for i in range(noOfRounds)]
    laplacianTotalRegrets = [0 for i in range(noOfRounds)]
    gaussianTotalRegrets = [0 for i in range(noOfRounds)]
    
    x = np.arange(0,noOfRounds)
    for simulationNumber in range(numberOfSimulations):
        print("Simulation Number " + str(simulationNumber))
        Producers, Learners ,ActualQuality, costs = initializeLearnersProducers(producerFileName=producerFileName,numberOfLearners=noOfLearners,numberOfProducers=noOfProducers,targetQuality=targetQuality,tau=tau)
        allocationOptimal = optimalAllocation(Producers, targetQuality, ActualQuality, constR, noOfLearners)
        totalRegrets = [[] for i in range(noOfLearners)]
        averageQualities = [[] for m in range(noOfLearners)]
        # Main Loop
        roundWiseRegretIndivisual, roundWiseQualityIndivisual = playRounds(noOfRounds=noOfRounds,Learners=Learners,tau=tau,noOfProducers=noOfProducers,Producers=Producers,constR=constR,ActualQuality=ActualQuality,allocationOptimal=allocationOptimal,targetQuality=targetQuality,noOfLearners=noOfLearners,Synchronisation=sync,costs=costs,epsilon=ep,delta=delta,subsampling=subs,gamma=gamma)
        lines = []
        for idx in range(noOfRounds):
            line = str(x[idx]) + " " + str(roundWiseRegretIndivisual[idx]) + "\n"
            lines.append(line)
        with open(outname + '_s' + str(simulationNumber) + ".txt", "w") as f:
            f.writelines(lines)
        indivisualTotalRegrets = [indivisualTotalRegrets[i] + roundWiseRegretIndivisual[i] for i in range(noOfRounds)]

    t1 = 0
    y1 = []
    for i in range(noOfRounds):
        t1 += indivisualTotalRegrets[i]
        y1.append(t1/numberOfSimulations)
    f = open(outname + ".txt", "w")
    lines = []
    for idx in range(noOfRounds):
        line = str(x[idx]) + " " + str(y1[idx]) + "\n"
        lines.append(line)
    f.writelines(lines)
    f.close()

if __name__ == "__main__":
    main()
