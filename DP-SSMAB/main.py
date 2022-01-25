import math
from learner import Learner
from producer import Producer
from planner import *
from generator import generatProducers
import matplotlib.pyplot as plt
import numpy as np
import sys
import thread

sync = int(sys.argv[1])
outname = sys.argv[2] 
print(outname)
# outname = "./out2"
ep = 1
delta = 0.02
gamma = 0.9
stp = float(sys.argv[3])
subs = True
noThreshold = False
def initializeLearnersProducers(producerFileName,numberOfProducers,numberOfLearners,targetQuality,tau,totalRounds): #Initializing producers and learners
    learners = []
    producers = []
    Quality = []
    costs = []
    for i in range( numberOfLearners ):
        learners.append(Learner(i,numberOfProducers,tau,targetQuality,numberOfLearners,totalRounds=totalRounds))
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
    f.close()
    return producers, learners, Quality, costs


def playRounds(noOfRounds, Learners, tau, noOfProducers, Producers, constR, ActualQuality, allocationOptimal,targetQuality,noOfLearners,Synchronisation,costs,epsilon,delta,subsampling,gamma):
    roundWiseRegret = [0 for i in range(noOfRounds)]
    # roundWiseQuality = [0 for i in range(noOfRounds)]
    roundWiseQuality = 1
    remainingBudget = epsilon
    for i in range(noOfRounds):
        # print("Round " + str(i))
        j = 0
        deviation = 0
        for learner in Learners:
            if i <= tau:
                allocation = [k.getCapacity(learner.index) for k in Producers]
            else:
                allocation = learner.getOptimalAllocation(Producers, constR)
            realization = learner.playAllocationOwn(allocation,i,Producers)
            regret = max(0,calculateRegret(ActualQuality,allocationOptimal[learner.index],allocation,costs))
            if i <= tau:
                regret = 0
            avgQuality = averageQualityForAllocation(ActualQuality,allocation)
            if avgQuality <= targetQuality:
                roundWiseQuality = 0
                # regret = estimatedRewardForAllocation(ActualQuality,allocationOptimal[learner.index],costs)
            roundWiseRegret[i] += regret
            # roundWiseQuality[i] += (avgQuality - targetQuality)/noOfLearners
            if i > learner.getThreshold() or noThreshold == True:
                if Synchronisation == 1 and i > 10*tau and i < stp*noOfRounds:
                    perfectSync(Producers,Learners,learner.index,i,constR)
                elif Synchronisation == 2:
                    noisyLaplacianSync(Producers,Learners,learner.index,i,remainingBudget*0.1,subsampling,gamma)
                    #remainingBudget = 0.9*remainingBudget
                elif Synchronisation == 3 and i > 10*tau and i < stp*noOfRounds:
                    noisyGaussianSync(Producers,Learners,learner.index,i,remainingBudget*0.1,delta,subsampling,gamma,constR)
                    #remainingBudget = 0.9*remainingBudget
                learner.updateThreshold(noOfRounds)
            j += 1       
            diff = [(abs(learner.qualityEstimates[k] - ActualQuality[k])/ActualQuality[k]) for k in range(noOfProducers)]
            avgDiff = sum(diff)/len(diff)
            deviation += avgDiff
    return roundWiseRegret, avgQuality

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
    f.close()
    tau = 3 * math.log(noOfLearners*noOfRounds) / (2 * 0.1 * noOfLearners)
    print(tau)
    numberOfSimulations = 5

    indivisualTotalRegrets = [0 for i in range(noOfRounds)]


    x = np.arange(0,noOfRounds)
    qualityMet = 0
    for simulationNumber in range(numberOfSimulations):
        print("Simulation Number " + str(simulationNumber))
        Producers, Learners ,ActualQuality, costs = initializeLearnersProducers(producerFileName=producerFileName,numberOfLearners=noOfLearners,numberOfProducers=noOfProducers,targetQuality=targetQuality,tau=tau,totalRounds=noOfRounds)
        allocationOptimal = optimalAllocation(Producers, targetQuality, ActualQuality, constR, noOfLearners)

        # Main Loop
        roundWiseRegretIndivisual, roundWiseQualityIndivisual = playRounds(noOfRounds=noOfRounds,Learners=Learners,tau=tau,noOfProducers=noOfProducers,Producers=Producers,constR=constR,ActualQuality=ActualQuality,allocationOptimal=allocationOptimal,targetQuality=targetQuality,noOfLearners=noOfLearners,Synchronisation=sync,costs=costs,epsilon=ep,delta=delta,subsampling=subs,gamma=gamma)
        qualityMet += roundWiseQualityIndivisual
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
    with open(outname + "_q.txt", "w") as g:
        g.write(str((qualityMet)/(noOfRounds*numberOfSimulations)))

if __name__ == "__main__":
    main()
