import math
from learner import Learner
from producer import Producer
from planner import *
from generator import generatProducers
import matplotlib.pyplot as plt
import numpy as np
sync = 0
outname = "/home/mll/plots/threshold/out0.txt"
ep = 0.1
noThreshold = True
def initializeLearnersProducers(producerFileName,numberOfProducers,numberOfLearners,targetQuality,tau): #Initializing producers and learners
    learners = []
    perfectLearners = []
    laplacianLearners = []
    gaussianLearners = []
    producers = []
    Quality = []
    costs = []
    for i in range( numberOfLearners ):
        learners.append(Learner(i,numberOfProducers,tau,targetQuality))
        perfectLearners.append(Learner(i, numberOfProducers, tau, targetQuality))
        laplacianLearners.append(Learner(i, numberOfProducers, tau, targetQuality))
        gaussianLearners.append(Learner(i, numberOfProducers, tau, targetQuality))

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
    return producers, learners, perfectLearners, laplacianLearners, gaussianLearners,Quality, costs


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
    delta = 10e-5
    gamma = 0.5
    tau = 3 * math.log(noOfLearners*noOfRounds) / (2 * 0.1 * noOfLearners)
    numberOfSimulations = 10
    # generatProducers()

    indivisualTotalRegrets = [0 for i in range(noOfRounds)]
    perfectTotalRegrets = [0 for i in range(noOfRounds)]
    laplacianTotalRegrets = [0 for i in range(noOfRounds)]
    gaussianTotalRegrets = [0 for i in range(noOfRounds)]
    
    for simulationNumber in range(numberOfSimulations):
        print("Simulation Number " + str(simulationNumber))
        Producers, Learners, perfectLearners, noisyLearners, gaussianLearners ,ActualQuality, costs = initializeLearnersProducers(producerFileName=producerFileName,numberOfLearners=noOfLearners,numberOfProducers=noOfProducers,targetQuality=targetQuality,tau=tau)
        allocationOptimal = optimalAllocation(Producers, targetQuality, ActualQuality, constR, noOfLearners)
        totalRegrets = [[] for i in range(noOfLearners)]
        averageQualities = [[] for m in range(noOfLearners)]
        # Main Loop
        # Red - No sync
        roundWiseRegretIndivisual, roundWiseQualityIndivisual = playRounds(noOfRounds=noOfRounds,Learners=Learners,tau=tau,noOfProducers=noOfProducers,Producers=Producers,constR=constR,ActualQuality=ActualQuality,allocationOptimal=allocationOptimal,targetQuality=targetQuality,noOfLearners=noOfLearners,Synchronisation=sync,costs=costs,epsilon=ep,delta=delta,subsampling=False,gamma=gamma)
        # Green - Perfect
        # roundWiseRegretSynchronised, roundWiseQualitySynchronised = playRounds(noOfRounds=noOfRounds,Learners=perfectLearners,tau=tau,noOfProducers=noOfProducers,Producers=Producers,constR=constR,ActualQuality=ActualQuality,allocationOptimal=allocationOptimal,targetQuality=targetQuality,noOfLearners=noOfLearners,Synchronisation=2,costs=costs,epsilon=epsilon,delta=delta,subsampling=False,gamma=gamma)
        # Yellow - Laplacian
        # roundWiseRegretNoisy, roundWiseQualityNoisy = playRounds(noOfRounds=noOfRounds, Learners=noisyLearners, tau=tau, noOfProducers=noOfProducers, Producers=Producers,constR=constR, ActualQuality=ActualQuality, allocationOptimal=allocationOptimal, targetQuality=targetQuality, noOfLearners=noOfLearners, Synchronisation=2, costs=costs, epsilon=epsilon,delta=delta,subsampling=False,gamma=gamma)
        # Blue - Gaussian
        # roundWiseRegretGaussian, roundWiseQualityGaussian = playRounds(noOfRounds=noOfRounds, Learners=gaussianLearners, tau=tau, noOfProducers=noOfProducers,Producers=Producers,constR=constR, ActualQuality=ActualQuality, allocationOptimal=allocationOptimal, targetQuality=targetQuality, noOfLearners=noOfLearners,Synchronisation=3, costs=costs, epsilon=epsilon,delta=delta,subsampling=False,gamma=gamma)
        
        indivisualTotalRegrets = [indivisualTotalRegrets[i] + roundWiseRegretIndivisual[i] for i in range(noOfRounds)]
        # perfectTotalRegrets = [perfectTotalRegrets[i] + roundWiseRegretSynchronised[i] for i in range(noOfRounds)]
        # laplacianTotalRegrets = [laplacianTotalRegrets[i] + roundWiseRegretNoisy[i] for i in range(noOfRounds)]
        # gaussianTotalRegrets = [gaussianTotalRegrets[i] + roundWiseRegretGaussian[i] for i in range(noOfRounds)]

    t1,t2,t3,t4 = 0, 0, 0, 0
    y1,y2,y3,y4 = [], [], [], []
    for i in range(noOfRounds):
        t1 += indivisualTotalRegrets[i]
        # t2 += perfectTotalRegrets[i]
        # t3 += laplacianTotalRegrets[i]
        # t4 += gaussianTotalRegrets[i]
        y1.append(t1/numberOfSimulations)
        # y2.append(t2/numberOfSimulations)
        # y3.append(t3/numberOfSimulations)
        # y4.append(t4/numberOfSimulations)
    x = np.arange(0,noOfRounds)
    f = open(outname, "w")
    lines = []
    for idx in range(noOfRounds):
        # line = str(x[idx]) + " " + str(y1[idx]) + " " + str(y2[idx]) + " " + str(y3[idx]) + " " + str(y4[idx]) + "\n"
        line = str(x[idx]) + " " + str(y1[idx]) + "\n"
        lines.append(line)
    f.writelines(lines)
    f.close()
    # plt.plot(x,y1,color="red",label="Unsync")
    # plt.plot(x,y2,color="Green",label="Perfect Sync")
    # plt.plot(x,y3,color="Yellow",label="Only quant noisy")
    # plt.plot(x,y4,color="Blue",label="Both quant and qual noisy")
    # plt.legend()
    # plt.show()

if __name__ == "__main__":
    main()
