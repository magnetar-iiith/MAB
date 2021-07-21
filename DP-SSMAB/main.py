from learner import Learner
from producer import Producer
from planner import *
from generator import generatProducers
import matplotlib.pyplot as plt
import numpy as np

def initializeLearnersProducers(producerFileName,numberOfProducers,numberOfLearners,targetQuality,tau): #Initializing producers and learners
    learners = []
    perfectLearners = []
    noisyLearners = []
    producers = []
    Quality = []
    costs = []
    for i in range( numberOfLearners ):
        learners.append(Learner(i,numberOfProducers,tau,targetQuality))
        perfectLearners.append(Learner(i, numberOfProducers, tau, targetQuality))
        noisyLearners.append(Learner(i, numberOfProducers, tau, targetQuality))

    f = open(producerFileName, 'r')
    for i in range(numberOfProducers):
        index, cost, quality, capacity = f.readline().split(",")
        producers.append(Producer(int(index),int(cost),int(capacity),int(quality)))
        Quality.append(int(quality))
        costs.append(int(cost))
    return producers, learners, perfectLearners, noisyLearners, Quality, costs


def playRounds(noOfRounds, Learners, tau, noOfProducers, Producers, constR, ActualQuality, allocationOptimal,targetQuality,noOfLearners,Synchronisation,costs,epsilon,delta,subsampling,gamma):
    roundWiseRegret = [0 for i in range(noOfRounds)]
    roundWiseQuality = [0 for i in range(noOfRounds)]
    for i in range(noOfRounds):
        print("Round " + str(i))
        j = 0
        deviation = 0
        for learner in Learners:
            if i <= tau:
                allocation = [1 for k in range(noOfProducers)]
            else:
                allocation = learner.getOptimalAllocation(Producers, constR)
            realization = learner.playAllocationOwn(allocation,i,Producers)
            regret = calculateRegret(ActualQuality,allocationOptimal,allocation,costs)
            avgQuality = averageQualityForAllocation(ActualQuality,allocation)
            roundWiseRegret[i] += regret
            roundWiseQuality[i] += (avgQuality - targetQuality)/noOfLearners
            if Synchronisation == 1:
                perfectSync(Producers,Learners,learner.index,i)
            elif Synchronisation == 2:
                noisyLaplacianSync(Producers,Learners,learner.index,i,epsilon,subsampling,gamma)
            elif Synchronisation == 3:
                noisyGaussianSync(Producers,Learners,learner.index,i,epsilon,delta,subsampling,gamma)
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
    numberOfSimulations = 5
    # generatProducers()
    figure, axis = plt.subplots(1, 2)

    axis[0].set_title("Round wise regret comparision")
    axis[0].set_xlabel("Rounds")
    axis[0].set_ylabel("Regret")
    axis[1].set_title("Total Regret comparision")
    axis[1].set_xlabel("Simulation Number")
    axis[1].set_ylabel("Total Regret")


    indivisualTotalRegrets =[]
    perfectTotalRegrets = []
    noisyTotalRegrets = []    
    for simulationNumber in range(numberOfSimulations):
        avgDeviationIndivisual = []
        avgDeviationPerfect = []
        avgDeviationNoisy = []
        Producers, Learners, perfectLearners, noisyLearners, ActualQuality, costs = initializeLearnersProducers(producerFileName=producerFileName,numberOfLearners=noOfLearners,numberOfProducers=noOfProducers,targetQuality=targetQuality*1.1,tau=tau)
        allocationOptimal = optimalAllocation(Producers, targetQuality, ActualQuality, constR)
        totalRegrets = [[] for i in range(noOfLearners)]
        averageQualities = [[] for m in range(noOfLearners)]
        # Main Loop
        # Red
        roundWiseRegretIndivisual, roundWiseQualityIndivisual = playRounds(noOfRounds=noOfRounds,Learners=Learners,tau=tau,noOfProducers=noOfProducers,Producers=Producers,constR=constR,ActualQuality=ActualQuality,allocationOptimal=allocationOptimal,targetQuality=targetQuality,noOfLearners=noOfLearners,Synchronisation=0,costs=costs,epsilon=epsilon,delta=delta,subsampling=False,gamma=gamma)
        # Green
        roundWiseRegretSynchronised, roundWiseQualitySynchronised = playRounds(noOfRounds=noOfRounds,Learners=perfectLearners,tau=tau,noOfProducers=noOfProducers,Producers=Producers,constR=constR,ActualQuality=ActualQuality,allocationOptimal=allocationOptimal,targetQuality=targetQuality,noOfLearners=noOfLearners,Synchronisation=1,costs=costs,epsilon=epsilon,delta=delta,subsampling=False,gamma=gamma)
        # Yellow
        roundWiseRegretNoisy, roundWiseQualityNoisy = playRounds(noOfRounds=noOfRounds, Learners=noisyLearners, tau=tau, noOfProducers=noOfProducers, Producers=Producers,constR=constR, ActualQuality=ActualQuality, allocationOptimal=allocationOptimal, targetQuality=targetQuality, noOfLearners=noOfLearners, Synchronisation=2, costs=costs, epsilon=epsilon,delta=delta,subsampling=False,gamma=gamma)

        x = np.arange(0,noOfRounds)
        y1 = np.array(roundWiseRegretIndivisual)
        y2 = np.array(roundWiseRegretSynchronised)
        y3 = np.array(roundWiseQualityIndivisual)
        y4 = np.array(roundWiseQualitySynchronised)
        y5 = np.array(roundWiseRegretNoisy)
        y6 = np.array(roundWiseQualityNoisy)
        axis[0].plot(x, y1, color="red", label="Unsync")
        axis[0].plot(x, y2, color="green",label="Perfect Sync")
        axis[0].plot(x, y5, color="yellow", label="Laplacian Sync")
        indivisualTotalRegrets.append(sum(roundWiseRegretIndivisual))
        perfectTotalRegrets.append(sum(roundWiseRegretSynchronised))
        noisyTotalRegrets.append(sum(roundWiseRegretNoisy))

    x_totalRegret = np.arange(0,numberOfSimulations)
    y_ind = np.array(indivisualTotalRegrets)
    y_per = np.array(perfectTotalRegrets)
    y_nos = np.array(noisyTotalRegrets)
    axis[1].plot(x_totalRegret, y_ind, "ro", label='Unsync')
    axis[1].plot(x_totalRegret, y_per, "g^", label='Perfect Sync')
    axis[1].plot(x_totalRegret, y_nos, "ys", label='Laplacian Sync')
    axis[0].legend()
    axis[1].legend()
    plt.show()

if __name__ == "__main__":
    main()
