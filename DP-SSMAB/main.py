import math
from multiprocessing import managers
from learner import Learner
from producer import Producer
from planner import *
import matplotlib.pyplot as plt
import numpy as np
import sys,os,time
import multiprocessing  
# Params
sync = int(sys.argv[1])
outname = sys.argv[2] 
stp = float(sys.argv[3])
producerFileName = sys.argv[4]
parameterFileName="parameters.txt"
numberOfSimulations = 20
epsilon = 1
delta = 0.02
gamma = 0.9
subsampling = True
noThreshold = False

def initializeLearnersProducers(producerFileName,numberOfProducers,numberOfLearners,targetQuality,tau,totalRounds): #Initializing producers and learners
    learners = []
    producers = []
    Quality = []
    costs = []
    for i in range( numberOfLearners ):
        learners += [(Learner(i,numberOfProducers,tau,targetQuality,numberOfLearners,totalRounds=totalRounds))]
    f = open(producerFileName, 'r')
    for i in range(numberOfProducers):
        index = ""
        cost = ""
        quality = ""
        capacity = []
        for j in range(numberOfLearners):
            index, cost, quality, temp = f.readline().split(",")
            capacity += [(int(temp))]
        producers += [(Producer(int(index),int(cost),capacity,int(quality),numberOfLearners))]
        Quality += [(int(quality))]
        costs += [(int(cost))]
    f.close()
    return producers, learners, Quality, costs


def playRounds(noOfRounds, Learners, tau, Producers, constR, ActualQuality, allocationOptimal,Synchronisation,costs):
    roundWiseRegret = [0 for i in range(noOfRounds)]
    budget = [epsilon/2]*len(Learners)
    avgQuality = 0
    for i in range(noOfRounds):
        for learner in Learners:
            if i <= tau:
                allocation = [k.getCapacity(learner.index) for k in Producers]
                regret = 0
            else:
                allocation = learner.getOptimalAllocation(Producers, constR)
                regret = max(0,calculateRegret(ActualQuality,allocationOptimal[learner.index],allocation,costs))
            learner.playAllocationOwn(allocation,i,Producers)
            avgQuality += averageQualityForAllocation(ActualQuality,allocation)
            roundWiseRegret[i] += regret
            if Synchronisation == 4:
                perfectSync(Producers,Learners,learner.index,i,constR)
            elif i > learner.getThreshold() or noThreshold == True:
                if Synchronisation == 1 and i > 10*tau and i < stp*noOfRounds:
                # if Synchronisation == 1:
                    perfectSync(Producers,Learners,learner.index,i,constR)
                elif Synchronisation == 2:
                    noisyLaplacianSync(Producers,Learners,learner.index,i,epsilon,subsampling,gamma)
                # elif Synchronisation == 3 and i > 10*tau and i < stp*noOfRounds:
                elif Synchronisation == 3 and i > 10*tau and i < stp*noOfRounds:
                    noisyGaussianSync(Producers,Learners,learner.index,i,budget[learner.index]*0.5 + 0.05,delta,subsampling,gamma,constR)
                    # noisyGaussianSync(Producers,Learners,learner.index,i,0.1,delta,subsampling,gamma,constR)
                    budget[learner.index] = budget[learner.index]*0.5
                    # count += 1
                learner.updateThreshold(noOfRounds)
    # print(avgQuality/(len(Learners)*i))
    return roundWiseRegret, avgQuality/(len(Learners)*i)

def getParam():
    with open(parameterFileName,'r') as f:
        noOfRounds, noOfProducers, noOfLearners, targetQuality, tau, constR = f.readline().split(",")
        noOfRounds = int(noOfRounds)    
        noOfProducers = int(noOfProducers)
        noOfLearners = int(noOfLearners)
        targetQuality = int(targetQuality)
        tau = int(tau)
        constR = int(constR)
        return noOfRounds,noOfProducers,noOfLearners,targetQuality,tau,constR

def runSimulation(noOfLearners,noOfProducers,targetQuality,tau,noOfRounds,constR,simulationNumber,indivisualTotalRegrets,qualityMet,lock):
    x = np.arange(0,noOfRounds)
    np.random.seed((os.getpid() * int(time.time())) % 123456789)
    Producers, Learners ,ActualQuality, costs = initializeLearnersProducers(producerFileName=producerFileName,numberOfLearners=noOfLearners,numberOfProducers=noOfProducers,targetQuality=targetQuality,tau=tau,totalRounds=noOfRounds)
    allocationOptimal = optimalAllocation(Producers, targetQuality, ActualQuality, constR, noOfLearners)
    roundWiseRegretIndividual, roundWiseQualityIndividual = playRounds(noOfRounds=noOfRounds,Learners=Learners,tau=tau,Producers=Producers,constR=constR,ActualQuality=ActualQuality,allocationOptimal=allocationOptimal,Synchronisation=sync,costs=costs)
    lock.acquire()
    # lines = []
    # for idx in range(noOfRounds):
    #     line = str(x[idx]) + " " + str(roundWiseRegretIndividual[idx]) + "\n"
    #     lines.append(line)
    # with open(outname + '_s' + str(simulationNumber) + ".txt", "w") as f:
    #     f.writelines(lines)
    for i in range(noOfRounds):
        indivisualTotalRegrets[i] += roundWiseRegretIndividual[i]

    qualityMet.value += roundWiseQualityIndividual
    lock.release()

def main():
    #Initializing parameters, learners and producers
    try:
        noOfRounds, noOfProducers, noOfLearners, targetQuality, tau, constR = getParam()
        tau = 3 * math.log(noOfLearners*noOfRounds) / (2 * 0.1 * noOfLearners)
    except:
        print("parameters.txt doesn't contain parameters in right format. Format - <noOfRounds>,<noOfProducers>,<noOfLearners>,<targetQuality>,<tau>")
        return

    lock = multiprocessing.Lock()
    indivisualTotalRegrets = multiprocessing.Array('i',[0]*noOfRounds)
    qualityMet = multiprocessing.Value('d',0)
    simulations = []
    for simulationNumber in range(numberOfSimulations):
        print("Starting simulation " + str(simulationNumber))
        p = multiprocessing.Process(target=runSimulation,args=(noOfLearners,noOfProducers,targetQuality,tau,noOfRounds,constR,simulationNumber,indivisualTotalRegrets,qualityMet,lock))
        simulations.append(p)
        p.start()

    for simulation in simulations:
        simulation.join()
    print("Simulation Ended")

    t1 = 0
    y1 = []
    x = np.arange(0,noOfRounds)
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
        g.write(str(qualityMet.value/(numberOfSimulations*100)))

if __name__ == "__main__":
    main()
