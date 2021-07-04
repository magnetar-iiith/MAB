from learner import Learner
from producer import Producer
from planner import *

def initializeLearnersProducers(producerFileName,numberOfProducers,numberOfLearners,targetQuality,tau): #Initializing producers and learners
    learners = []
    producers = []
    Quality = []
    for i in range( numberOfLearners ):
        learners.append(Learner(i,numberOfProducers,tau,targetQuality))
    f = open(producerFileName, 'r')
    for i in range(numberOfProducers):
        index, cost, quality, capacity = f.readline().split(",")
        producers.append(Producer(int(index),float(cost),int(capacity),float(quality)))
        Quality.append(float(quality))
    return producers, learners, Quality

def manualInput(): #manual input mode
    print("Number of rounds")
    noOfRounds = input()
    print("Number of producers:")
    noOfProducers = input()
    print("Number of learners:")
    noOfLearners = input()
    print("Threshold Quality:")
    targetQuality = input()
    print("Tau Value:")
    tau = input()
    print("Const R:")
    constR = input()
    return int(noOfRounds), int(noOfProducers), int(noOfLearners), float(targetQuality), int(tau), float(constR)

def main():
    #Initializing parameters, learners and producers
    parameterFileName = "parameters.txt"
    producerFileName = "producers.txt"
    print("1 for manual parameter inputs, else parameters taken from parameters.txt")
    modeOfInput = input()
    if modeOfInput == 1:
        noOfRounds, noOfProducers, noOfLearners, targetQuality, tau, constR = manualInput() 
    else:
        f = open(parameterFileName, 'r')
        try:
            noOfRounds, noOfProducers, noOfLearners, targetQuality, tau, constR = f.readline().split(",")
            noOfRounds = int(noOfRounds)
            noOfProducers = int(noOfProducers)
            noOfLearners = int(noOfLearners)
            targetQuality = float(targetQuality)
            tau = float(tau)
            constR = float(constR)
        except:
            print("parameters.txt doesn't contain parameters in right format. Format - <noOfRounds>,<noOfProducers>,<noOfLearners>,<targetQuality>,<tau>")
            return
    Producers, Learners, ActualQuality = initializeLearnersProducers(producerFileName=producerFileName,numberOfLearners=noOfLearners,numberOfProducers=noOfProducers,targetQuality=targetQuality,tau=tau)
    allocationOptimal = optimalAllocation(Producers, targetQuality, ActualQuality, constR)
    # Main Loop
    totalRegrets = [[] for i in range(noOfLearners)]
    averageQualities = [[] for i in range(noOfLearners)]
    for i in range(noOfRounds):
        j = 0
        # print("Allocations in Round " + str(i))
        for learner in Learners:
            if i <= tau:
                allocation = [1 for k in range(noOfProducers)]
            else:
                allocation = learner.getOptimalAllocation(Producers, constR)
            realization = learner.playAllocationOwn(allocation,i,Producers)
            # print(allocation)
            regret = calculateRegret(ActualQuality,allocationOptimal,allocation)
            avgQuality = averageQualityForAllocation(ActualQuality,allocation)
            totalRegrets[j].append(regret)
            averageQualities[j].append(avgQuality)
            if (i+1)%((i+1)/5) == 0:
                # print("Synchronisation called")
                perfectSync(Producers,Learners,learner.index,i)
            j += 1
    
    # print("Optimal Allocation :")
    # print(allocationOptimal)
    # print("Quality for optimal Allocation :")
    # print(averageQualityForAllocation(ActualQuality,allocationOptimal))
    # for i in range(noOfLearners):
    # #     print("Regrets for learner " + str(i))
    # #     print(totalRegrets[1])
    #     print("avgQualities for learner " + str(i))
    #     print(averageQualities[1])
    # Plot Graphs

if __name__ == "__main__":
    main()
