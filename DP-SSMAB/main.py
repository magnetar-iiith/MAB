from learner import Learner
from producer import Producer

def initializeLearnersProducers(producerFileName,numberOfProducers,numberOfLearners,targetQuality,tau): #Initializing producers and learners
    learners = []
    producers = []
    for i in range( numberOfLearners ):
        learners.append(Learner(i,numberOfProducers,tau,targetQuality))
    f = open(producerFileName, 'r')
    for i in range(numberOfProducers):
        index, cost, quality, capacity = f.readline().split(",")
        producers.append(Producer(int(index),float(cost),int(capacity),float(quality)))
    return producers, learners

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
    Producers, Learners = initializeLearnersProducers(producerFileName=producerFileName,numberOfLearners=noOfLearners,numberOfProducers=noOfProducers,targetQuality=targetQuality,tau=tau)
    
    # Main Loop
    for i in range(noOfRounds):
        for learner in Learners:
            if i <= tau:
                allocation = [1 for k in range(noOfProducers)]
            else:
                allocation = learner.getOptimalAllocation(Producers, constR)
            realization = learner.playAllocationOwn(allocation,i,Producers)
            # Add synchronisation here
            # Add regret calculation and quality calculation here

    # Plot Graphs

if __name__ == "__main__":
    main()
