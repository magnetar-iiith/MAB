def initializeLearnersProducers(producerFileName,numberOfProducers,numberOfLearners):
    learners = []
    producers = []

    return producers,learners

def main():
    producerFileName = "producers.txt"
    print("Number of rounds")
    noOfRounds = input()
    print("Number of producers:")
    noOfProducers = input()
    print("Number of learners:")
    noOfLearners = input()
    Producers, Learners = initializeLearnersProducers(producerFileName=producerFileName)