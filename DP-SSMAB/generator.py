import random

def generatProducers():
    parameterFileName = "parameters.txt"
    producerFileName = "producers.txt"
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
    f.close()

    f = open(producerFileName,'w')
    for i in range(noOfProducers):
        cost = random.randint(60, 100)
        quality = random.randint(75, 100)
        for j in range(noOfLearners):
            entry = str(i) + "," + str(cost) + "," + str(quality) + "," + str(random.randint(1,50)) +"\n"
            f.write(entry)
    f.close()


def main():
    generatProducers()


if __name__ == "__main__":
    main()
