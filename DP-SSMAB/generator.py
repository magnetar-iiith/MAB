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
        entry = str(i) + "," + str(int(round(random.random(),2)*100)) + "," + str(int(round(random.random(),2)*100)) + "," + str(random.randint(1,4)) +"\n"
        f.write(entry)
    f.close()


def main():
    generatProducers()


if __name__ == "__main__":
    main()
