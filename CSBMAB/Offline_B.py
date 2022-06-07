from CommonFunctions import *

""" Set Parameters """
# N = 2  # Number of workers
# T = 100  # Number of tasks
# Budget = list(range(10, 1001, 10))
# NUMBER_OF_ITERATIONS = 5
factor = 1
alpha = 5
batch_size = 1

""" Debug / Test. Uncomment line to overwrite existing value """
N = 2  # Number of workers
d = N + 1
T = 1000  # Number of tasks
Budget = [1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500]
NUMBER_OF_ITERATIONS = 100

Ratio = [[0 for _ in range(len(Budget))] for _ in range(NUMBER_OF_ITERATIONS)]

""" Repeated Experiment """
for iter in range(NUMBER_OF_ITERATIONS):
    print("Iteration", str(iter + 1))

    """Setting up the worker"""
    Worker = []
    for i in range(N):
        mu_i = round(uniform(0, factor), 5)
        c_i = round(uniform(0, factor), 5)
        Worker.append([i, mu_i, c_i, round(mu_i / c_i, 5)])

    for b in range(len(Budget)):
        reward_greedy, _ = greedy_algo(Worker, N, Budget[b], T)
        OPT_LP = optlp(Worker, N, Budget[b], T)
        Ratio[iter][b] = round(OPT_LP / reward_greedy, 5)
        if Ratio[iter][b] > 2.0:
            print(Worker)
            print(reward_greedy)
            print(OPT_LP)


write_metadata_to_file(
    "Offline_B.txt",
    N,
    T,
    Budget,
    Ratio,
)

Ratio2 = [0 for _ in range(len(Budget))]
for iter in range(NUMBER_OF_ITERATIONS):
    for b in range(len(Budget)):
        Ratio2[b] = max(Ratio2[b], Ratio[iter][b])

print(max(Ratio2))
# for b in range(len(Budget)):
#     Ratio2[b] = round(Ratio2[b] / NUMBER_OF_ITERATIONS, 5)

""" Plotting the Graphs and saving them """


def plot_graph():
    plt.plot(Budget, Ratio2, label="avg")
    plt.xlabel("Budget")
    plt.ylabel("Reward")
    plt.title("Reward wrt B")
    plt.legend()
    plt.savefig("offline_reward" + ".jpg")
    plt.clf()


plot_graph()

# """ Saving meta data about the experiment to file """


def write_metadata_to_file(filename):
    f = open(filename, "w")

    f.write("N = " + str(N))
    f.write("\n")
    f.write("T = " + str(T))
    f.write("\n")
    f.write("\n")
    f.write("Budget = " + str(Budget))
    f.write("\n")
    f.write("NUMBER_OF_ITERATIONS = " + str(NUMBER_OF_ITERATIONS))
    f.write("\n")
    f.write("\n")
    f.write("avg = " + str(Greedy_avg))
    f.write("\n")
    f.write("\n")
    # f.write("DP = " + str(DP))
    # f.write("\n")
    # f.write("\n")
    # f.write("OPT-avg = " + str(OPT_avg))
    # f.write("\n")
    # f.write("\n")
    # f.write("worst = " + str(Greedy_worst))
    # f.write("\n")
    # f.write("\n")
    # f.write("OPT-worst = " + str(OPT_worst))
    # f.write("\n")
    # f.write("\n")
    f.close()


# write_metadata_to_file(dest_folder + "offline_reward.txt")
