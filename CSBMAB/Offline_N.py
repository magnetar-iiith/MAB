from CommonFunctions import *

""" Set Parameters """
# N = 2  # Number of workers
# T = 100  # Number of tasks
# Budget = list(range(10, 1001, 10))
# NUMBER_OF_ITERATIONS = 5
factor = 1

""" Debug / Test. Uncomment line to overwrite existing value """
Number_of_arms = [
    1,
    2,
    5,
    10,
    20,
    50,
    100,
    200,
    500,
]  # Number of workers
T = 1000  # Number of tasks
B = 1000
NUMBER_OF_ITERATIONS = 10000

Ratio = [[0 for _ in range(len(Number_of_arms))] for _ in range(NUMBER_OF_ITERATIONS)]

""" Repeated Experiment """
for iter in range(NUMBER_OF_ITERATIONS):
    print("Iteration", str(iter + 1))

    for n in range(len(Number_of_arms)):

        """Setting up the worker"""
        Worker = []
        for i in range(Number_of_arms[n]):
            mu_i = round(uniform(0, factor), 5)
            c_i = max(round(uniform(0, factor), 5), 0.0001)
            Worker.append([i, mu_i, c_i, round(mu_i / c_i, 5)])

        reward_greedy, _ = greedy_algo(Worker, Number_of_arms[n], B, T)
        OPT_LP = optlp(Worker, Number_of_arms[n], B, T)
        Ratio[iter][n] = round(OPT_LP / reward_greedy, 5)


write_metadata_to_file(
    "Offline_N.txt",
    Number_of_arms,
    T,
    B,
    Ratio,
)

# Ratio2 = [0 for _ in range(len(Number_of_arms))]
# for iter in range(NUMBER_OF_ITERATIONS):
#     for n in range(len(Number_of_arms)):
#         Ratio2[n] += Ratio[iter][n]
# for n in range(len(Number_of_arms)):
#     Ratio2[n] = round(Ratio2[n] / NUMBER_OF_ITERATIONS, 5)

""" Plotting the Graphs and saving them """


def plot_graph():
    plt.plot(Number_of_arms, Ratio2, label="avg")
    plt.xlabel("Number_of_arms")
    plt.ylabel("Reward")
    plt.title("Reward wrt N")
    plt.legend()
    plt.savefig("offline_reward_N" + ".jpg")
    plt.clf()


# plot_graph()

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
    f.write("worst = " + str(Greedy_worst))
    f.write("\n")
    f.write("\n")
    # f.write("OPT-worst = " + str(OPT_worst))
    # f.write("\n")
    # f.write("\n")
    f.close()


# write_metadata_to_file(dest_folder + "offline_reward_B.txt")
