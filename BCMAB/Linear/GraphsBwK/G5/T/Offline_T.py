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
N = 100  # Number of workers
d = N + 1
Tasks = [
    100,
    200,
    500,
    1000,
    2000,
    5000,
    10000,
    20000,
    50000,
    100000,
    200000,
    500000,
]  # Number of tasks
B = 1000
NUMBER_OF_ITERATIONS = 10000

Ratio = [[0 for _ in range(len(Tasks))] for _ in range(NUMBER_OF_ITERATIONS)]

""" Repeated Experiment """
for iter in range(NUMBER_OF_ITERATIONS):
    print("Iteration", str(iter + 1))

    """Setting up the worker"""
    Worker = []
    for i in range(N):
        mu_i = round(uniform(0, factor), 5)
        c_i = max(round(uniform(0, factor), 5), 0.00001)
        Worker.append([i, mu_i, c_i, round(mu_i / c_i, 5)])

    for t in range(len(Tasks)):
        reward_greedy, _ = greedy_algo(Worker, N, B, Tasks[t])
        OPT_LP = optlp(Worker, N, B, Tasks[t])
        Ratio[iter][t] = round(OPT_LP / reward_greedy, 5)


write_metadata_to_file(
    "Offline_T.txt",
    N,
    Tasks,
    B,
    Ratio,
)

# Ratio2 = [0 for _ in range(len(Tasks))]
# for iter in range(NUMBER_OF_ITERATIONS):
#     for t in range(len(Tasks)):
#         Ratio2[t] += Ratio[iter][t]
# for t in range(len(Tasks)):
#     Ratio2[t] = round(Ratio2[t] / NUMBER_OF_ITERATIONS, 5)

""" Plotting the Graphs and saving them """


def plot_graph():
    plt.plot(Tasks, Ratio2, label="avg")
    plt.xlabel("Tasks")
    plt.ylabel("Reward")
    plt.title("Reward wrt T")
    plt.legend()
    plt.savefig("offline_reward_T" + ".jpg")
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
