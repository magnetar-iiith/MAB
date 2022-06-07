# -*- coding: utf-8 -*-
from CommonFunctions import *

""" Set Parameters """
dp_enabled = False
N = 10  # Number of workers
Budget = list(range(1000, 3001, 1000))  # Number of tasks
Tasks = list(range(400, 4001, 400))
if dp_enabled is True:
    Tasks = list(range(10, 101, 10))
NUMBER_OF_ITERATIONS = 300
if dp_enabled is True:
    NUMBER_OF_ITERATIONS = 30
factor = 1
alpha = 5
d = N + 1
batch_size = 1

""" Debug / Test. Uncomment line to overwrite existing value """
N = 4  # Number of workers
d = N + 1
Tasks = [100, 300, 700, 1200, 2000]
# Tasks = [10, 20, 50, 100, 200]
Budget = [100]
NUMBER_OF_ITERATIONS = 30


""" Set Up """
Regret_Greedy = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]
Regret_csb = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]
# Regret_csb_totB = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]
Regret = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]
# RHS = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]

""" Repeated Experiment """
for iter in range(NUMBER_OF_ITERATIONS):
    print("Iteration", str(iter + 1))

    """ Setting up the worker """
    Worker = []
    mu_i = round(uniform(0.9, 1), 5)
    c_i = round(uniform(0.9, 1), 5)
    Worker.append([0, mu_i, c_i, round(mu_i / c_i, 5)])
    mu_i = round(uniform(0.6, 0.8), 5)
    c_i = round(uniform(0.6, 0.8), 5)
    Worker.append([1, mu_i, c_i, round(mu_i / c_i, 5)])
    mu_i = round(uniform(0.2, 0.4), 5)
    c_i = round(uniform(0.2, 0.4), 5)
    Worker.append([2, mu_i, c_i, round(mu_i / c_i, 5)])
    mu_i = round(uniform(0, 0.1), 5)
    c_i = round(uniform(0, 0.1), 5)
    Worker.append([3, mu_i, c_i, round(mu_i / c_i, 5)])
    # print(Worker)

    for b in range(len(Budget)):
        # print("Budget", str(Budget[b]))
        for t in range(len(Tasks)):
            B = 1.575 * Tasks[t]
            # print("Task", str(Tasks[t]))

            OPT_LP = optlp(Worker, N, B, Tasks[t])
            # print(OPT_LP)

            Regret_csb[b][t] = OPT_LP - csb_w_knapsack(Worker, N, B, Tasks[t])
            # Regret_csb_totB[b][t] = OPT_LP - csb_w_knapsack(Worker, N, B, Tasks[t])

            Regret[b][t] = OPT_LP - rew(Worker, N, B, Tasks[t], alpha)

            Regret_Greedy[b][t] = OPT_LP - UCB(
                N, Tasks[t], B, Worker, batch_size, alpha, factor, "greedy"
            )

            # RHS[b][t] = sqrt(log(d * Tasks[t])) * (
            #     sqrt(N * OPT_LP) + OPT_LP * sqrt(N / B)
            # ) + N * log(d * Tasks[t]) * log(Tasks[t])
        # write_metadata_to_file(
        #     "it" + str(iter) + ".txt",
        #     RHS,
        #     Regret,
        #     Regret_csb,
        #     Regret_csb_totB,
        #     Regret_Greedy,
        # )

for b in range(len(Budget)):
    for t in range(len(Tasks)):
        Regret[b][t] = round(Regret[b][t] / NUMBER_OF_ITERATIONS, 5)
        Regret_csb[b][t] = round(Regret_csb[b][t] / NUMBER_OF_ITERATIONS, 5)
        Regret_Greedy[b][t] = round(Regret_Greedy[b][t] / NUMBER_OF_ITERATIONS, 5)


def plot_graph():
    plt.rcParams.update({"font.size": 14})
    for b in range(len(Budget)):
        plt.plot(
            Tasks,
            Regret_csb[b],
            color="blue",
            linestyle="-.",
            marker="s",
            linewidth=2,
            label="SemiBwK-RRS [21]",
        )
        plt.plot(
            Tasks,
            Regret[b],
            color="red",
            linestyle="--",
            marker="^",
            linewidth=2,
            label="CBwK-LP-UCB (our)",
        )
        plt.plot(
            Tasks,
            Regret_Greedy[b],
            color="darkgreen",
            linestyle="-",
            marker="o",
            linewidth=2,
            label="CBwK-Greedy-UCB (our)",
        )
    plt.xlabel("Rounds")
    plt.ylabel("Regret")
    plt.title("EXP4: n=4, B/T=1.575")
    plt.legend()
    plt.savefig(dest_folder + "regretvary" + ".jpg", bbox_inches="tight")
    plt.clf()


plot_graph()

""" Saving meta data about the experiment to file """


def write_metadata_to_file(filename):
    f = open(filename, "w")

    f.write("N = " + str(N))
    f.write("\n")
    f.write("Tasks = " + str(Tasks))
    f.write("\n")
    f.write("\n")
    f.write("Budget = " + str(Budget))
    f.write("\n")
    f.write("NUMBER_OF_ITERATIONS = " + str(NUMBER_OF_ITERATIONS))
    f.write("\n")
    f.write("\n")
    f.write("Regret = " + str(Regret))
    f.write("\n")
    f.write("\n")
    f.write("Regret_csb = " + str(Regret_csb))
    f.write("\n")
    f.write("\n")
    f.write("Regret_Greedy = " + str(Regret_Greedy))
    f.write("\n")
    f.write("\n")

    f.close()


write_metadata_to_file(dest_folder + "regret_T.txt")
