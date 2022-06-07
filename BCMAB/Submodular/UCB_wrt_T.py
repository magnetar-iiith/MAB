# -*- coding: utf-8 -*-
from CommonFunctions import *

""" Set Parameters """
N = 10  # Number of workers
Tasks = list(range(10, 101, 10))  # Number of tasks
Budget = [51]
NUMBER_OF_ITERATIONS = 1
alpha = 5

""" Debug / Test. Uncomment line to overwrite existing value """
N = 30  # Number of workers
d = N + 1
Tasks = list(range(10, 301, 10))  # Number of tasks
Budget = [300, 1000, 2000]
NUMBER_OF_ITERATIONS = 100


""" Set Up """
OPT_Greedy_old = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]
Regret_Greedy_old = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]
OPT_Greedy_new2 = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]
Regret_Greedy_new2 = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]
OPT_Greedy_new3 = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]
OPT_Greedy_new4 = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]
Regret_Greedy_new4 = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]

""" Repeated Experiment """
for iter in range(NUMBER_OF_ITERATIONS):
    print("Iteration", str(iter + 1))

    """ Setting up the worker """
    Worker = []
    for i in range(N):
        mu_i = round(uniform(0.1, 1), 5)
        c_i = round(uniform(0.00001, 1), 5)
        Worker.append([i, mu_i, c_i, round(mu_i / c_i, 5)])
    # print("Worker = " + str(Worker))

    for b in range(len(Budget)):
        # print("Budget = ", str(Budget[b]))
        for t in range(len(Tasks)):
            # print("Task = ", str(Tasks[t]))

            # """Old greedy algo"""
            # print("OLD")
            OPT_old, allo = greedy_algo(Worker, N, Budget[b], Tasks[t], "old")
            OPT_Greedy_old[b][t] = OPT_old
            Regret_Greedy_old[b][t] = round(
                OPT_old - UCB(N, Tasks[t], Budget[b], Worker, alpha, "old"),
                5,
            )
            # print("GREEDY WITH EQUAL DIST")
            OPT_new2, allo = greedy_algo(Worker, N, Budget[b], Tasks[t], "new2")
            OPT_Greedy_new2[b][t] = OPT_new2
            Regret_Greedy_new2[b][t] = round(
                OPT_new2 - UCB(N, Tasks[t], Budget[b], Worker, alpha, "new2"),
                5,
            )

            # OPT_new3, allo = greedy_algo(Worker, N, Budget[b], Tasks[t], "new3")
            # OPT_Greedy_new3[b][t] = OPT_new3

            # print("SELECTING ONE AT A TIME")
            OPT_new4, allo = greedy_algo(Worker, N, Budget[b], Tasks[t], "new4")
            OPT_Greedy_new4[b][t] = OPT_new4
            Regret_Greedy_new4[b][t] = round(
                OPT_new4 - UCB(N, Tasks[t], Budget[b], Worker, alpha, "new4"),
                5,
            )

    write_metadata_to_file(
        "it" + str(iter) + ".txt",
        OPT_Greedy_old,
        OPT_Greedy_new2,
        OPT_Greedy_new4,
        Regret_Greedy_old,
        Regret_Greedy_new2,
        Regret_Greedy_new4,
    )

# for b in range(len(Budget)):
#     for t in range(len(Tasks)):
#         OPT_Greedy_old[b][t] = round(OPT_Greedy_old[b][t] / NUMBER_OF_ITERATIONS, 5)
#         Regret_Greedy_old[b][t] = round(
#             Regret_Greedy_old[b][t] / NUMBER_OF_ITERATIONS, 5
#         )
#         OPT_Greedy_new2[b][t] = round(OPT_Greedy_new2[b][t] / NUMBER_OF_ITERATIONS, 5)
#         Regret_Greedy_new2[b][t] = round(
#             Regret_Greedy_new2[b][t] / NUMBER_OF_ITERATIONS, 5
#         )
#         # OPT_Greedy_new3[b][t] = round(OPT_Greedy_new3[b][t] / NUMBER_OF_ITERATIONS, 5)
#         OPT_Greedy_new4[b][t] = round(OPT_Greedy_new4[b][t] / NUMBER_OF_ITERATIONS, 5)
#         Regret_Greedy_new4[b][t] = round(
#             Regret_Greedy_new4[b][t] / NUMBER_OF_ITERATIONS, 5
#         )


# def plot_graph():
#     # plt.xscale("log")
#     for b in range(len(Budget)):
#         plt.plot(Tasks, OPT_Greedy_old[b], label="opt greedy old")
#         plt.plot(Tasks, Regret_Greedy_old[b], label="greedy ucb old")
#         plt.plot(Tasks, OPT_Greedy_new2[b], label="opt greedy new2")
#         plt.plot(Tasks, Regret_Greedy_new2[b], label="greedy ucb new2")
#         # plt.plot(Tasks, OPT_Greedy_new3[b], label="opt greedy new3")
#         plt.plot(Tasks, OPT_Greedy_new4[b], label="opt greedy new4")
#         plt.plot(Tasks, Regret_Greedy_new4[b], label="greedy ucb new4")
#     plt.xlabel("Tasks")
#     plt.ylabel("Regret")
#     plt.title("Regret wrt T")
#     plt.legend()
#     plt.savefig(dest_folder + "regretT" + ".jpg")
#     plt.clf()


# plot_graph()

# """ Saving meta data about the experiment to file """


# def write_metadata_to_file(filename):
#     f = open(filename, "w")

#     f.write("N = " + str(N))
#     f.write("\n")
#     f.write("Tasks = " + str(Tasks))
#     f.write("\n")
#     f.write("\n")
#     f.write("Budget = " + str(Budget))
#     f.write("\n")
#     f.write("NUMBER_OF_ITERATIONS = " + str(NUMBER_OF_ITERATIONS))
#     f.write("\n")
#     f.write("\n")
#     f.write("OPT_Greedy_old = " + str(OPT_Greedy_old))
#     f.write("\n")
#     f.write("\n")
#     f.write("Regret_Greedy_old = " + str(Regret_Greedy_old))
#     f.write("\n")
#     f.write("\n")
#     f.write("OPT_Greedy_new2 = " + str(OPT_Greedy_new2))
#     f.write("\n")
#     f.write("\n")
#     f.write("Regret_Greedy_new2 = " + str(Regret_Greedy_new2))
#     f.write("\n")
#     f.write("\n")
#     f.write("OPT_Greedy_new4 = " + str(OPT_Greedy_new4))
#     f.write("\n")
#     f.write("\n")
#     f.write("Regret_Greedy_new4 = " + str(Regret_Greedy_new4))
#     f.write("\n")
#     f.write("\n")

#     f.close()


# write_metadata_to_file(dest_folder + "regretT.txt")
