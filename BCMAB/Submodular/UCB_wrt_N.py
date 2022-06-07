from CommonFunctions import *

""" Set Parameters """
Number_of_arms = list(range(2, 31, 1))  # Number of workers
T = 50  # Number of tasks
B = 100
NUMBER_OF_ITERATIONS = 5
alpha = 5

""" Debug / Test. Uncomment line to overwrite existing value """
Number_of_arms = list(range(2, 31, 2))  # Number of workers
T = 200  # Number of tasks
B = 1000  # Budget
NUMBER_OF_ITERATIONS = 30

OPT_Greedy_old = [0 for _ in range(len(Number_of_arms))]
Regret_Greedy_old = [0 for _ in range(len(Number_of_arms))]
OPT_Greedy_new2 = [0 for _ in range(len(Number_of_arms))]
Regret_Greedy_new2 = [0 for _ in range(len(Number_of_arms))]
OPT_Greedy_new3 = [0 for _ in range(len(Number_of_arms))]
OPT_Greedy_new4 = [0 for _ in range(len(Number_of_arms))]
Regret_Greedy_new4 = [0 for _ in range(len(Number_of_arms))]

""" Repeated Experiment """
for iter in range(NUMBER_OF_ITERATIONS):
    print("Iteration", str(iter + 1))

    for n in range(len(Number_of_arms)):
        # print("Number of arms = " + str(Number_of_arms[n]))

        """Setting up the worker"""
        Worker = []
        for i in range(Number_of_arms[n]):
            mu_i = round(uniform(0.1, 1), 5)
            c_i = round(uniform(0.00001, 1), 5)
            Worker.append([i, mu_i, c_i, round(mu_i / c_i, 5)])
        # print("Worker = " + str(Worker))

        # """Old greedy algo"""
        # print("OLD")
        OPT_old, allo = greedy_algo(Worker, Number_of_arms[n], B, T, "old")
        OPT_Greedy_old[n] = OPT_old
        Regret_Greedy_old[n] = round(
            OPT_old - UCB(Number_of_arms[n], T, B, Worker, alpha, "old"),
            5,
        )

        """New greedy algo"""
        # print("GREEDY WITH EQUAL DIST")
        OPT_new2, allo = greedy_algo(Worker, Number_of_arms[n], B, T, "new2")
        OPT_Greedy_new2[n] = OPT_new2
        Regret_Greedy_new2[n] = round(
            OPT_new2 - UCB(Number_of_arms[n], T, B, Worker, alpha, "new2"),
            5,
        )

        # OPT_new3, allo = greedy_algo(Worker, Number_of_arms[n], B, T, "new3")
        # OPT_Greedy_new3[n] = OPT_new3

        # print("SELECTING ONE AT A TIME")
        OPT_new4, allo = greedy_algo(Worker, Number_of_arms[n], B, T, "new4")
        OPT_Greedy_new4[n] = OPT_new4
        Regret_Greedy_new4[n] = round(
            OPT_new4 - UCB(Number_of_arms[n], T, B, Worker, alpha, "new4"),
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


# for n in range(len(Number_of_arms)):
#     OPT_Greedy_old[n] = round(OPT_Greedy_old[n] / NUMBER_OF_ITERATIONS, 5)
#     Regret_Greedy_old[n] = round(Regret_Greedy_old[n] / NUMBER_OF_ITERATIONS, 5)
#     OPT_Greedy_new2[n] = round(OPT_Greedy_new2[n] / NUMBER_OF_ITERATIONS, 5)
#     Regret_Greedy_new2[n] = round(Regret_Greedy_new2[n] / NUMBER_OF_ITERATIONS, 5)
#     # OPT_Greedy_new3[n] = round(OPT_Greedy_new3[n] / NUMBER_OF_ITERATIONS, 5)
#     OPT_Greedy_new4[n] = round(OPT_Greedy_new4[n] / NUMBER_OF_ITERATIONS, 5)
#     Regret_Greedy_new4[n] = round(Regret_Greedy_new4[n] / NUMBER_OF_ITERATIONS, 5)

# """ Plotting the Graphs and saving them """


# def plot_graph():
#     plt.plot(Number_of_arms, OPT_Greedy_old, label="opt greedy old")
#     plt.plot(Number_of_arms, Regret_Greedy_old, label="greedy ucb old")
#     plt.plot(Number_of_arms, OPT_Greedy_new2, label="opt greedy new2")
#     plt.plot(Number_of_arms, Regret_Greedy_new2, label="greedy ucb new2")
#     # plt.plot(Number_of_arms, OPT_Greedy_new3, label="opt greedy new3")
#     plt.plot(Number_of_arms, OPT_Greedy_new4, label="opt greedy new4")
#     plt.plot(Number_of_arms, Regret_Greedy_new4, label="greedy ucb new4")
#     plt.xlabel("Number of arms")
#     plt.ylabel("Regret")
#     plt.title("Regret wrt N")
#     plt.legend()
#     plt.savefig(dest_folder + "regretN" + ".jpg")
#     plt.clf()


# plot_graph()

# # """ Saving meta data about the experiment to file """


# def write_metadata_to_file(filename):
#     f = open(filename, "w")

#     f.write("N = " + str(Number_of_arms))
#     f.write("\n")
#     f.write("T = " + str(T))
#     f.write("\n")
#     f.write("\n")
#     f.write("Budget = " + str(B))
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


# write_metadata_to_file(dest_folder + "regretN.txt")
