# -*- coding: utf-8 -*-
from CommonFunctions import *

""" Set Parameters """
dp_enabled = False
N = 10  # Number of workers
T = 10000  # Number of tasks
if dp_enabled is True:
    Budget = list(range(1000, 6001, 500))
    NUMBER_OF_ITERATIONS = 30
else:
    Budget = list(range(1000, 50001, 1000))
    NUMBER_OF_ITERATIONS = 1
batch_size = 1
factor = 1
alpha = 2

""" Debug / Test. Uncomment line to overwrite existing value """
N = 10  # Number of workers
# T = 100  # Number of tasks
# Budget = list(range(1000, 1001, 500))
# batch_size = 100
# NUMBER_OF_ITERATIONS = 50


""" Set Up """
epsilonB = [[0 for _ in range(len(Budget))] for _ in range(2)]
for b in range(len(Budget)):
    epsilonB[0][b] = int(Budget[b] ** (1 / 2))
    epsilonB[1][b] = int(Budget[b] ** (2 / 3))
Regret_Greedy = [0 for _ in range(len(Budget))]
Regret_Budget_Separated_Greedy = [[0 for _ in range(len(Budget))] for _ in range(2)]
Regret_DP = [0 for _ in range(len(Budget))]
Regret_Budget_Separated_DP = [[0 for _ in range(len(Budget))] for _ in range(2)]

""" Repeated Experiment """
for iter in range(NUMBER_OF_ITERATIONS):
    print("Iteration", str(iter + 1))

    """Setting up the worker"""
    Worker = []
    for i in range(N):
        mu_i = round(uniform(factor / 10, factor), 5)
        c_i = randint(1, 10)
        Worker.append([i, mu_i, c_i, round(mu_i / c_i, 5)])
    Worker.sort(key=lambda x: x[bangperbuck], reverse=True)
    # print(Worker)

    Reward_from_Greedy_Algorithm = []
    Reward_from_DP_Algorithm = []
    for b in range(len(Budget)):
        # print("Budget =", str(Budget[b]))
        reward_greedy, _ = greedy_algo(Worker, N, Budget[b], T)
        Reward_from_Greedy_Algorithm.append(reward_greedy)
        if dp_enabled is True:
            reward_dp, _ = dp_algo(Worker, N, Budget[b], T)
            Reward_from_DP_Algorithm.append(reward_dp)
        Worker.sort(key=lambda x: x[id], reverse=False)

        oracle = "greedy"
        """ UCB """
        Regret_Greedy[b] += reward_greedy - UCB(
            N, T, Budget[b], Worker, batch_size, alpha, factor, oracle
        )

        """ Epsilon Greedy """
        """ 0: eB = B^(1/2)      1: eB = B^(2/3) """
        for idx in range(2):
            Regret_Budget_Separated_Greedy[idx][b] += reward_greedy - epsilon_greedy(
                idx, N, T, Budget[b], Worker, epsilonB[idx][b], oracle
            )

        if dp_enabled is True:
            oracle = "dp"
            """ UCB """
            Regret_DP[b] += reward_dp - UCB(
                N, T, Budget[b], Worker, batch_size, alpha, factor, oracle
            )

            """ Epsilon Greedy """
            """ 0: eB = B^(1/2)      1: eB = B^(2/3) """
            for idx in range(2):
                Regret_Budget_Separated_DP[idx][b] += reward_dp - epsilon_greedy(
                    idx, N, T, Budget[b], Worker, epsilonB[idx][b], oracle
                )


for b in range(len(Budget)):
    Regret_Greedy[b] = round(Regret_Greedy[b] / NUMBER_OF_ITERATIONS, 5)
    for idx in range(2):
        Regret_Budget_Separated_Greedy[idx][b] = round(
            Regret_Budget_Separated_Greedy[idx][b] / NUMBER_OF_ITERATIONS, 5
        )

    if dp_enabled is True:
        Regret_DP[b] = round(Regret_DP[b] / NUMBER_OF_ITERATIONS, 5)
        for idx in range(2):
            Regret_Budget_Separated_DP[idx][b] = round(
                Regret_Budget_Separated_DP[idx][b] / NUMBER_OF_ITERATIONS, 5
            )

""" Plotting the Graphs and saving them """


def plot_graph():
    plt.plot(Budget, Regret_Greedy, label="greedy ucb")
    plt.plot(Budget, Regret_Budget_Separated_Greedy[0], label="greedy epsilon 1/2")
    plt.plot(Budget, Regret_Budget_Separated_Greedy[1], label="greedy epsilon 2/3")

    if dp_enabled is True:
        plt.plot(Budget, Regret_DP, label="dp ucb")
        plt.plot(Budget, Regret_Budget_Separated_DP[0], label="dp epsilon 1/2")
        plt.plot(Budget, Regret_Budget_Separated_DP[1], label="dp epsilon 2/3")

    plt.xlabel("Budget")
    plt.ylabel("Regret")
    # plt.ylim(-10, 50)
    plt.title("Regret wrt B")
    plt.legend()
    if dp_enabled is True:
        plt.savefig(dest_folder + "ucb_greedy_B" + ".jpg")
    else:
        plt.savefig(dest_folder + "ucb_greedy_B_onlyGreedy" + ".jpg")
    plt.clf()


plot_graph()

""" Saving meta data about the experiment to file """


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

    f.write("Regret_Greedy = " + str(Regret_Greedy))
    f.write("\n")
    f.write("\n")
    f.write("Regret_epsilon_1/2 = " + str(Regret_Budget_Separated_Greedy[0]))
    f.write("\n")
    f.write("\n")
    f.write("Regret_epsilon_2/3 = " + str(Regret_Budget_Separated_Greedy[1]))
    f.write("\n")
    f.write("\n")
    f.write("Reward_from_Greedy_Algorithm = " + str(Reward_from_Greedy_Algorithm))
    f.write("\n")
    f.write("\n")

    if dp_enabled is True:
        f.write("Regret_DP = " + str(Regret_DP))
        f.write("\n")
        f.write("\n")
        f.write("Regret_epsilon_1/2 = " + str(Regret_Budget_Separated_DP[0]))
        f.write("\n")
        f.write("\n")
        f.write("Regret_epsilon_2/3 = " + str(Regret_Budget_Separated_DP[1]))
        f.write("\n")
        f.write("\n")
        f.write("Reward_from_DP_Algorithm = " + str(Reward_from_DP_Algorithm))
        f.write("\n")
        f.write("\n")

    f.close()


if dp_enabled is True:
    write_metadata_to_file(dest_folder + "meta_data_B.txt")
else:
    write_metadata_to_file(dest_folder + "meta_data_B_onlyGreedy.txt")
