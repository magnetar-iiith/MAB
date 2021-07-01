# -*- coding: utf-8 -*-
from CommonFunctions import *

""" Set Parameters """
dp_enabled = False
N = 10  # Number of workers
Budget = list(range(1000, 3001, 1000))  # Number of tasks
Tasks = list(range(300, 3901, 300))
if dp_enabled is True:
    Tasks = list(range(10, 101, 10))
NUMBER_OF_ITERATIONS = 1000
if dp_enabled is True:
    NUMBER_OF_ITERATIONS = 30
batch_size = 1
factor = 1
alpha = 2

""" Debug / Test. Uncomment line to overwrite existing value """
# N = 10  # Number of workers
Tasks = list(range(100, 1001, 100))  # Number of tasks
Budget = list(range(1000, 3001, 1000))
# batch_size = 100
NUMBER_OF_ITERATIONS = 5


""" Set Up """
epsilonB = [[0 for _ in range(len(Budget))] for _ in range(2)]
for b in range(len(Budget)):
    epsilonB[0][b] = int(Budget[b] ** (1 / 2))
    epsilonB[1][b] = int(Budget[b] ** (2 / 3))
Regret_Greedy = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]
Regret_Budget_Separated_Greedy = [
    [[0 for _ in range(len(Tasks))] for _ in range(2)] for _ in range(len(Budget))
]
Regret_DP = [[0 for _ in range(len(Tasks))] for _ in range(len(Budget))]
Regret_Budget_Separated_DP = [
    [[0 for _ in range(len(Tasks))] for _ in range(2)] for _ in range(len(Budget))
]

""" Repeated Experiment """
for iter in range(NUMBER_OF_ITERATIONS):
    print("Iteration", str(iter + 1))

    """ Setting up the worker """
    Worker = []
    for i in range(N):
        mu_i = uniform(factor / 10, factor)
        c_i = randint(1, 10)
        Worker.append([i, mu_i, c_i, round(mu_i / c_i, 5)])
    Worker.sort(key=lambda x: x[bangperbuck], reverse=True)
    # print(Worker)

    Reward_from_Greedy_Algorithm = [[] for _ in range(len(Budget))]
    Reward_from_DP_Algorithm = [[] for _ in range(len(Budget))]
    for b in range(len(Budget)):
        # print("Budget", str(Budget[b]))
        for t in range(len(Tasks)):
            # print("Task", str(Tasks[t]))
            reward_greedy, _ = greedy_algo(Worker, N, Budget[b], Tasks[t])
            Reward_from_Greedy_Algorithm[b].append(reward_greedy)
            if dp_enabled is True:
                reward_dp, _ = dp_algo(Worker, N, Budget[b], Tasks[t])
                Reward_from_DP_Algorithm[b].append(reward_dp)
            Worker.sort(key=lambda x: x[id], reverse=False)

            oracle = "greedy"
            """ UCB """
            Regret_Greedy[b][t] += reward_greedy - UCB(
                N, Tasks[t], Budget[b], Worker, batch_size, alpha, factor, oracle
            )

            """ Epsilon Greedy """
            """ 0: eB = B^(1/2)      1: eB = B^(2/3) """
            for idx in range(1):
                Regret_Budget_Separated_Greedy[b][idx][
                    t
                ] = reward_greedy - epsilon_greedy(
                    idx, N, Tasks[t], Budget[b], Worker, epsilonB[idx][b], oracle
                )

            if dp_enabled is True:
                oracle = "dp"
                """ UCB """
                Regret_DP[b][t] += reward_dp - UCB(
                    N, Tasks[t], Budget[b], Worker, batch_size, alpha, factor, oracle
                )

                """ Epsilon Greedy """
                """ 0: eB = B^(1/2)      1: eB = B^(2/3) """
                for idx in range(2):
                    Regret_Budget_Separated_DP[b][idx][t] = reward_dp - epsilon_greedy(
                        idx, N, Tasks[t], Budget[b], Worker, epsilonB[idx][b], oracle
                    )

""" Taking Average Regret over Iterations """
for b in range(len(Budget)):
    for t in range(len(Tasks)):
        # Regret_Greedy[b][t] = round(Regret_Greedy[b][t] / NUMBER_OF_ITERATIONS, 5)
        for idx in range(1):
            Regret_Budget_Separated_Greedy[b][idx][t] = round(
                Regret_Budget_Separated_Greedy[b][idx][t] / NUMBER_OF_ITERATIONS, 5
            )
        if dp_enabled is True:
            Regret_DP[b][t] = round(Regret_DP[b][t] / NUMBER_OF_ITERATIONS, 5)
            for idx in range(2):
                Regret_Budget_Separated_DP[b][idx][t] = round(
                    Regret_Budget_Separated_DP[b][idx][t] / NUMBER_OF_ITERATIONS, 5
                )


""" Plotting the Graphs and saving them """


def plot_graph():
    for b in range(len(Budget)):
        # plt.plot(
        #     Tasks, Regret_Greedy[b], label="greedy ucb for budget = " + str(Budget[b])
        # )
        plt.plot(
            Tasks,
            Regret_Budget_Separated_Greedy[b][0],
            label="greedy epsilon 1/2 for budget = " + str(Budget[b]),
        )
        # plt.plot(
        #     Tasks,
        #     Regret_Budget_Separated_Greedy[b][1],
        #     label="greedy epsilon 2/3 for budget = " + str(Budget[b]),
        # )
        if dp_enabled is True:
            plt.plot(Tasks, Regret_DP[b], label="dp ucb for budget = " + str(Budget[b]))
            plt.plot(
                Tasks,
                Regret_Budget_Separated_DP[b][0],
                label="dp epsilon 1/2 for budget = " + str(Budget[b]),
            )
            # plt.plot(
            #     Tasks,
            #     Regret_Budget_Separated_DP[b][1],
            #     label="dp epsilon 2/3 for budget = " + str(Budget[b]),
            # )

    plt.xlabel("Tasks")
    plt.ylabel("Regret")
    # plt.ylim(-10, 50)
    plt.title("Regret wrt T")
    plt.legend()
    if dp_enabled is True:
        plt.savefig(dest_folder + "ucb_greedy_T" + ".jpg")
    else:
        plt.savefig(dest_folder + "ucb_greedy_T_onlyGreedy" + ".jpg")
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
    f.write("\n")

    # f.write("Regret_Greedy = " + str(Regret_Greedy))
    # f.write("\n")
    # f.write("\n")
    f.write("Regret_epsilon = " + str(Regret_Budget_Separated_Greedy))
    f.write("\n")
    f.write("\n")
    # f.write("Regret_epsilon_2/3 = " + str(Regret_Budget_Separated_Greedy[1]))
    # f.write("\n")
    # f.write("\n")
    f.write("Reward_from_Greedy_Algorithm = " + str(Reward_from_Greedy_Algorithm))
    f.write("\n")
    f.write("\n")

    if dp_enabled is True:
        f.write("Regret_DP = " + str(Regret_DP))
        f.write("\n")
        f.write("\n")
        f.write("Regret_epsilon = " + str(Regret_Budget_Separated_DP))
        f.write("\n")
        f.write("\n")
        # f.write("Regret_epsilon_2/3 = " + str(Regret_Budget_Separated_DP[1]))
        # f.write("\n")
        # f.write("\n")
        f.write("Reward_from_DP_Algorithm = " + str(Reward_from_DP_Algorithm))
        f.write("\n")

    f.close()


if dp_enabled is True:
    write_metadata_to_file(dest_folder + "meta_data_T.txt")
else:
    write_metadata_to_file(dest_folder + "meta_data_T_onlyGreedy.txt")
