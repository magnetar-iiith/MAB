# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
from random import randint, triangular, uniform
from math import sqrt, log
from copy import deepcopy

""" Saving graphs """
dest_folder = "./GraphsUCB/"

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
# T = 10000  # Number of tasks
# Budget = list(range(1000, 8001, 1000))
# batch_size = 100
# NUMBER_OF_ITERATIONS = 8

""" Enumerating Indices """
id = 0
value = 1
cost = 2
bangperbuck = 3

""" Ratios """
worst_approx_ratio = 0  # Opt / Algo
average_approx_ratio = 0  # Opt / Algo

"""# Finding Best Arm"""


def f(superarm):
    vi = 0
    for arm in superarm:
        vi += arm[value]
    return round(vi, 5)


def f2(superarm_values):
    vi = 0
    for val in superarm_values:
        vi += val
    return round(vi, 5)


def c(superarm):
    ci = 0
    for arm in superarm:
        ci += arm[cost]
    return ci


""" 2-approx Greedy Algorithm"""


def greedy_algo(Worker, B, T):

    if T <= 0 or B <= 0:
        return 0, [[]]

    Worker.sort(key=lambda x: x[bangperbuck], reverse=True)
    Set_of_superarms = []
    for t in range(T):
        Set_of_superarms.append([])

    i = 0
    t = 0
    while i < N:
        if Worker[i][cost] <= B:
            if len(Set_of_superarms[t]) > 0 and Set_of_superarms[t][-1] == Worker[i]:
                i += 1
                continue
            Set_of_superarms[t].append(Worker[i])
            B -= Worker[i][cost]
            t = (t + 1) % T
        else:
            i += 1

    Reward = 0
    for t in range(T):
        Reward += f(Set_of_superarms[t])
    return Reward, Set_of_superarms


""" Optimal DP Algorithm """


def dp_algo(Worker, B, T):

    if T <= 0 or B <= 0:
        return 0, [[]]

    """For any task"""
    dp = [[0 for _ in range(B + 1)] for _ in range(N)]
    max_val_at = [[0 for _ in range(B + 1)] for _ in range(N)]
    freq = [0 for _ in range(N)]
    Worker.sort(key=lambda x: x[cost], reverse=False)

    for i in range(0, N):
        for b in range(B + 1):
            for t in range(T + 1):
                if Worker[i][cost] * t > b:
                    break
                if Worker[i][value] * t + dp[i - 1][b - Worker[i][cost] * t] > dp[i][b]:
                    dp[i][b] = Worker[i][value] * t + dp[i - 1][b - Worker[i][cost] * t]
                    max_val_at[i][b] = t

    """ Get Allocation """
    rem_bud = B
    for i in range(N - 1, -1, -1):
        freq[i] = max_val_at[i][rem_bud]
        rem_bud -= Worker[i][cost] * freq[i]

    Set_of_superarms = []
    for t in range(T):
        Set_of_superarms.append([])
    for i in range(N):
        for t in range(freq[i]):
            Set_of_superarms[t].append(Worker[i])

    return dp[N - 1][B], Set_of_superarms


""" UCB helper functions """


def observe(Worker, i):
    return round(triangular(factor / 10, factor, Worker[i][value]), 5)


def update_estimate(mu_hat, observed_val, N_selected_count):
    return round((mu_hat * N_selected_count + observed_val) / (N_selected_count + 1), 5)


""" Unknown Setting Algorithms """

""" UCB """


def UCB(N, T, B, Worker, oracle):
    N_selected_count = [1 for _ in range(N)]
    mu_hat = [0 for _ in range(N)]
    budget_consumed = 0

    """ Initialization Step """
    t = 0
    Rewards_UCB = 0
    expected_observed_reward = []
    for i in range(N):
        if budget_consumed + Worker[i][cost] <= B:
            mu_hat[i] = observe(Worker, i)
            budget_consumed += Worker[i][cost]
            expected_observed_reward.append(Worker[i][value])
    Rewards_UCB = f2(expected_observed_reward)

    """ Iterative Step """
    for t in range(1, T):
        Estimated_Worker = deepcopy(Worker)
        for i in range(N):
            Estimated_Worker[i][value] = round(
                min(mu_hat[i] + sqrt(alpha * log(t + 1) / N_selected_count[i]), factor),
                5,
            )
        if oracle == "greedy":
            _, selected_superarms = greedy_algo(
                Estimated_Worker, B - budget_consumed, T - t
            )
        elif oracle == "dp":
            _, selected_superarms = dp_algo(
                Estimated_Worker, B - budget_consumed, T - t
            )
        for task_number in range(batch_size):
            if t + task_number > len(selected_superarms):
                break
            expected_observed_reward = []
            for arm in selected_superarms[task_number]:
                observed_val = observe(Worker, arm[id])
                expected_observed_reward.append(Worker[arm[id]][value])
                mu_hat[arm[id]] = update_estimate(
                    mu_hat[arm[id]], observed_val, N_selected_count[arm[id]]
                )
                budget_consumed += Worker[arm[id]][cost]
                N_selected_count[arm[id]] += 1
            Rewards_UCB += f2(expected_observed_reward)
    return Rewards_UCB


""" Epsilon Greedy """


def epsilon_greedy(idx, N, T, B, Worker, explore_budget, oracle):
    mu_hat = [0 for _ in range(N)]
    budget_consumed = 0
    t = 0
    Rewards_Budget_Separated = 0

    """ explore """
    cum_cost = 0
    for i in range(N):
        cum_cost += Worker[i][cost]
    while cum_cost + budget_consumed <= explore_budget and t < T:
        expected_observed_reward = []
        for i in range(N):
            observed_val = observe(Worker, i)
            expected_observed_reward.append(Worker[i][value])
            mu_hat[i] = update_estimate(mu_hat[i], observed_val, t)
        Rewards_Budget_Separated += f2(expected_observed_reward)
        t += 1
        budget_consumed += cum_cost

    """ exploit """
    Estimated_Worker = deepcopy(Worker)
    for i in range(N):
        Estimated_Worker[i][value] = mu_hat[i]
    if oracle == "greedy":
        _, exploit_allocation = greedy_algo(
            Estimated_Worker, B - budget_consumed, T - t
        )
    if oracle == "dp":
        _, exploit_allocation = dp_algo(Estimated_Worker, B - budget_consumed, T - t)
    exploit_reward = 0
    for superarm in exploit_allocation:
        expected_observed_reward = []
        for arm in superarm:
            expected_observed_reward.append(Worker[arm[id]][value])
        exploit_reward += f2(expected_observed_reward)
    Rewards_Budget_Separated += exploit_reward
    # print(N)
    # print(T)
    # print(B)
    # print(Rewards_UCB)
    return Rewards_Budget_Separated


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
            reward_greedy, _ = greedy_algo(Worker, Budget[b], Tasks[t])
            Reward_from_Greedy_Algorithm[b].append(reward_greedy)
            if dp_enabled is True:
                reward_dp, _ = dp_algo(Worker, Budget[b], Tasks[t])
                Reward_from_DP_Algorithm[b].append(reward_dp)

            oracle = "greedy"
            """ UCB """
            Regret_Greedy[b][t] += reward_greedy - UCB(
                N, Tasks[t], Budget[b], Worker, oracle
            )
            # print(reward_greedy)
            # print(Regret_Greedy)

            """ Epsilon Greedy """
            """ 0: eB = B^(1/2)      1: eB = B^(2/3) """
            for idx in range(2):
                Regret_Budget_Separated_Greedy[b][idx][
                    t
                ] = reward_greedy - epsilon_greedy(
                    idx, N, Tasks[t], Budget[b], Worker, epsilonB[idx][b], oracle
                )

            if dp_enabled is True:
                oracle = "dp"
                """ UCB """
                Regret_DP[b][t] += reward_dp - UCB(
                    N, Tasks[t], Budget[b], Worker, oracle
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
        Regret_Greedy[b][t] = round(Regret_Greedy[b][t] / NUMBER_OF_ITERATIONS, 5)
        for idx in range(2):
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
        plt.plot(
            Tasks, Regret_Greedy[b], label="greedy ucb for budget = " + str(Budget[b])
        )
        plt.plot(
            Tasks,
            Regret_Budget_Separated_Greedy[b][0],
            label="greedy epsilon 1/2 for budget = " + str(Budget[b]),
        )
        plt.plot(
            Tasks,
            Regret_Budget_Separated_Greedy[b][1],
            label="greedy epsilon 2/3 for budget = " + str(Budget[b]),
        )
        if dp_enabled is True:
            plt.plot(Tasks, Regret_DP[b], label="dp ucb for budget = " + str(Budget[b]))
            plt.plot(
                Tasks,
                Regret_Budget_Separated_DP[b][0],
                label="dp epsilon 1/2 for budget = " + str(Budget[b]),
            )
            plt.plot(
                Tasks,
                Regret_Budget_Separated_DP[b][1],
                label="dp epsilon 2/3 for budget = " + str(Budget[b]),
            )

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

    f.write("Regret_Greedy = " + str(Regret_Greedy))
    f.write("\n")
    f.write("\n")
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
