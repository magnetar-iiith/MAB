import matplotlib.pyplot as plt
from random import randint, triangular, uniform
from math import sqrt, log
from copy import deepcopy

""" Saving graphs """
dest_folder = "./GraphsUCB/"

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


def greedy_algo(Worker, N, B, T):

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
    return round(Reward, 5), Set_of_superarms


""" Optimal DP Algorithm """


def dp_algo(Worker, N, B, T):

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

    return round(dp[N - 1][B], 5), Set_of_superarms


""" UCB helper functions """


def observe(Worker, i):
    # return round(triangular(factor / 10, factor, Worker[i][value]), 5)
    rand_val = uniform(0, 1)
    if rand_val > Worker[i][value]:
        return 1
    else:
        return 0


def update_estimate(mu_hat, observed_val, N_selected_count):
    return round((mu_hat * N_selected_count + observed_val) / (N_selected_count + 1), 5)


""" Unknown Setting Algorithms """

""" UCB """


def UCB(N, T, B, Worker, batch_size, alpha, factor, oracle):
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
    for t in range(1, T, batch_size):
        Estimated_Worker = deepcopy(Worker)
        for i in range(N):
            Estimated_Worker[i][value] = round(
                min(mu_hat[i] + sqrt(alpha * log(t + 1) / N_selected_count[i]), factor),
                5,
            )
            Estimated_Worker[i][bangperbuck] = round(
                Estimated_Worker[i][value] / Estimated_Worker[i][cost], 5
            )
        Estimated_Worker.sort(key=lambda x: x[id], reverse=False)
        if oracle == "greedy":
            _, selected_superarms = greedy_algo(
                Estimated_Worker, N, B - budget_consumed, T - t
            )
        elif oracle == "dp":
            _, selected_superarms = dp_algo(
                Estimated_Worker, N, B - budget_consumed, T - t
            )
        for task_number in range(batch_size):
            if task_number >= len(selected_superarms):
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
        Estimated_Worker[i][bangperbuck] = round(
            Estimated_Worker[i][value] / Estimated_Worker[i][cost], 5
        )
    if oracle == "greedy":
        _, exploit_allocation = greedy_algo(
            Estimated_Worker, N, B - budget_consumed, T - t
        )
    elif oracle == "dp":
        _, exploit_allocation = dp_algo(Estimated_Worker, N, B - budget_consumed, T - t)
    for superarm in exploit_allocation:
        expected_observed_reward = []
        for arm in superarm:
            expected_observed_reward.append(Worker[arm[id]][value])
        Rewards_Budget_Separated += f2(expected_observed_reward)
    return Rewards_Budget_Separated
