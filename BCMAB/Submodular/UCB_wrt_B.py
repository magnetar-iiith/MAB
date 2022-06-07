from CommonFunctions import *

""" Set Parameters """
N = 3  # Number of workers
T = 3  # Number of tasks
Budget = list(range(1, 4, 1))
# Budget = [2, 3, 4, 5, 6]
NUMBER_OF_ITERATIONS = 1
alpha = 5
ADA = False  # Flag set to false if running on PC, set to true for ADA. Will handle iterations differently.

""" Store Value/Sum over Iterations """
OPT_bpb = [0 for _ in range(len(Budget))]
Regret_bpb = [0 for _ in range(len(Budget))]
OPT_marginal_equaldist = [0 for _ in range(len(Budget))]
Regret_marginal_equaldist = [0 for _ in range(len(Budget))]
# OPT_new4 = [0 for _ in range(len(Budget))]
# Regret_new4 = [0 for _ in range(len(Budget))]
OPT_marginal_single = [0 for _ in range(len(Budget))]
Regret_marginal_single = [0 for _ in range(len(Budget))]

""" Repeated Experiment """
for iter in range(NUMBER_OF_ITERATIONS):
    print("Iteration", str(iter + 1))

    """ Setting up the Worker """
    Worker = []
    for i in range(N):
        mu_i = round(uniform(0.1, 1), 5)
        c_i = round(uniform(0.00001, 1), 5)
        Worker.append([i, mu_i, c_i, round(mu_i / c_i, 5)])
    print("Worker = " + str(Worker))

    """ Creating a Circle for each Worker """
    circles = [
        [
            round(uniform(1, 1 + factor * N), 5),
            round(uniform(1, 1 + factor * N), 5),
            Worker[i][value],
        ]
        for i in range(N)
    ]
    print("Circles = " + str(circles))

    """ Run Different Algorithms for each Budget """
    for b in range(len(Budget)):
        print("Budget = " + str(Budget[b]))

        """ Greedy Algorithm used in Linear Setting """
        print("\nGREEDY BANGPERBUCK")
        reward, allo = greedy_algo(Worker, N, Budget[b], T, "greedy_bpb", circles)
        print(reward)
        print_superarms(allo)
        if ADA is True:
            OPT_bpb[b] = reward
            Regret_bpb[b] = round(
                reward - UCB(N, T, Budget[b], Worker, alpha, "greedy_bpb", circles),
                5,
            )
        else:
            OPT_bpb[b] += reward
            # Regret_bpb[b] += round(
            #     reward - UCB(N, T, Budget[b], Worker, alpha, "greedy_bpb", circles),
            #     5,
            # )

        """ Greedy Algorithms using Marginal Increase """
        print("\nGREEDY WITH EQUAL DISTRIBUTION")
        reward, allo = greedy_algo(
            Worker, N, Budget[b], T, "marginal_equaldist", circles
        )
        print(reward)
        print_superarms(allo)
        if ADA is True:
            OPT_marginal_equaldist[b] = reward
            Regret_marginal_equaldist[b] = round(
                reward
                - UCB(N, T, Budget[b], Worker, alpha, "marginal_equaldist", circles),
                5,
            )
        else:
            OPT_marginal_equaldist[b] += reward
            # Regret_marginal_equaldist[b] += round(
            #     reward - UCB(N, T, Budget[b], Worker, alpha, "marginal_equaldist", circles),
            #     5,
            # )

        # print("\nSELECTING ONE AT A TIME - NORM")
        # OPT_new4, allo = greedy_algo(Worker, N, Budget[b], T, "new4")
        # print(OPT_new4)
        # print_superarms(allo)
        # OPT_new4[b] = OPT_new4
        # Regret_new4[b] = round(
        #     OPT_new4 - UCB(N, T, Budget[b], Worker, alpha, "new4"),
        #     5,
        # )

        print("\nSELECTING ONE AT A TIME")
        reward, allo = greedy_algo(Worker, N, Budget[b], T, "marginal_single", circles)
        print(reward)
        print_superarms(allo)
        if ADA is True:
            OPT_marginal_single[b] = reward
            Regret_marginal_single[b] = round(
                reward
                - UCB(N, T, Budget[b], Worker, alpha, "marginal_single", circles),
                5,
            )
        else:
            OPT_marginal_single[b] += reward
            # Regret_marginal_single[b] += round(
            #     reward - UCB(N, T, Budget[b], Worker, alpha, "marginal_single", circles),
            #     5,
            # )

        print("----------------------------------------------------------------")

    """ Store Results for each Iteration. Will Need for Plotting Graphs """
    if ADA is True:
        write_metadata_to_file(
            "it" + str(iter) + ".txt",
            OPT_bpb,
            OPT_marginal_equaldist,
            OPT_marginal_single,
            Regret_bpb,
            Regret_marginal_equaldist,
            Regret_marginal_single,
        )


""" Take Average over Iterations """
if ADA is False:
    for b in range(len(Budget)):
        OPT_bpb[b] = round(OPT_bpb[b] / NUMBER_OF_ITERATIONS, 5)
        # Regret_bpb[b] = round(Regret_bpb[b] / NUMBER_OF_ITERATIONS, 5)
        OPT_marginal_equaldist[b] = round(
            OPT_marginal_equaldist[b] / NUMBER_OF_ITERATIONS, 5
        )
        # Regret_marginal_equaldist[b] = round(Regret_marginal_equaldist[b] / NUMBER_OF_ITERATIONS, 5)
        # OPT_new4[b] = round(OPT_new4[b] / NUMBER_OF_ITERATIONS, 5)
        # Regret_new4[b] = round(Regret_new4[b] / NUMBER_OF_ITERATIONS, 5)
        OPT_marginal_single[b] = round(OPT_marginal_single[b] / NUMBER_OF_ITERATIONS, 5)
        # Regret_marginal_single[b] = round(Regret_marginal_single[b] / NUMBER_OF_ITERATIONS, 5)


""" Plotting the Graphs and saving them """


def plot_graph():
    plt.plot(Budget, OPT_bpb, label="opt greedy bangperbuck")
    # plt.plot(Budget, Regret_bpb, label="greedy ucb bangperbuck")
    plt.plot(Budget, OPT_marginal_equaldist, label="opt greedy marginal equaldist")
    # plt.plot(Budget, Regret_marginal_equaldist, label="greedy ucb marginal equaldist")
    # plt.plot(Budget, OPT_new4, label="opt greedy new4")
    # plt.plot(Budget, Regret_new4, label="greedy ucb new4")
    plt.plot(Budget, OPT_marginal_single, label="opt greedy marginal single")
    # plt.plot(Budget, Regret_marginal_single, label="greedy ucb marginal single")
    plt.xlabel("Budget")
    plt.ylabel("Reward")
    plt.title("Reward wrt B")
    plt.legend()
    plt.savefig(dest_folder + "regretB" + ".jpg")
    plt.clf()


if ADA is False:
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
    f.write("OPT_bpb = " + str(OPT_bpb))
    f.write("\n")
    f.write("\n")
    # f.write("Regret_bpb = " + str(Regret_bpb))
    # f.write("\n")
    # f.write("\n")
    f.write("OPT_marginal_equaldist = " + str(OPT_marginal_equaldist))
    f.write("\n")
    f.write("\n")
    # f.write("Regret_marginal_equaldist = " + str(Regret_marginal_equaldist))
    # f.write("\n")
    # f.write("\n")
    # f.write("OPT_new4 = " + str(OPT_new4))
    # f.write("\n")
    # f.write("\n")
    # f.write("Regret_new4 = " + str(Regret_new4))
    # f.write("\n")
    # f.write("\n")
    f.write("OPT_marginal_single = " + str(OPT_marginal_single))
    f.write("\n")
    f.write("\n")
    # f.write("Regret_marginal_single = " + str(Regret_marginal_single))
    # f.write("\n")
    # f.write("\n")

    f.close()


if ADA is False:
    write_metadata_to_file(dest_folder + "regretB.txt")
