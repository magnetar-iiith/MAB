from CommonFunctions import *

""" Set Parameters """
N = 10  # Number of workers
T = 100  # Number of tasks
Budget = list(range(10, 101, 10))
NUMBER_OF_ITERATIONS = 5
factor = 1
alpha = 5
batch_size = 1
submodular_setting = True

""" Debug / Test. Uncomment line to overwrite existing value """
N = 10  # Number of workers
d = N + 1
T = 50  # Number of tasks
Budget = list(range(1, 1001, 20))
NUMBER_OF_ITERATIONS = 10

Regret_Greedy_sub = [0 for _ in range(len(Budget))]
Regret_Greedy = [0 for _ in range(len(Budget))]
Regret_csb = [0 for _ in range(len(Budget))]
Regret_csb_totB = [0 for _ in range(len(Budget))]
Regret = [0 for _ in range(len(Budget))]
RHS = [0 for _ in range(len(Budget))]

""" Repeated Experiment """
for iter in range(NUMBER_OF_ITERATIONS):
    print("Iteration", str(iter + 1))

    """Setting up the worker"""
    Worker = []
    for i in range(N):
        mu_i = round(uniform(factor / 10, factor), 5)
        c_i = round(uniform(factor / 10, factor), 5)
        Worker.append([i, mu_i, c_i, round(mu_i / c_i, 5)])

    for b in range(len(Budget)):

        if submodular_setting:
            OPT_Greedy, _ = greedy_algo(Worker, N, Budget[b], T, submodular_setting)
            Regret_Greedy_sub[b] += round(
                OPT_Greedy
                - UCB(
                    N,
                    T,
                    Budget[b],
                    Worker,
                    batch_size,
                    alpha,
                    factor,
                    "greedy",
                    submodular_setting,
                ),
                5,
            )
            OPT_Greedy, _ = greedy_algo(Worker, N, Budget[b], T, False)
            Regret_Greedy[b] += round(
                OPT_Greedy
                - UCB(
                    N,
                    T,
                    Budget[b],
                    Worker,
                    batch_size,
                    alpha,
                    factor,
                    "greedy",
                    False,
                ),
                5,
            )
            OPT_LP = optlp(Worker, N, Budget[b], T)
            Regret[b] += round((OPT_LP - rew(Worker, N, Budget[b], T, alpha)), 5)
        else:
            # reward_greedy, _ = greedy_algo(Worker, N, Budget[b], T, submodular)

            OPT_LP = optlp(Worker, N, Budget[b], T)
            # print(OPT_LP)

            Regret_csb[b] += round(
                (OPT_LP - csb_w_knapsack(Worker, N, Budget[b], T)) / OPT_LP, 5
            )

            Regret_csb_totB[b] += round(
                (OPT_LP - csb_w_knapsack_totB(Worker, N, Budget[b], T)) / OPT_LP, 5
            )

            Regret[b] += round(
                (OPT_LP - rew(Worker, N, Budget[b], T, alpha)) / OPT_LP, 5
            )

            Regret_Greedy[b] += round(
                (
                    OPT_LP
                    - UCB(
                        N,
                        T,
                        Budget[b],
                        Worker,
                        batch_size,
                        alpha,
                        factor,
                        "greedy",
                        submodular_setting,
                    )
                )
                / OPT_LP,
                5,
            )

            RHS[b] += round(
                (
                    sqrt(log(d * T)) * (sqrt(N * OPT_LP) + OPT_LP * sqrt(N / Budget[b]))
                    + N * log(d * T) * log(T)
                )
                / OPT_LP,
                5,
            )

    # write_metadata_to_file(
    #     "it" + str(iter) + ".txt",
    #     RHS,
    #     Regret,
    #     Regret_csb,
    #     Regret_csb_totB,
    #     Regret_Greedy,
    # )


for b in range(len(Budget)):
    if not submodular_setting:
        RHS[b] = round(RHS[b] / NUMBER_OF_ITERATIONS, 5)
        Regret_csb[b] = round(Regret_csb[b] / NUMBER_OF_ITERATIONS, 5)
        Regret_csb_totB[b] = round(Regret_csb_totB[b] / NUMBER_OF_ITERATIONS, 5)
    Regret[b] = round(Regret[b] / NUMBER_OF_ITERATIONS, 5)
    Regret_Greedy[b] = round(Regret_Greedy[b] / NUMBER_OF_ITERATIONS, 5)
    Regret_Greedy_sub[b] = round(Regret_Greedy_sub[b] / NUMBER_OF_ITERATIONS, 5)


""" Plotting the Graphs and saving them """


def plot_graph():
    if not submodular_setting:
        plt.plot(Budget, RHS, label="RHS")
        plt.plot(Budget, Regret_csb, label="csb-knapsack ucb")
        plt.plot(Budget, Regret_csb_totB, label="csb-knapsack-totB ucb")
    plt.plot(Budget, Regret, label="bwk")
    plt.plot(Budget, Regret_Greedy, label="greedy ucb")
    plt.plot(Budget, Regret_Greedy_sub, label="greedy ucb sub")
    plt.xlabel("Budget")
    plt.ylabel("RHS")
    plt.title("Regret wrt B")
    plt.legend()
    plt.savefig(dest_folder + "regret_B" + ".jpg")
    plt.clf()


plot_graph()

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
    if not submodular_setting:
        f.write("RHS_Term = " + str(RHS))
        f.write("\n")
        f.write("\n")
        f.write("BwK = " + str(Regret))
        f.write("\n")
        f.write("\n")
        f.write("Regret_csb = " + str(Regret_csb))
        f.write("\n")
        f.write("\n")
        f.write("Regret_csb_totB = " + str(Regret_csb_totB))
        f.write("\n")
        f.write("\n")
    f.write("Regret_Greedy = " + str(Regret_Greedy))
    f.write("\n")
    f.write("\n")
    f.write("Regret_Greedy_sub = " + str(Regret_Greedy_sub))
    f.write("\n")
    f.write("\n")
    f.write("Regret = " + str(Regret))
    f.write("\n")
    f.write("\n")

    f.close()


write_metadata_to_file(dest_folder + "regret_B.txt")
