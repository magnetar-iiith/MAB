import matplotlib.pyplot as plt
import seaborn as sns
from statistics import variance as var
from math import sqrt


def read_data_g1(
    subfolder, i, sz, RHS_Term, Regret, Regret_csb, Regret_csb_totB, Regret_Greedy
):
    f = open("./GraphsBwK/G1/" + subfolder + "/it" + str(i) + ".txt", "r")
    line = f.readline()
    # print(line)
    arr = line[13 : len(line) - 3]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        RHS_Term[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[11 : len(line) - 3]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[15 : len(line) - 3]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret_csb[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[20 : len(line) - 3]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret_csb_totB[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[18 : len(line) - 3]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret_Greedy[b].append(arr[b])

    f.close()

    return RHS_Term, Regret, Regret_csb, Regret_csb_totB, Regret_Greedy


def read_data_g2(
    subfolder, i, sz, RHS_Term, Regret, Regret_csb, Regret_csb_totB, Regret_Greedy
):
    f = open("./GraphsBwK/G2/" + subfolder + "/it" + str(i) + ".txt", "r")

    line = f.readline()
    # print(line)
    arr = line[13 : len(line) - 3]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        RHS_Term[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[11 : len(line) - 3]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[15 : len(line) - 3]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret_csb[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[20 : len(line) - 3]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret_csb_totB[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[18 : len(line) - 3]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret_Greedy[b].append(arr[b])

    f.close()

    return RHS_Term, Regret, Regret_csb, Regret_csb_totB, Regret_Greedy


def read_data_g3(
    subfolder, i, sz, RHS_Term, Regret, Regret_csb, Regret_csb_totB, Regret_Greedy
):
    f = open("./GraphsBwK/G3/" + subfolder + "/it" + str(i) + ".txt", "r")

    line = f.readline()
    arr = line[12 : len(line) - 2]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        RHS_Term[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[10 : len(line) - 2]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[14 : len(line) - 2]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret_csb[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[19 : len(line) - 2]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret_csb_totB[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[17 : len(line) - 2]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret_Greedy[b].append(arr[b])

    f.close()

    return RHS_Term, Regret, Regret_csb, Regret_csb_totB, Regret_Greedy


def read_data_g4(
    subfolder, i, sz, RHS_Term, Regret, Regret_csb, Regret_csb_totB, Regret_Greedy
):
    f = open("./GraphsBwK/G4/" + subfolder + "/it" + str(i) + ".txt", "r")

    line = f.readline()
    # print(line)
    arr = line[12 : len(line) - 2]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        RHS_Term[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[10 : len(line) - 2]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[14 : len(line) - 2]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret_csb[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[19 : len(line) - 2]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret_csb_totB[b].append(arr[b])

    line = f.readline()
    line = f.readline()
    arr = line[17 : len(line) - 3]
    arr = list(arr.split(", "))
    arr = [float(num) for num in arr]
    for b in range(sz):
        Regret_Greedy[b].append(arr[b])

    f.close()

    return RHS_Term, Regret, Regret_csb, Regret_csb_totB, Regret_Greedy


def read_data_g5(filename, sz, NUMBER_OF_ITERATIONS):
    f = open("./GraphsBwK/G5/" + filename, "r")

    for i in range(6):
        line = f.readline()

    line = f.readline()
    f.close()
    Ratio = line[10 : len(line) - 3]
    Ratio = list(Ratio.split("], ["))

    for iter in range(NUMBER_OF_ITERATIONS):
        Ratio[iter] = list(Ratio[iter].split(", "))

    for i in Ratio:
        for j, s in enumerate(i):
            i[j] = float(s)

    Ratio2 = [[0 for _ in range(NUMBER_OF_ITERATIONS)] for _ in range(sz)]
    for i in range(NUMBER_OF_ITERATIONS):
        for j in range(sz):
            Ratio2[j][i] = Ratio[i][j]

    return Ratio2


def plot_graph(dest, WRT, RHS_Term, Regret, Regret_csb, Regret_csb_totB, Regret_Greedy):
    # plt.xscale("log")
    plt.rcParams.update({"font.size": 14})
    plt.plot(
        WRT,
        Regret_csb,
        color="blue",
        linestyle="-.",
        marker="s",
        linewidth=2,
        label="SemiBwK-RRS [21]",
    )
    plt.plot(
        WRT,
        Regret,
        color="red",
        linestyle="--",
        marker="^",
        linewidth=2,
        label="CBwK-LP-UCB (our)",
    )
    plt.plot(
        WRT,
        Regret_Greedy,
        color="darkgreen",
        linestyle="-",
        marker="o",
        linewidth=2,
        label="CBwK-Greedy-UCB (our)",
    )
    # p1 = sns.violinplot(x=WRT, y=Regret, color="r", palette="Set2", label="CBwK-LP-UCB")
    # p2 = sns.violinplot(
    #     x=WRT, y=Regret_csb, color="y", palette="Set2", label="SemiBwK-RRS"
    # )
    # p3 = sns.violinplot(
    #     x=WRT, y=Regret_Greedy, color="g", palette="Set2", label="CBwK-Greedy-UCB"
    # )
    #  # location for the zoomed portion
    # sub_axes = plt.axes([.6, .6, .25, .25])
    # sub_axes.plot(X_detail, Y_detail, c = 'k')
    plt.xlabel("Rounds")
    plt.ylabel("Normalized Regret")
    plt.title("EXP3: n=10, B/T=1.575")
    plt.legend()
    plt.savefig("./GraphsBwK/" + dest + "/regretB_var" + ".jpg", bbox_inches="tight")
    plt.clf()


# def plot_graph(dest, flag2, WRT, Ratio_avg, Ratio_worst):
#     # plt.xscale("log")
#     plt.rcParams.update({"font.size": 11})
#     plt.plot(WRT, Ratio_avg, "r^--", linewidth=1.5, label="Average")
#     plt.plot(WRT, Ratio_worst, "ys-.", linewidth=1.5, label="Worst")
#     # plt.plot(WRT, Ratio_var, "go-", linewidth=1.5, label="Variance")
#     plt.xlabel(flag2)
#     plt.ylabel("Reward")
#     plt.title("Offline with varying " + flag2)
#     plt.legend()
#     plt.savefig("./GraphsBwK/" + dest + "/reward_" + flag2 + ".jpg")
#     plt.clf()


flag = 3
flag2 = "T"

# G1 fix B/T = 1.575

if flag == 1:
    # B = [1000, 2000, 5000, 10000, 20000, 30000, 35000, 40000, 45000, 50000, 60000]
    B = [100, 300, 500, 1000, 3000, 5000, 10000, 30000, 50000]
    sz = len(B)
    RHS_Term = [[] for _ in range(sz)]
    Regret = [[] for _ in range(sz)]
    Regret_csb = [[] for _ in range(sz)]
    Regret_csb_totB = [[] for _ in range(sz)]
    Regret_Greedy = [[] for _ in range(sz)]

    for i in range(4):
        for j in range(25):
            (
                RHS_Term,
                Regret,
                Regret_csb,
                Regret_csb_totB,
                Regret_Greedy,
            ) = read_data_g1(
                "p" + str(i),
                j,
                sz,
                RHS_Term,
                Regret,
                Regret_csb,
                Regret_csb_totB,
                Regret_Greedy,
            )

    # for b in range(sz):
    #     RHS_Term[b] = round(RHS_Term[b] / (RHS_Term[b]), 5)
    #     Regret[b] = round(Regret[b] / (RHS_Term[b]), 5)
    #     Regret_csb[b] = round(Regret_csb[b] / (RHS_Term[b]), 5)
    #     Regret_csb_totB[b] = round(Regret_csb_totB[b] / (RHS_Term[b]), 5)
    #     Regret_Greedy[b] = round(Regret_Greedy[b] / (RHS_Term[b]), 5)

    RHS_Term2 = [0 for _ in range(sz)]
    Regret2 = [0 for _ in range(sz)]
    Regret_csb2 = [0 for _ in range(sz)]
    Regret_csb_totB2 = [0 for _ in range(sz)]
    Regret_Greedy2 = [0 for _ in range(sz)]

    # MEAN
    for b in range(sz):
        # RHS_Term2[b] = round(sum(RHS_Term[b]) / sum(RHS_Term[b]), 5)
        Regret2[b] = round(sum(Regret[b]) / sum(Regret_Greedy[b]), 5)
        Regret_csb2[b] = round(sum(Regret_csb[b]) / sum(Regret_Greedy[b]), 5)
        # Regret_csb_totB2[b] = round(sum(Regret_csb_totB[b]) / sum(Regret_Greedy[b]), 5)
        Regret_Greedy2[b] = round(sum(Regret_Greedy[b]) / sum(Regret_Greedy[b]), 5)

    # WORST
    # for b in range(sz):
    #     RHS_Term2[b] = round(max(RHS_Term[b]), 5)
    #     Regret2[b] = round(max(Regret[b]), 5)
    #     Regret_csb2[b] = round(max(Regret_csb[b]), 5)
    #     Regret_csb_totB2[b] = round(max(Regret_csb_totB[b]), 5)
    #     Regret_Greedy2[b] = round(max(Regret_Greedy[b]), 5)

    # VAR
    # for b in range(sz):
    #     Regret2[b] = round(sqrt(var(Regret[b])), 5)
    #     Regret_csb2[b] = round(sqrt(var(Regret_csb[b])), 5)
    #     Regret_Greedy2[b] = round(sqrt(var(Regret_Greedy[b])), 5)

    plot_graph(
        "G1", B, RHS_Term2, Regret2, Regret_csb2, Regret_csb_totB2, Regret_Greedy2
    )

# G2 vary T

if flag == 2:
    T = [1000, 2000, 5000, 10000, 20000, 50000]
    sz = len(T)
    RHS_Term = [[] for _ in range(sz)]
    Regret = [[] for _ in range(sz)]
    Regret_csb = [[] for _ in range(sz)]
    Regret_csb_totB = [[] for _ in range(sz)]
    Regret_Greedy = [[] for _ in range(sz)]

    for i in range(8):
        if i < 4:
            for j in range(10):
                (
                    RHS_Term,
                    Regret,
                    Regret_csb,
                    Regret_csb_totB,
                    Regret_Greedy,
                ) = read_data_g2(
                    "p" + str(i),
                    j,
                    sz,
                    RHS_Term,
                    Regret,
                    Regret_csb,
                    Regret_csb_totB,
                    Regret_Greedy,
                )
        else:
            for j in range(15):
                (
                    RHS_Term,
                    Regret,
                    Regret_csb,
                    Regret_csb_totB,
                    Regret_Greedy,
                ) = read_data_g2(
                    "p" + str(i),
                    j,
                    sz,
                    RHS_Term,
                    Regret,
                    Regret_csb,
                    Regret_csb_totB,
                    Regret_Greedy,
                )

    # for b in range(sz):
    #     RHS_Term[b] = round(RHS_Term[b] / (Regret_Greedy[b]), 5)
    #     Regret[b] = round(Regret[b] / (Regret_Greedy[b]), 5)
    #     Regret_csb[b] = round(Regret_csb[b] / (Regret_Greedy[b]), 5)
    #     Regret_csb_totB[b] = round(Regret_csb_totB[b] / (Regret_Greedy[b]), 5)
    #     Regret_Greedy[b] = round(Regret_Greedy[b] / (Regret_Greedy[b]), 5)

    RHS_Term2 = [0 for _ in range(sz)]
    Regret2 = [0 for _ in range(sz)]
    Regret_csb2 = [0 for _ in range(sz)]
    Regret_csb_totB2 = [0 for _ in range(sz)]
    Regret_Greedy2 = [0 for _ in range(sz)]

    for b in range(sz):
        RHS_Term2[b] = round(sum(RHS_Term[b]) / len(RHS_Term[b]), 5)
        Regret2[b] = round(sum(Regret[b]) / len(Regret[b]), 5)
        Regret_csb2[b] = round(sum(Regret_csb[b]) / len(Regret_csb[b]), 5)
        Regret_csb_totB2[b] = round(sum(Regret_csb_totB[b]) / len(Regret_csb[b]), 5)
        Regret_Greedy2[b] = round(sum(Regret_Greedy[b]) / len(Regret_Greedy[b]), 5)

    # for b in range(sz):
    #     RHS_Term2[b] = round(max(RHS_Term[b]), 5)
    #     Regret2[b] = round(max(Regret[b]), 5)
    #     Regret_csb2[b] = round(max(Regret_csb[b]), 5)
    #     Regret_csb_totB2[b] = round(max(Regret_csb_totB[b]), 5)
    #     Regret_Greedy2[b] = round(max(Regret_Greedy[b]), 5)

    for b in range(sz):
        Regret2[b] = round(sqrt(var(Regret[b])), 5)
        Regret_csb2[b] = round(sqrt(var(Regret_csb[b])), 5)
        Regret_Greedy2[b] = round(sqrt(var(Regret_Greedy[b])), 5)

    plot_graph(
        "G2", T, RHS_Term2, Regret2, Regret_csb2, Regret_csb_totB2, Regret_Greedy2
    )

# G3 vary B

if flag == 3:
    B = [100, 300, 500, 1000, 3000, 5000, 10000, 30000, 50000]
    sz = len(B)
    RHS_Term = [[] for _ in range(sz)]
    Regret = [[] for _ in range(sz)]
    Regret_csb = [[] for _ in range(sz)]
    Regret_csb_totB = [[] for _ in range(sz)]
    Regret_Greedy = [[] for _ in range(sz)]

    for i in range(4):
        for j in range(25):
            (
                RHS_Term,
                Regret,
                Regret_csb,
                Regret_csb_totB,
                Regret_Greedy,
            ) = read_data_g3(
                "p" + str(i),
                j,
                sz,
                RHS_Term,
                Regret,
                Regret_csb,
                Regret_csb_totB,
                Regret_Greedy,
            )

    RHS_Term3 = [0 for _ in range(sz)]
    Regret3 = [0 for _ in range(sz)]
    Regret_csb3 = [0 for _ in range(sz)]
    Regret_csb_totB3 = [0 for _ in range(sz)]
    Regret_Greedy3 = [0 for _ in range(sz)]

    # MEAN
    for b in range(sz):
        RHS_Term3[b] = round(sum(RHS_Term[b]) / len(RHS_Term[b]), 5)
        Regret3[b] = round(sum(Regret[b]) / len(Regret[b]), 5)
        Regret_csb3[b] = round(sum(Regret_csb[b]) / len(Regret_csb[b]), 5)
        Regret_csb_totB3[b] = round(
            sum(Regret_csb_totB[b]) / len(Regret_csb_totB[b]), 5
        )
        Regret_Greedy3[b] = round(sum(Regret_Greedy[b]) / len(Regret_Greedy[b]), 5)

    # for b in range(sz):
    #     RHS_Term3[b] = round(max(RHS_Term[b]), 5)
    #     Regret3[b] = round(max(Regret[b]), 5)
    #     Regret_csb3[b] = round(max(Regret_csb[b]), 5)
    #     Regret_csb_totB3[b] = round(max(Regret_csb_totB[b]), 5)
    #     Regret_Greedy3[b] = round(max(Regret_Greedy[b]), 5)

    for b in range(sz):
        Regret3[b] = round(sqrt(var(Regret[b])), 5)
        Regret_csb3[b] = round(sqrt(var(Regret_csb[b])), 5)
        Regret_Greedy3[b] = round(sqrt(var(Regret_Greedy[b])), 5)

    plot_graph(
        "G3", B, RHS_Term3, Regret3, Regret_csb3, Regret_csb_totB3, Regret_Greedy3
    )

# G4 vary N

if flag == 4:
    N = [1, 2, 5, 10, 20, 50, 100, 500, 1000]
    sz = len(N)
    RHS_Term = [[] for _ in range(sz)]
    Regret = [[] for _ in range(sz)]
    Regret_csb = [[] for _ in range(sz)]
    Regret_csb_totB = [[] for _ in range(sz)]
    Regret_Greedy = [[] for _ in range(sz)]

    for i in range(4):
        for j in range(25):
            (
                RHS_Term,
                Regret,
                Regret_csb,
                Regret_csb_totB,
                Regret_Greedy,
            ) = read_data_g4(
                "p" + str(i),
                j,
                sz,
                RHS_Term,
                Regret,
                Regret_csb,
                Regret_csb_totB,
                Regret_Greedy,
            )

    RHS_Term4 = [0 for _ in range(sz)]
    Regret4 = [0 for _ in range(sz)]
    Regret_csb4 = [0 for _ in range(sz)]
    Regret_csb_totB4 = [0 for _ in range(sz)]
    Regret_Greedy4 = [0 for _ in range(sz)]

    # MEAN
    # for b in range(sz):
    #     RHS_Term4[b] = round(sum(RHS_Term[b]) / len(RHS_Term[b]), 5)
    #     Regret4[b] = round(sum(Regret[b]) / len(Regret[b]), 5)
    #     Regret_csb4[b] = round(sum(Regret_csb[b]) / len(Regret_csb[b]), 5)
    #     Regret_csb_totB4[b] = round(
    #         sum(Regret_csb_totB[b]) / len(Regret_csb_totB[b]), 5
    #     )
    #     Regret_Greedy4[b] = round(sum(Regret_Greedy[b]) / len(Regret_Greedy[b]), 5)

    # WORST
    # for b in range(sz):
    #     RHS_Term4[b] = round(max(RHS_Term[b]), 5)
    #     Regret4[b] = round(max(Regret[b]), 5)
    #     Regret_csb4[b] = round(max(Regret_csb[b]), 5)
    #     Regret_csb_totB4[b] = round(max(Regret_csb_totB[b]), 5)
    #     Regret_Greedy4[b] = round(max(Regret_Greedy[b]), 5)

    # VARIANCE
    for n in range(sz):
        RHS_Term4[n] = round(var(RHS_Term[n]), 5)
        Regret4[n] = round(var(Regret[n]), 5)
        Regret_csb4[n] = round(var(Regret_csb[n]), 5)
        Regret_csb_totB4[n] = round(var(Regret_csb_totB[n]), 5)
        Regret_Greedy4[n] = round(var(Regret_Greedy[n]), 5)

    plot_graph(
        "G4", N, RHS_Term4, Regret4, Regret_csb4, Regret_csb_totB4, Regret_Greedy4
    )

# Offline

if flag == 5:
    WRT = []
    count = 0
    if flag2 == "B":
        WRT = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    elif flag2 == "T":
        WRT = [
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
        ]
    elif flag2 == "N":
        WRT = [1, 2, 5, 10, 20, 50, 100, 200, 500]

    NUMBER_OF_ITERATIONS = 10000
    sz = len(WRT)
    Ratio = read_data_g5(
        str(flag2) + "/Offline_" + str(flag2) + ".txt", sz, NUMBER_OF_ITERATIONS
    )

    for i in Ratio:
        for j in i:
            if j == 1.0:
                # print(j)
                count += 1

    print(count)

    # Ratio_avg = [0 for _ in range(sz)]
    # Ratio_worst = [0 for _ in range(sz)]
    # Ratio_var = [0 for _ in range(sz)]

    # for i in range(sz):
    #     Ratio_avg[i] = round(sum(Ratio[i]) / len(Ratio[i]), 5)  # MEAN
    #     Ratio_worst[i] = round(max(Ratio[i]), 5)  # WORST
    #     # Ratio_var[i] = round(var(Ratio[i]), 5)  # VAR

    # plot_graph("G5", flag2, WRT, Ratio_avg, Ratio_worst)
