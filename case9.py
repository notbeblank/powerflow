import math
import numpy as np

# 在matlab中运行runpf()得到case9的输出结果（默认案例）如下：
# MATPOWER Version 8.1, 12-Jul-2025
# Power Flow -- AC-polar-power formulation

# Newton's method converged in 4 iterations.
# PF successful

# Converged in 2.34 seconds
# ================================================================================
# |     System Summary                                                           |
# ================================================================================

# How many?                How much?              P (MW)            Q (MVAr)
# ---------------------    -------------------  -------------  -----------------
# Buses              9     Total Gen Capacity     820.0        -900.0 to 900.0
# Generators         3     On-line Capacity       820.0        -900.0 to 900.0
# Committed Gens     3     Generation (actual)    319.6              22.8
# Loads              3     Load                   315.0             115.0
#   Fixed            3       Fixed                315.0             115.0
#   Dispatchable     0       Dispatchable          -0.0 of -0.0      -0.0
# Shunts             0     Shunt (inj)             -0.0               0.0
# Branches           9     Losses (I^2 * Z)         4.64             48.38
# Transformers       0     Branch Charging (inj)     -              140.5
# Inter-ties         0     Total Inter-tie Flow     0.0               0.0
# Areas              1

#                           Minimum                      Maximum
#                  -------------------------  --------------------------------
# Voltage Magnitude   0.996 p.u. @ bus 9          1.040 p.u. @ bus 1   
# Voltage Angle      -3.99 deg   @ bus 9          9.28 deg   @ bus 2   
# P Losses (I^2*R)             -                  2.30 MW    @ line 8-9
# Q Losses (I^2*X)             -                 15.83 MVAr  @ line 8-2

# ================================================================================
# |     Bus Data                                                                 |
# ================================================================================
#  Bus      Voltage          Generation             Load        
#   #   Mag(pu) Ang(deg)   P (MW)   Q (MVAr)   P (MW)   Q (MVAr)
# ----- ------- --------  --------  --------  --------  --------
#     1  1.040    0.000*    71.64     27.05       -         -   
#     2  1.025    9.280    163.00      6.65       -         -   
#     3  1.025    4.665     85.00    -10.86       -         -   
#     4  1.026   -2.217       -         -         -         -   
#     5  1.013   -3.687       -         -       90.00     30.00 
#     6  1.032    1.967       -         -         -         -   
#     7  1.016    0.728       -         -      100.00     35.00 
#     8  1.026    3.720       -         -         -         -   
#     9  0.996   -3.989       -         -      125.00     50.00 
#                         --------  --------  --------  --------
#                Total:    319.64     22.84    315.00    115.00

# ================================================================================
# |     Branch Data                                                              |
# ================================================================================
# Brnch   From   To    From Bus Injection   To Bus Injection     Loss (I^2 * Z)  
#   #     Bus    Bus    P (MW)   Q (MVAr)   P (MW)   Q (MVAr)   P (MW)   Q (MVAr)
# -----  -----  -----  --------  --------  --------  --------  --------  --------
#    1      1      4     71.64     27.05    -71.64    -23.92     0.000      3.12
#    2      4      5     30.70      1.03    -30.54    -16.54     0.166      0.90
#    3      5      6    -59.46    -13.46     60.82    -18.07     1.354      5.90
#    4      3      6     85.00    -10.86    -85.00     14.96     0.000      4.10
#    5      6      7     24.18      3.12    -24.10    -24.30     0.088      0.75
#    6      7      8    -75.90    -10.70     76.38     -0.80     0.475      4.03
#    7      8      2   -163.00      9.18    163.00      6.65     0.000     15.83
#    8      8      9     86.62     -8.38    -84.32    -11.31     2.300     11.57
#    9      9      4    -40.68    -38.69     40.94     22.89     0.258      2.19
#                                                              --------  --------
#                                                     Total:     4.641     48.38


# case9的原始数据如下：
#  -----  system MVA base -----  
# mpc.baseMVA = 100;

#  -----  bus data -----  
# bus_i	type	Pd	Qd	Gs	Bs	area	Vm	Va	baseKV	zone	Vmax	Vmin
# mpc.bus = [
# 	1	3	0	0	0	0	1	1	0	345	1	1.1	0.9;
# 	2	2	0	0	0	0	1	1	0	345	1	1.1	0.9;
# 	3	2	0	0	0	0	1	1	0	345	1	1.1	0.9;
# 	4	1	0	0	0	0	1	1	0	345	1	1.1	0.9;
# 	5	1	90	30	0	0	1	1	0	345	1	1.1	0.9;
# 	6	1	0	0	0	0	1	1	0	345	1	1.1	0.9;
# 	7	1	100	35	0	0	1	1	0	345	1	1.1	0.9;
# 	8	1	0	0	0	0	1	1	0	345	1	1.1	0.9;
# 	9	1	125	50	0	0	1	1	0	345	1	1.1	0.9;
# ];

#  -----  generator data -----  
#   bus	Pg	Qg	Qmax	Qmin	Vg	mBase	status	Pmax	Pmin	Pc1	Pc2	Qc1min	Qc1max	Qc2min	Qc2max	ramp_agc	ramp_10	ramp_30	ramp_q	apf
# mpc.gen = [
# 	1	72.3	27.03	300	-300	1.04	100	1	250	10	0	0	0	0	0	0	0	0	0	0	0;
# 	2	163	6.54	300	-300	1.025	100	1	300	10	0	0	0	0	0	0	0	0	0	0	0;
# 	3	85	-10.95	300	-300	1.025	100	1	270	10	0	0	0	0	0	0	0	0	0	0	0;
# ];

#  -----  branch data -----  
# fbus	tbus	r	x	b	rateA	rateB	rateC	ratio	angle	status	angmin	angmax
# mpc.branch = [
# 	1	4	0	0.0576	0	250	250	250	0	0	1	-360	360;
# 	4	5	0.017	0.092	0.158	250	250	250	0	0	1	-360	360;
# 	5	6	0.039	0.17	0.358	150	150	150	0	0	1	-360	360;
# 	3	6	0	0.0586	0	300	300	300	0	0	1	-360	360;
# 	6	7	0.0119	0.1008	0.209	150	150	150	0	0	1	-360	360;
# 	7	8	0.0085	0.072	0.149	250	250	250	0	0	1	-360	360;
# 	8	2	0	0.0625	0	250	250	250	0	0	1	-360	360;
# 	8	9	0.032	0.161	0.306	250	250	250	0	0	1	-360	360;
# 	9	4	0.01	0.085	0.176	250	250	250	0	0	1	-360	360;
# ];

# -----  OPF Data  -----
# generator cost data
# 	1	startup	shutdown	n	x1	y1	...	xn	yn
# 	2	startup	shutdown	n	c(n-1)	...	c0
# mpc.gencost = [
# 	2	1500	0	3	0.11	5	150;
# 	2	2000	0	3	0.085	1.2	600;
# 	2	3000	0	3	0.1225	1	335;
# ];


# 把数据整理如下：
BASE_MVA = 100.0
NUMBER_OF_BUSES = 9

REF_BUS = 0
PV_BUSES = [1, 2]
PQ_BUSES = [3, 4, 5, 6, 7, 8]

ANGLE_BUSES = [1, 2, 3, 4, 5, 6, 7, 8]


BRANCHES = [
    (1, 4, 0.0000, 0.0576, 0.0000),
    (4, 5, 0.0170, 0.0920, 0.1580),
    (5, 6, 0.0390, 0.1700, 0.3580),
    (3, 6, 0.0000, 0.0586, 0.0000),
    (6, 7, 0.0119, 0.1008, 0.2090),
    (7, 8, 0.0085, 0.0720, 0.1490),
    (8, 2, 0.0000, 0.0625, 0.0000),
    (8, 9, 0.0320, 0.1610, 0.3060),
    (9, 4, 0.0100, 0.0850, 0.1760),
]


P_SPECIFIED = [0.00, 1.63, 0.85, 0.00, -0.90, 0.00, -1.00, 0.00, -1.25]
Q_SPECIFIED = [0.00, 0.00, 0.00, 0.00, -0.30, 0.00, -0.35, 0.00, -0.50]

VOLTAGE_INITIAL = [1.040, 1.025, 1.025, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
ANGLE_INITIAL = [0.0] * NUMBER_OF_BUSES


MATPOWER_VOLTAGE = [1.040, 1.025, 1.025, 1.026, 1.013, 1.032, 1.016, 1.026, 0.996]
MATPOWER_ANGLE_DEGREE = [0.000, 9.280, 4.665, -2.217, -3.687, 1.967, 0.728, 3.720, -3.989]
MATPOWER_P_INJECT = [71.64, 163.00, 85.00, 0.00, -90.00, 0.00, -100.00, 0.00, -125.00]
MATPOWER_Q_INJECT = [27.05, 6.65, -10.86, 0.00, -30.00, 0.00, -35.00, 0.00, -50.00]


def make_y_bus():
    y_bus = []
    # 初始化空矩阵
    for num in range(NUMBER_OF_BUSES):
        y_bus.append([0j] * NUMBER_OF_BUSES)

    for from_bus, to_bus, r, x ,b in BRANCHES:
        # 把母线编号转换为Python下标。
        i = from_bus - 1
        j = to_bus - 1

        Y = 1 / complex(r, x)
        # pi 型等值线路两端各有 jb/2 的充电导纳。
        half_Y = complex(0.0, b / 2.0)


        y_bus[i][i] = y_bus[i][i] + Y + half_Y
        y_bus[j][j] = y_bus[j][j] + Y + half_Y

        y_bus[i][j] -= Y
        y_bus[j][i] -= Y

    return y_bus


# 定义函数方便计算节点功率
def cal_power(V, angle, Ybus):
    p_cal = [0.0] * NUMBER_OF_BUSES
    q_cal = [0.0] * NUMBER_OF_BUSES

    for i in range(NUMBER_OF_BUSES):
        for j in range(NUMBER_OF_BUSES):
            G = Ybus[i][j].real
            B = Ybus[i][j].imag

            sigma_ij = angle[i] - angle[j]
            p_cal[i] += V[i] * V[j] * (G * math.cos(sigma_ij) + B * math.sin(sigma_ij))
            q_cal[i] += V[i] * V[j] * (G * math.sin(sigma_ij) - B * math.cos(sigma_ij))

    return p_cal, q_cal


def Jacob_matrix(V, angle, p_cal, q_cal, Ybus):
    Jacob = []

    # 矩阵长宽均为2*PQ节点个数 + PV节点个数
    # 在case9中，有6个PQ节点，2个PV节点，所以矩阵长宽均为14
    angle_size = len(PQ_BUSES) + len(PV_BUSES)
    voltage_size = len(PQ_BUSES)
    matrix_size = angle_size + voltage_size

    for num in range(matrix_size):
        Jacob.append([0.0] * matrix_size)

    # 先算左上角H，H为长宽均为angle_size的矩阵
    # 当i不等于j时，H_ij = -V_i * V_j * (G_ij * sin(signa_ij) - B_ij * cos(sigma_ij))
    # 当i等于j时，H_ii = Q_i + B_ii * V_i^2
    for i in range(angle_size):
        bus_i = ANGLE_BUSES[i]
        for j in range(angle_size):
            bus_j = ANGLE_BUSES[j]
            G = Ybus[bus_i][bus_j].real
            B = Ybus[bus_i][bus_j].imag

            if bus_i == bus_j:
                Jacob[i][j] =  q_cal[bus_i] + B * V[bus_i] * V[bus_i]
            else:
                sigma_ij = angle[bus_i] - angle[bus_j]
                Jacob[i][j] = -V[bus_i] * V[bus_j] * (G * math.sin(sigma_ij) - B * math.cos(sigma_ij))

    # 再算右上角N，N为angle_size * voltage_size的矩阵
    # 当i不等于j时，N_ij = -V_i * V_j * (G_ij * cos(signa_ij) + B_ij * sin(sigma_ij))
    # 当i等于j时，N_ii = -P_i - G_ii * V_i * V_i
    for i in range(angle_size):
        bus_i = ANGLE_BUSES[i]
        for j in range(voltage_size):
            bus_j = PQ_BUSES[j]
            G = Ybus[bus_i][bus_j].real
            B = Ybus[bus_i][bus_j].imag

            if bus_i == bus_j:
                Jacob[i][angle_size + j] = -p_cal[bus_i] - G * V[bus_i] * V[bus_i]
            else:
                sigma = angle[bus_i] - angle[bus_j]
                Jacob[i][angle_size + j] = -V[bus_i] * V[bus_j] * (G * math.cos(sigma) + B * math.sin(sigma))

    # 接下来算左下角K，K为voltage_size * angle_size的矩阵
    # 当i不等于j时，K_ij = V_i * V_j * (G_ij * cos(signa_ij) + B_ij * sin(sigma_ij))
    # 当i等于j时，K_ii = -P_i + G_ii * V_i * V_i
    for i in range(voltage_size):
        bus_i = PQ_BUSES[i]
        for j in range(angle_size):
            bus_j = ANGLE_BUSES[j]
            G = Ybus[bus_i][bus_j].real
            B = Ybus[bus_i][bus_j].imag

            if bus_i == bus_j:
                Jacob[angle_size + i][j] = -p_cal[bus_i] + G * V[bus_i] * V[bus_i]
            else:
                sigma = angle[bus_i] - angle[bus_j]
                Jacob[angle_size + i][j] = V[bus_i] * V[bus_j] * (G * math.cos(sigma) + B * math.sin(sigma))
    

    # 最后算右下角L，L为长宽均为voltage_size的矩阵
    # 当i不等于j时，L_ij = -V_i * V_j * (G_ij * sin(signa_ij) - B_ij * cos(sigma_ij))
    # 当i等于j时，L_ii = -Q_i + B_ii * V_i *V_i
    for i in range(voltage_size):
        bus_i = PQ_BUSES[i]
        for j in range(voltage_size):
            bus_j = PQ_BUSES[j]
            G = Ybus[bus_i][bus_j].real
            B = Ybus[bus_i][bus_j].imag

            if bus_i == bus_j:
                Jacob[angle_size + i][angle_size + j] = -q_cal[bus_i] + B * V[bus_i] * V[bus_i]
            else:
                sigma = angle[bus_i] - angle[bus_j]
                Jacob[angle_size + i][angle_size + j] = -V[bus_i] * V[bus_j] * (G * math.sin(sigma) - B * math.cos(sigma))


    return Jacob


def newton(voltage, Angle, tolerance = 1e-8, maximum_iterations = 10):
    Y_bus = make_y_bus()

    converged = False

    for iteration in range(maximum_iterations + 1):
        p_cal, q_cal = cal_power(voltage, Angle, Y_bus)

        error_vector= []
        for i in ANGLE_BUSES:
            error_vector.append(P_SPECIFIED[i] - p_cal[i])
        
        for i in PQ_BUSES:
            error_vector.append(Q_SPECIFIED[i] - q_cal[i])

        if max(abs(value) for value in error_vector) < tolerance:
            converged = True
            break

        if iteration == maximum_iterations:
            break

        jacob = Jacob_matrix(voltage, Angle, p_cal, q_cal, Y_bus)
        
        jacob_np = np.array(jacob, dtype=float)
        error_np = np.array(error_vector, dtype=float)
        correction_vector = np.linalg.solve(jacob_np, -error_np)

        for position in range(len(ANGLE_BUSES)):
            Angle[ANGLE_BUSES[position]] += correction_vector[position]

       
        for position in range(len(PQ_BUSES)):
            bus = PQ_BUSES[position]
            voltage[bus] += voltage[bus] * correction_vector[len(ANGLE_BUSES) + position]

    if not converged:
        print("潮流计算没有收敛")
        return
    
    p_cal, q_cal = cal_power(voltage, Angle, Y_bus)

    print("潮流计算收敛")
    print("各节点计算结果：")
    print("节点  类型  电压幅值/p.u.  与Matpower结果差值/p.u.  " 
    "电压相角/度  与Matpower结果差值/度  P注入/MW  与Matpower结果差值/MW  " 
    "Q注入/Mvar  与Matpower结果差值/Mvar")

    for i in range(NUMBER_OF_BUSES):
        if i == REF_BUS:
            bus_type = "REF"
        elif i in PV_BUSES:
            bus_type = "PV"
        else:
            bus_type = "PQ"

        print(f"{i + 1:^4}  {bus_type:^4}  "
            f"{voltage[i]:^13.3f}  {voltage[i] - MATPOWER_VOLTAGE[i]:^23.3f}  "
            f"{math.degrees(Angle[i]):^11.3f}  "
            f"{math.degrees(Angle[i]) - MATPOWER_ANGLE_DEGREE[i]:^21.3f}  "
            f"{p_cal[i] * BASE_MVA:^8.3f}  {p_cal[i] * BASE_MVA - MATPOWER_P_INJECT[i]:^21.3f}  "
            f"{q_cal[i] * BASE_MVA:^10.3f}  {q_cal[i] * BASE_MVA - MATPOWER_Q_INJECT[i]:^23.3f}")
        
        

if __name__ == "__main__":
    voltage = VOLTAGE_INITIAL[:]
    angle = ANGLE_INITIAL[:]

    newton(voltage, angle)