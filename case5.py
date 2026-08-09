import math
import numpy as np

# 在matlab中运行runpf()得到case9的输出结果（默认案例）如下：
# MATPOWER Version 8.1, 12-Jul-2025
# Power Flow -- AC-polar-power formulation

# Newton's method converged in 3 iterations.
# PF successful

# Converged in 0.35 seconds
# ================================================================================
# |     System Summary                                                           |
# ================================================================================

# How many?                How much?              P (MW)            Q (MVAr)
# ---------------------    -------------------  -------------  -----------------
# Buses              5     Total Gen Capacity    1530.0       -1147.5 to 1147.5
# Generators         5     On-line Capacity      1530.0       -1147.5 to 1147.5
# Committed Gens     5     Generation (actual)   1005.0             371.3
# Loads              3     Load                  1000.0             328.7
#   Fixed            3       Fixed               1000.0             328.7
#   Dispatchable     0       Dispatchable          -0.0 of -0.0      -0.0
# Shunts             0     Shunt (inj)             -0.0               0.0
# Branches           6     Losses (I^2 * Z)         5.03             50.27
# Transformers       0     Branch Charging (inj)     -                7.7
# Inter-ties         0     Total Inter-tie Flow     0.0               0.0
# Areas              1

#                           Minimum                      Maximum
#                  -------------------------  --------------------------------
# Voltage Magnitude   0.989 p.u. @ bus 2          1.000 p.u. @ bus 1   
# Voltage Angle      -0.76 deg   @ bus 2          4.11 deg   @ bus 5   
# P Losses (I^2*R)             -                  1.77 MW    @ line 1-2
# Q Losses (I^2*X)             -                 17.67 MVAr  @ line 1-2

# ================================================================================
# |     Bus Data                                                                 |
# ================================================================================
#  Bus      Voltage          Generation             Load        
#   #   Mag(pu) Ang(deg)   P (MW)   Q (MVAr)   P (MW)   Q (MVAr)
# ----- ------- --------  --------  --------  --------  --------
#     1  1.000    3.273    210.00     30.73       -         -   
#     2  0.989   -0.759       -         -      300.00     98.61 
#     3  1.000   -0.492    323.49    194.65    300.00     98.61 
#     4  1.000    0.000*     5.03    184.12    400.00    131.47 
#     5  1.000    4.112    466.51    -38.21       -         -   
#                         --------  --------  --------  --------
#                Total:   1005.03    371.29   1000.00    328.69

# ================================================================================
# |     Branch Data                                                              |
# ================================================================================
# Brnch   From   To    From Bus Injection   To Bus Injection     Loss (I^2 * Z)  
#   #     Bus    Bus    P (MW)   Q (MVAr)   P (MW)   Q (MVAr)   P (MW)   Q (MVAr)
# -----  -----  -----  --------  --------  --------  --------  --------  --------
#    1      1      2    249.77     21.60   -248.01     -4.64     1.767     17.67
#    2      1      4    186.50    -13.61   -185.44     23.58     1.063     10.63
#    3      1      5   -226.27     22.74    226.60    -22.55     0.331      3.31
#    4      2      3    -51.99    -93.97     52.12     93.39     0.125      1.25
#    5      3      4    -28.63      2.65     28.65     -3.08     0.025      0.25
#    6      4      5   -238.19     32.15    239.91    -15.66     1.716     17.16
#                                                              --------  --------
#                                                     Total:     5.027     50.27


# case9的原始数据如下：
#  -----  system MVA base -----  
# mpc.baseMVA = 100;

#  -----  bus data -----  
# bus_i	type	Pd	Qd	Gs	Bs	area	Vm	Va	baseKV	zone	Vmax	Vmin
# mpc.bus = [
# 	1	2	0	0	0	0	1	1	0	230	1	1.1	0.9;
# 	2	1	300	98.61	0	0	1	1	0	230	1	1.1	0.9;
# 	3	2	300	98.61	0	0	1	1	0	230	1	1.1	0.9;
# 	4	3	400	131.47	0	0	1	1	0	230	1	1.1	0.9;
# 	5	2	0	0	0	0	1	1	0	230	1	1.1	0.9;
# ];

#  -----  generator data -----  
#   bus	Pg	Qg	Qmax	Qmin	Vg	mBase	status	Pmax	Pmin	Pc1	Pc2	Qc1min	Qc1max	Qc2min	Qc2max	ramp_agc	ramp_10	ramp_30	ramp_q	apf
# mpc.gen = [
# 	1	40	0	30	-30	1	100	1	40	0	0	0	0	0	0	0	0	0	0	0	0;
# 	1	170	0	127.5	-127.5	1	100	1	170	0	0	0	0	0	0	0	0	0	0	0	0;
# 	3	323.49	0	390	-390	1	100	1	520	0	0	0	0	0	0	0	0	0	0	0	0;
# 	4	0	0	150	-150	1	100	1	200	0	0	0	0	0	0	0	0	0	0	0	0;
# 	5	466.51	0	450	-450	1	100	1	600	0	0	0	0	0	0	0	0	0	0	0	0;
# ];

#  -----  branch data -----  
# fbus	tbus	r	x	b	rateA	rateB	rateC	ratio	angle	status	angmin	angmax
# mpc.branch = [
# 	1	2	0.00281	0.0281	0.00712	400	400	400	0	0	1	-360	360;
# 	1	4	0.00304	0.0304	0.00658	0	0	0	0	0	1	-360	360;
# 	1	5	0.00064	0.0064	0.03126	0	0	0	0	0	1	-360	360;
# 	2	3	0.00108	0.0108	0.01852	0	0	0	0	0	1	-360	360;
# 	3	4	0.00297	0.0297	0.00674	0	0	0	0	0	1	-360	360;
# 	4	5	0.00297	0.0297	0.00674	240	240	240	0	0	1	-360	360;
# ];

# -----  OPF Data  -----
# generator cost data
# 	1	startup	shutdown	n	x1	y1	...	xn	yn
# 	2	startup	shutdown	n	c(n-1)	...	c0
# mpc.gencost = [
# 	2	0	0	2	14	0;
# 	2	0	0	2	15	0;
# 	2	0	0	2	30	0;
# 	2	0	0	2	40	0;
# 	2	0	0	2	10	0;
# ];


# 把数据整理如下：
BASE_MVA = 100.0
NUMBER_OF_BUSES = 5

REF_BUS = 3
PV_BUSES = [0, 2, 4]
PQ_BUSES = [1]

ANGLE_BUSES = [0, 1, 2, 4]


BRANCHES = [
    (1, 2, 0.00281, 0.0281, 0.00712),
	(1, 4, 0.00304, 0.0304, 0.00658),
	(1, 5, 0.00064, 0.0064, 0.03126),
	(2, 3, 0.00108, 0.0108, 0.01852),
	(3, 4, 0.00297, 0.0297, 0.00674),
	(4, 5, 0.00297, 0.0297, 0.00674),
]


P_SPECIFIED = [2.1000, -3.0000, 0.2349, 0.0000, 4.6651]
Q_SPECIFIED = [0.0000, -0.9861, 0.0000, 0.0000, 0.0000]

VOLTAGE_INITIAL = [1.0, 1.0, 1.0, 1.0, 1.0]
ANGLE_INITIAL = [0.0] * NUMBER_OF_BUSES


MATPOWER_VOLTAGE = [1.000, 0.989, 1.000, 1.000, 1.000]
MATPOWER_ANGLE_DEGREE = [3.273, -0.759, -0.492, 0.000, 4.112]
MATPOWER_P_INJECT = [210.00, -300.00, 23.49, -394.97, 466.51]
MATPOWER_Q_INJECT = [30.73, -98.61, 96.04, 52.65, -38.21]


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