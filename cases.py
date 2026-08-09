import math
import numpy as np


# ========== case5 ==========
# 需要使用时，去除注释，并且注释掉其他两个案例的数据

# BASE_MVA = 100.0
# NUMBER_OF_BUSES = 5

# REF_BUS = 3
# PV_BUSES = [0, 2, 4]
# PQ_BUSES = [1]

# ANGLE_BUSES = [0, 1, 2, 4]


# BRANCHES = [
#     (1, 2, 0.00281, 0.0281, 0.00712),
# 	(1, 4, 0.00304, 0.0304, 0.00658),
# 	(1, 5, 0.00064, 0.0064, 0.03126),
# 	(2, 3, 0.00108, 0.0108, 0.01852),
# 	(3, 4, 0.00297, 0.0297, 0.00674),
# 	(4, 5, 0.00297, 0.0297, 0.00674),
# ]


# P_SPECIFIED = [2.1000, -3.0000, 0.2349, 0.0000, 4.6651]
# Q_SPECIFIED = [0.0000, -0.9861, 0.0000, 0.0000, 0.0000]

# VOLTAGE_INITIAL = [1.0, 1.0, 1.0, 1.0, 1.0]
# ANGLE_INITIAL = [0.0] * NUMBER_OF_BUSES


# MATPOWER_VOLTAGE = [1.000, 0.989, 1.000, 1.000, 1.000]
# MATPOWER_ANGLE_DEGREE = [3.273, -0.759, -0.492, 0.000, 4.112]
# MATPOWER_P_INJECT = [210.00, -300.00, 23.49, -394.97, 466.51]
# MATPOWER_Q_INJECT = [30.73, -98.61, 96.04, 52.65, -38.21]



# ========== case9 ==========
# 需要使用时，去除注释，并且注释掉其他两个案例的数据

# BASE_MVA = 100.0
# NUMBER_OF_BUSES = 9

# REF_BUS = 0
# PV_BUSES = [1, 2]
# PQ_BUSES = [3, 4, 5, 6, 7, 8]

# ANGLE_BUSES = [1, 2, 3, 4, 5, 6, 7, 8]


# BRANCHES = [
#     (1, 4, 0.0000, 0.0576, 0.0000),
#     (4, 5, 0.0170, 0.0920, 0.1580),
#     (5, 6, 0.0390, 0.1700, 0.3580),
#     (3, 6, 0.0000, 0.0586, 0.0000),
#     (6, 7, 0.0119, 0.1008, 0.2090),
#     (7, 8, 0.0085, 0.0720, 0.1490),
#     (8, 2, 0.0000, 0.0625, 0.0000),
#     (8, 9, 0.0320, 0.1610, 0.3060),
#     (9, 4, 0.0100, 0.0850, 0.1760),
# ]


# P_SPECIFIED = [0.00, 1.63, 0.85, 0.00, -0.90, 0.00, -1.00, 0.00, -1.25]
# Q_SPECIFIED = [0.00, 0.00, 0.00, 0.00, -0.30, 0.00, -0.35, 0.00, -0.50]

# VOLTAGE_INITIAL = [1.040, 1.025, 1.025, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
# ANGLE_INITIAL = [0.0] * NUMBER_OF_BUSES


# MATPOWER_VOLTAGE = [1.040, 1.025, 1.025, 1.026, 1.013, 1.032, 1.016, 1.026, 0.996]
# MATPOWER_ANGLE_DEGREE = [0.000, 9.280, 4.665, -2.217, -3.687, 1.967, 0.728, 3.720, -3.989]
# MATPOWER_P_INJECT = [71.64, 163.00, 85.00, 0.00, -90.00, 0.00, -100.00, 0.00, -125.00]
# MATPOWER_Q_INJECT = [27.05, 6.65, -10.86, 0.00, -30.00, 0.00, -35.00, 0.00, -50.00]


# ========== case30 ==========
# 需要使用时，去除注释，并且注释掉其他两个案例的数据

BASE_MVA = 100.0
NUMBER_OF_BUSES = 30

REF_BUS = 0
PV_BUSES = [1, 21, 26, 22, 12]
PQ_BUSES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15,
                16, 17, 18, 19, 20, 23, 24, 25, 27, 28, 29]

ANGLE_BUSES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]

BRANCHES = [
    (1, 2, 0.02, 0.06, 0.03),
	(1,	3, 0.05, 0.19, 0.02),
	(2, 4, 0.06, 0.17, 0.02),
	(3, 4, 0.01, 0.04, 0.0),
	(2, 5, 0.05, 0.2, 0.02),
	(2, 6, 0.06, 0.18, 0.02),
	(4, 6, 0.01, 0.04, 0.0),
	(5, 7, 0.05, 0.12, 0.01),
	(6, 7, 0.03, 0.08, 0.01),
	(6, 8, 0.01, 0.04, 0.0),
	(6, 9, 0.0, 0.21, 0.0),
	(6, 10, 0.0, 0.56, 0.0),
	(9, 11, 0.0, 0.21, 0.0),
	(9, 10, 0.0, 0.11, 0.0),
	(4, 12, 0.0, 0.26, 0.0),	
	(12, 13, 0.0, 0.14, 0.0),
	(12, 14, 0.12, 0.26, 0.0),
	(12, 15, 0.07, 0.13, 0.0),
	(12, 16, 0.09, 0.2, 0.0),
	(14, 15, 0.22, 0.2, 0.0),
	(16, 17, 0.08, 0.19, 0.0),
	(15, 18, 0.11, 0.22, 0.0),
	(18, 19, 0.06, 0.13, 0.0),
	(19, 20, 0.03, 0.07, 0.0),
	(10, 20, 0.09, 0.21, 0.0),
	(10, 17, 0.03, 0.08, 0.0),
	(10, 21, 0.03, 0.07, 0.0),
	(10, 22, 0.07, 0.15, 0.0),
	(21, 22, 0.01, 0.02, 0.0),
	(15, 23, 0.1, 0.2, 0.0),
	(22, 24, 0.12, 0.18, 0.0),
	(23, 24, 0.13, 0.27, 0.0),
	(24, 25, 0.19, 0.33, 0.0),
	(25, 26, 0.25, 0.38, 0.0),
	(25, 27, 0.11, 0.21, 0.0),
	(28, 27, 0.0, 0.4, 0.0),
	(27, 29, 0.22, 0.42, 0.0),
	(27, 30, 0.32, 0.6, 0.0),
	(29, 30, 0.24, 0.45, 0.0),
	(8, 28, 0.06, 0.2, 0.02),
	(6, 28, 0.02, 0.06, 0.01)
]


P_SPECIFIED = [0.0000, 0.3927, -0.0240, -0.0760, 0.0000, 0.0000, -0.2280, -0.3000, 0.0000, -0.0580,
               0.0000, -0.1120, 0.3700, -0.0620, -0.0820, -0.0350, -0.0900, -0.0320, -0.0950, -0.0220,
               -0.1750, 0.2159, 0.1600, -0.0870, 0.0000, -0.0350, 0.2691, 0.0000, -0.0240, -0.1060]
Q_SPECIFIED = [0.0000, 0.0000, -0.0120, -0.0160, 0.0000, 0.0000, -0.1090, -0.3000, 0.0000, -0.0200,
               0.0000, -0.0750, 0.0000, -0.0160, -0.0250, -0.0180, -0.0580, -0.0090, -0.0340, -0.0070,
               -0.1120, 0.0000, 0.0000, -0.0670, 0.0000, -0.0230, 0.0000, 0.0000, -0.0090, -0.0190]

VOLTAGE_INITIAL = [1.0] * NUMBER_OF_BUSES
ANGLE_INITIAL = [0.0] * NUMBER_OF_BUSES


MATPOWER_VOLTAGE = [
    1.000, 1.000, 0.983, 0.980, 0.982, 0.973, 0.967, 0.961, 0.981, 0.984,
    0.981, 0.985, 1.000, 0.977, 0.980, 0.977, 0.977, 0.968, 0.965, 0.969,
    0.993, 1.000, 1.000, 0.989, 0.990, 0.972, 1.000, 0.975, 0.980, 0.968
]
MATPOWER_ANGLE_DEGREE = [
    0.000, -0.415, -1.522, -1.795, -1.864, -2.267, -2.652, -2.726, -2.997, -3.375,
    -2.997, -1.537, 1.476, -2.308, -2.312, -2.644, -3.392, -3.478, -3.958, -3.871,
    -3.488, -3.393, -1.589, -2.631, -1.690, -2.139, -0.828, -2.266, -2.128, -3.042
]
MATPOWER_P_INJECT = [
    25.97, 39.27, -2.40, -7.60, 0.00, 0.00, -22.80, -30.00, 0.00, -5.80,
    0.00, -11.20, 37.00, -6.20, -8.20, -3.50, -9.00, -3.20, -9.50, -2.20,
    -17.50, 21.59, 16.00, -8.70, 0.00, -3.50, 26.91, 0.00, -2.40, -10.60
]
MATPOWER_Q_INJECT = [
    -1.00, 19.30, -1.20, -1.60, 0.00, 0.00, -10.90, -30.00, 0.00, -2.00,
    0.00, -7.50, 11.35, -1.60, -2.50, -1.80, -5.80, -0.90, -3.40, -0.70,
    -11.20, 39.57, 6.35, -6.70, 0.00, -2.30, 10.54, 0.00, -0.90, -1.90
]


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