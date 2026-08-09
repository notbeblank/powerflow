import cmath
import math

import numpy as np


# MATPOWER 节点类型
PQ = 1
PV = 2
REF = 3


def validate_case(case):
    # 检查算例是否包含求解器所需的基本数据
    required_keys = ["name", "base_mva", "bus", "gen", "branch"]
    for key in required_keys:
        if key not in case:
            raise ValueError(f"算例缺少字段：{key}")

    if not case["bus"]:
        raise ValueError("算例中没有母线数据")

    bus_ids = [int(row[0]) for row in case["bus"]]
    if len(bus_ids) != len(set(bus_ids)):
        raise ValueError("母线编号存在重复")

    ref_count = sum(1 for row in case["bus"] if int(row[1]) == REF)
    if ref_count != 1:
        raise ValueError(f"当前程序要求恰好有1个平衡节点，实际为{ref_count}个")


def get_bus_information(case):
    # 根据 bus 数据自动识别 REF、PV 和 PQ 节点
    bus_id_to_index = {}
    ref_buses = []
    pv_buses = []
    pq_buses = []

    for index, row in enumerate(case["bus"]):
        bus_id = int(row[0])
        bus_type = int(row[1])
        bus_id_to_index[bus_id] = index

        if bus_type == REF:
            ref_buses.append(index)
        elif bus_type == PV:
            pv_buses.append(index)
        elif bus_type == PQ:
            pq_buses.append(index)
        else:
            raise ValueError(f"母线{bus_id}使用了当前程序不支持的类型{bus_type}")

    # 除平衡节点外，其他节点的相角都是未知量。
    angle_buses = []
    for index in range(len(case["bus"])):
        if index not in ref_buses:
            angle_buses.append(index)

    return {
        "bus_id_to_index": bus_id_to_index,
        "ref_buses": ref_buses,
        "pv_buses": pv_buses,
        "pq_buses": pq_buses,
        "angle_buses": angle_buses,
    }


def make_y_bus(case, bus_information):
    number_of_buses = len(case["bus"])
    y_bus = []
    # 初始化空矩阵
    for num in range(number_of_buses):
        y_bus.append([0j] * number_of_buses)

    bus_id_to_index = bus_information["bus_id_to_index"]

    # branch 每行：from, to, r, x, b, tap, shift, status
    for row in case["branch"]:
        from_bus, to_bus, r, x, b, tap, shift, status = row
        # 如果没在工作那就跳过它
        if int(status) <= 0:
            continue
        
        i = bus_id_to_index[int(from_bus)]
        j = bus_id_to_index[int(to_bus)]

        if r == 0.0 and x == 0.0:
            raise ValueError(f"支路{int(from_bus)}-{int(to_bus)}的串联阻抗为0")

        Y = 1 / complex(r, x)
        half_Y = complex(0.0, b / 2.0)

        # MATPOWER 中 tap=0 表示按 1.0 处理。
        tap_ratio = tap if tap != 0.0 else 1.0
        complex_tap = tap_ratio * cmath.exp(1j * math.radians(shift))

        y_ff = (Y + half_Y) / abs(complex_tap) ** 2
        y_ft = -Y / complex_tap.conjugate()
        y_tf = -Y / complex_tap
        y_tt = Y + half_Y

        y_bus[i][i] += y_ff
        y_bus[i][j] += y_ft
        y_bus[j][i] += y_tf
        y_bus[j][j] += y_tt

    # bus 每行：编号, 类型, Pd, Qd, Gs, Bs, Vm, Va
    # MATPOWER 的 Gs、Bs 单位为在 1 p.u. 电压下的 MW、MVAr。
    for index, row in enumerate(case["bus"]):
        gs = row[4]
        bs = row[5]
        y_bus[index][index] += complex(gs, bs) / case["base_mva"]

    return y_bus


def make_specified_power(case, bus_information):
    # P和Q的给定值
    base_mva = case["base_mva"]
    bus_id_to_index = bus_information["bus_id_to_index"]

    p_specified = [-row[2] / base_mva for row in case["bus"]]
    q_specified = [-row[3] / base_mva for row in case["bus"]]

    # gen 每行：母线编号, Pg, Qg, Vg, status
    # 同一母线上可以有多台发电机，需要累加。
    for row in case["gen"]:
        gen_bus, pg, qg, _vg, status = row
        if int(status) <= 0:
            continue

        index = bus_id_to_index[int(gen_bus)]
        p_specified[index] += pg / base_mva
        q_specified[index] += qg / base_mva

    return p_specified, q_specified


def make_initial_voltage(case, bus_information):
    # V和δ的初值
    voltage = [row[6] for row in case["bus"]]
    angle = [math.radians(row[7]) for row in case["bus"]]
    bus_id_to_index = bus_information["bus_id_to_index"]

    for row in case["gen"]:
        gen_bus, _pg, _qg, vg, status = row
        if int(status) > 0:
            voltage[bus_id_to_index[int(gen_bus)]] = vg

    return voltage, angle


def calculate_power(voltage, angle, y_bus):
    # 计算P_calc和Q_calc
    number_of_buses = len(voltage)
    p_cal = [0.0] * number_of_buses
    q_cal = [0.0] * number_of_buses

    for i in range(number_of_buses):
        for j in range(number_of_buses):
            g = y_bus[i][j].real
            b = y_bus[i][j].imag

            sigma_ij = angle[i] - angle[j]
            p_cal[i] += voltage[i] * voltage[j] * (g * math.cos(sigma_ij) + b * math.sin(sigma_ij))
            q_cal[i] += voltage[i] * voltage[j] * (g * math.sin(sigma_ij) - b * math.cos(sigma_ij))

    return p_cal, q_cal


def make_mismatch(p_specified, q_specified, p_calculated, q_calculated, bus_information):
    # 构造误差向量
    angle_buses = bus_information["angle_buses"]
    pq_buses = bus_information["pq_buses"]

    mismatch = [
        p_specified[index] - p_calculated[index]
        for index in angle_buses
    ]
    mismatch.extend(
        q_specified[index] - q_calculated[index]
        for index in pq_buses
    )

    return mismatch


def make_jacobian(V, angle, p_cal, q_cal, Ybus, bus_information):
    # 构造雅可比矩阵
    angle_buses = bus_information["angle_buses"]
    pq_buses = bus_information["pq_buses"]
    angle_size = len(angle_buses)
    voltage_size = len(pq_buses)
    matrix_size = angle_size + voltage_size

    Jacob = []
    for num in range(matrix_size):
            Jacob.append([0.0] * matrix_size)


    # 先算左上角H，H为长宽均为angle_size的矩阵
    # 当i不等于j时，H_ij = -V_i * V_j * (G_ij * sin(signa_ij) - B_ij * cos(sigma_ij))
    # 当i等于j时，H_ii = Q_i + B_ii * V_i^2
    for i in range(angle_size):
        bus_i = angle_buses[i]
        for j in range(angle_size):
            bus_j = angle_buses[j]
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
        bus_i = angle_buses[i]
        for j in range(voltage_size):
            bus_j = pq_buses[j]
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
        bus_i = pq_buses[i]
        for j in range(angle_size):
            bus_j = angle_buses[j]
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
        bus_i = pq_buses[i]
        for j in range(voltage_size):
            bus_j = pq_buses[j]
            G = Ybus[bus_i][bus_j].real
            B = Ybus[bus_i][bus_j].imag

            if bus_i == bus_j:
                Jacob[angle_size + i][angle_size + j] = -q_cal[bus_i] + B * V[bus_i] * V[bus_i]
            else:
                sigma = angle[bus_i] - angle[bus_j]
                Jacob[angle_size + i][angle_size + j] = -V[bus_i] * V[bus_j] * (G * math.sin(sigma) - B * math.cos(sigma))

    return Jacob


def solve_linear_equations(matrix, right_side):
    # numpy求逆矩阵求解线性方程组
    matrix_np = np.array(matrix, dtype=float)
    right_side_np = np.array(right_side, dtype=float)

    try:
        answer = np.linalg.solve(matrix_np, right_side_np)
    except np.linalg.LinAlgError as error:
        raise ArithmeticError("雅可比矩阵奇异或接近奇异") from error

    return answer.tolist()


def calculate_branch_flow(case, voltage, angle, bus_information):
    # 计算各支路两端的复功率以及支路损耗。

    base_mva = case["base_mva"]
    bus_id_to_index = bus_information["bus_id_to_index"]
    complex_voltage = [
        voltage[index] * cmath.exp(1j * angle[index])
        for index in range(len(voltage))
    ]
    branch_flow = []

    for row in case["branch"]:
        from_bus, to_bus, r, x, b, tap, shift, status = row
        i = bus_id_to_index[int(from_bus)]
        j = bus_id_to_index[int(to_bus)]

        if int(status) <= 0:
            branch_flow.append({
                "from_bus": int(from_bus),
                "to_bus": int(to_bus),
                "p_from_mw": 0.0,
                "q_from_mvar": 0.0,
                "p_to_mw": 0.0,
                "q_to_mvar": 0.0,
                "p_loss_mw": 0.0,
                "q_loss_mvar": 0.0,
            })
            continue

        Y = 1 / complex(r, x)
        half_Y = complex(0.0, b / 2.0)
        tap_ratio = tap if tap != 0.0 else 1.0
        complex_tap = tap_ratio * cmath.exp(1j * math.radians(shift))

        y_ff = (Y + half_Y) / abs(complex_tap) ** 2
        y_ft = -Y / complex_tap.conjugate()
        y_tf = -Y / complex_tap
        y_tt = Y + half_Y

        current_from = y_ff * complex_voltage[i] + y_ft * complex_voltage[j]
        current_to = y_tf * complex_voltage[i] + y_tt * complex_voltage[j]
        power_from = complex_voltage[i] * current_from.conjugate() * base_mva
        power_to = complex_voltage[j] * current_to.conjugate() * base_mva
        power_loss = power_from + power_to

        branch_flow.append({
            "from_bus": int(from_bus),
            "to_bus": int(to_bus),
            "p_from_mw": power_from.real,
            "q_from_mvar": power_from.imag,
            "p_to_mw": power_to.real,
            "q_to_mvar": power_to.imag,
            "p_loss_mw": power_loss.real,
            "q_loss_mvar": power_loss.imag,
        })

    return branch_flow


def solve_power_flow(case, tolerance=1e-8, maximum_iterations=10):
    # 牛顿法求解

    validate_case(case)
    bus_information = get_bus_information(case)
    y_bus = make_y_bus(case, bus_information)
    p_specified, q_specified = make_specified_power(case, bus_information)
    voltage, angle = make_initial_voltage(case, bus_information)

    history = []
    converged = False
    completed_iterations = 0
    maximum_mismatch = math.inf

    for iteration in range(maximum_iterations + 1):
        p_calculated, q_calculated = calculate_power(voltage, angle, y_bus)
        mismatch = make_mismatch(p_specified, q_specified, p_calculated, q_calculated, bus_information)
        maximum_mismatch = max(abs(value) for value in mismatch)

        history_item = {
            "iteration": iteration,
            "maximum_mismatch": maximum_mismatch,
            "maximum_correction": None,
        }
        history.append(history_item)

        if maximum_mismatch < tolerance:
            converged = True
            break

        if iteration == maximum_iterations:
            break

        jacobian = make_jacobian(voltage, angle, p_calculated, q_calculated, y_bus, bus_information)

        # J 是不平衡函数的雅可比，所以修正方程为 J dx = -mismatch。
        correction = solve_linear_equations(
            jacobian,
            [-value for value in mismatch],
        )
        history_item["maximum_correction"] = max(abs(value) for value in correction)

        angle_buses = bus_information["angle_buses"]
        pq_buses = bus_information["pq_buses"]
        angle_size = len(angle_buses)

        for position, bus_index in enumerate(angle_buses):
            angle[bus_index] += correction[position]

        for position, bus_index in enumerate(pq_buses):
            voltage[bus_index] *= 1.0 + correction[angle_size + position]
            if voltage[bus_index] <= 0.0:
                raise ArithmeticError("迭代产生了非正的电压幅值")

        completed_iterations = iteration + 1

    p_calculated, q_calculated = calculate_power(voltage, angle, y_bus)
    branch_flow = calculate_branch_flow(
        case,
        voltage,
        angle,
        bus_information,
    )

    return {
        "name": case["name"],
        "converged": converged,
        "iterations": completed_iterations,
        "maximum_mismatch": maximum_mismatch,
        "voltage": voltage,
        "angle_radian": angle,
        "angle_degree": [math.degrees(value) for value in angle],
        "p_injection_mw": [value * case["base_mva"] for value in p_calculated],
        "q_injection_mvar": [value * case["base_mva"] for value in q_calculated],
        "branch_flow": branch_flow,
        "history": history,
        "y_bus": y_bus,
        "bus_information": bus_information,
    }


def compare_with_matpower(case, result):
    # 比较计算结果与算例中保存的 MATPOWER 参考结果

    reference = case.get("reference")
    if reference is None:
        return None

    voltage_errors = [
        abs(value - reference_value)
        for value, reference_value in zip(result["voltage"], reference["voltage"])
    ]
    angle_errors = [
        abs(value - reference_value)
        for value, reference_value in zip(
            result["angle_degree"],
            reference["angle_degree"],
        )
    ]
    p_errors = [
        abs(value - reference_value)
        for value, reference_value in zip(
            result["p_injection_mw"],
            reference["p_injection_mw"],
        )
    ]
    q_errors = [
        abs(value - reference_value)
        for value, reference_value in zip(
            result["q_injection_mvar"],
            reference["q_injection_mvar"],
        )
    ]

    comparison = {
        "maximum_voltage_error": max(voltage_errors),
        "maximum_angle_error": max(angle_errors),
        "maximum_p_error_mw": max(p_errors),
        "maximum_q_error_mvar": max(q_errors),
    }

    # 自动生成的新算例中含有MATPOWER支路首、末端潮流参考值。
    if "branch_p_from_mw" in reference:
        branch_p_from_errors = [
            abs(item["p_from_mw"] - reference_value)
            for item, reference_value in zip(
                result["branch_flow"],
                reference["branch_p_from_mw"],
            )
        ]
        branch_q_from_errors = [
            abs(item["q_from_mvar"] - reference_value)
            for item, reference_value in zip(
                result["branch_flow"],
                reference["branch_q_from_mvar"],
            )
        ]
        branch_p_to_errors = [
            abs(item["p_to_mw"] - reference_value)
            for item, reference_value in zip(
                result["branch_flow"],
                reference["branch_p_to_mw"],
            )
        ]
        branch_q_to_errors = [
            abs(item["q_to_mvar"] - reference_value)
            for item, reference_value in zip(
                result["branch_flow"],
                reference["branch_q_to_mvar"],
            )
        ]

        comparison.update({
            "maximum_branch_p_from_error_mw": max(branch_p_from_errors),
            "maximum_branch_q_from_error_mvar": max(branch_q_from_errors),
            "maximum_branch_p_to_error_mw": max(branch_p_to_errors),
            "maximum_branch_q_to_error_mvar": max(branch_q_to_errors),
        })

    return comparison


def print_case_result(case, result):
    # 按照 MATPOWER 的主要版式打印系统、母线和支路结果

    comparison = compare_with_matpower(case, result)
    bus_information = result["bus_information"]
    bus_id_to_index = bus_information["bus_id_to_index"]
    generator_buses = {
        bus_id_to_index[int(row[0])]
        for row in case["gen"]
        if int(row[4]) > 0
    }
    online_generators = sum(1 for row in case["gen"] if int(row[4]) > 0)

    total_generation_p = 0.0
    total_generation_q = 0.0
    total_load_p = 0.0
    total_load_q = 0.0

    for index, bus_row in enumerate(case["bus"]):
        load_p = float(bus_row[2])
        load_q = float(bus_row[3])
        total_load_p += load_p
        total_load_q += load_q

        if index in generator_buses:
            total_generation_p += result["p_injection_mw"][index] + load_p
            total_generation_q += result["q_injection_mvar"][index] + load_q

    total_loss_p = sum(item["p_loss_mw"] for item in result["branch_flow"])
    total_loss_q = sum(item["q_loss_mvar"] for item in result["branch_flow"])

    print("\n" + "=" * 80)
    if result["converged"]:
        print(
            "Newton's method power flow converged in "
            f"{result['iterations']} iterations."
        )
    else:
        print(
            "Newton's method power flow did not converge in "
            f"{result['iterations']} iterations."
        )

    print("\n" + "=" * 80)
    print("|     System Summary                                                           |")
    print("=" * 80)
    print(f"Case: {case['name']}")
    print(f"How many?                 How much?              P (MW)            Q (MVAr)")
    print(f"---------------------     -------------------  -------------  -----------------")
    print(f"Buses          {len(case['bus']):6d}     Generation          {total_generation_p:11.2f}  {total_generation_q:13.2f}")
    print(f"Generators     {online_generators:6d}     Load                {total_load_p:11.2f}  {total_load_q:13.2f}")
    print(f"Loads          {sum(1 for row in case['bus'] if row[2] != 0 or row[3] != 0):6d}     Losses              {total_loss_p:11.2f}  {total_loss_q:13.2f}")
    print(f"Branches       {len(case['branch']):6d}")
    print(f"Maximum mismatch: {result['maximum_mismatch']:.6e} p.u.")

    print("\n" + "=" * 80)
    print("|     Bus Data                                                                 |")
    print("=" * 80)
    print(" Bus      Voltage          Generation             Load")
    print("  #   Mag(pu) Ang(deg)    P (MW)   Q (MVAr)    P (MW)   Q (MVAr)")
    print("----  -------  --------  --------  ---------  --------  ---------")

    for index, bus_row in enumerate(case["bus"]):
        load_p = float(bus_row[2])
        load_q = float(bus_row[3])

        if index in generator_buses:
            generation_p = result["p_injection_mw"][index] + load_p
            generation_q = result["q_injection_mvar"][index] + load_q
            generation_p_text = f"{generation_p:8.2f}"
            generation_q_text = f"{generation_q:9.2f}"
        else:
            generation_p_text = "       -"
            generation_q_text = "        -"

        load_p_text = f"{load_p:8.2f}" if load_p != 0.0 or load_q != 0.0 else "       -"
        load_q_text = f"{load_q:9.2f}" if load_p != 0.0 or load_q != 0.0 else "        -"

        print(
            f"{int(bus_row[0]):4d}  "
            f"{result['voltage'][index]:7.3f}  "
            f"{result['angle_degree'][index]:8.3f}  "
            f"{generation_p_text}  {generation_q_text}  "
            f"{load_p_text}  {load_q_text}"
        )

    print("\n" + "=" * 80)
    print("|     Branch Data                                                              |")
    print("=" * 80)
    print("Brnch   From   To     From Bus Injection     To Bus Injection          Loss")
    print("  #     Bus   Bus      P (MW)   Q (MVAr)      P (MW)   Q (MVAr)    P (MW)   Q (MVAr)")
    print("-----  ----  ----    --------  ---------    --------  ---------  --------  ---------")

    for number, item in enumerate(result["branch_flow"], start=1):
        print(
            f"{number:5d}  {item['from_bus']:4d}  {item['to_bus']:4d}    "
            f"{item['p_from_mw']:8.2f}  {item['q_from_mvar']:9.2f}    "
            f"{item['p_to_mw']:8.2f}  {item['q_to_mvar']:9.2f}  "
            f"{item['p_loss_mw']:8.3f}  {item['q_loss_mvar']:9.3f}"
        )

    if comparison is not None:
        print("\n" + "=" * 80)
        print("|     Comparison with MATPOWER                                                 |")
        print("=" * 80)
        print(f"Maximum voltage magnitude error : {comparison['maximum_voltage_error']:.6e} p.u.")
        print(f"Maximum voltage angle error     : {comparison['maximum_angle_error']:.6e} degree")
        print(f"Maximum active power error      : {comparison['maximum_p_error_mw']:.6e} MW")
        print(f"Maximum reactive power error    : {comparison['maximum_q_error_mvar']:.6e} MVAr")

        if "maximum_branch_p_from_error_mw" in comparison:
            print(f"Maximum branch PF error         : {comparison['maximum_branch_p_from_error_mw']:.6e} MW")
            print(f"Maximum branch QF error         : {comparison['maximum_branch_q_from_error_mvar']:.6e} MVAr")
            print(f"Maximum branch PT error         : {comparison['maximum_branch_p_to_error_mw']:.6e} MW")
            print(f"Maximum branch QT error         : {comparison['maximum_branch_q_to_error_mvar']:.6e} MVAr")

    return comparison
