from pathlib import Path
from pprint import pformat

from mat4py import loadmat


# 使用其他算例时，只需要修改这一行
# 例如改为："case30_data.mat" 或 "case118_data.mat"
MAT_FILE_NAME = "case145_data.mat"


def read_mat_file(mat_file):

    mat_data = loadmat(str(mat_file))

    # MATPOWER潮流计算未收敛时，不生成Python参考数据。
    success = int(mat_data["success"])
    if success == 0:
        raise RuntimeError("MATPOWER潮流计算没有收敛，停止转换数据")

    # MATLAB导出的原始数据
    base_mva = float(mat_data["baseMVA"])
    bus_original = mat_data["bus_original"]
    gen_original = mat_data["gen_original"]
    branch_original = mat_data["branch_original"]

    # MATPOWER运行runpf后得到的结果
    bus_result = mat_data["bus_result"]
    gen_result = mat_data["gen_result"]
    branch_result = mat_data["branch_result"]

    # 处理case_name
    if "case_name" in mat_data:
        case_name = mat_data["case_name"]
    else:
        case_name = mat_file.stem

    if isinstance(case_name, list):
        characters = []
        for value in case_name:
            characters.append(str(value))
        case_name = "".join(characters)
    else:
        case_name = str(case_name)

    # 1. 转换母线数据
    # MATPOWER bus中的列：
    # 0编号, 1类型, 2Pd, 3Qd, 4Gs, 5Bs, 7Vm, 8Va
    # power_flow.py需要：
    # (编号, 类型, Pd, Qd, Gs, Bs, Vm, Va)
    bus = []
    for row in bus_original:
        bus.append((int(row[0]), int(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]), float(row[7]), float(row[8])))

    
    # 2. 转换发电机数据
    # MATPOWER gen中的列：
    # 0母线, 1Pg, 2Qg, 5Vg, 7status
    # power_flow.py需要：
    # (母线, Pg, Qg, Vg, status)
    
    gen = []
    for row in gen_original:
        gen.append((int(row[0]), float(row[1]), float(row[2]), float(row[5]), int(row[7])))

    
    # 3. 转换支路数据
    # MATPOWER branch中的列：
    # 0起点, 1终点, 2r, 3x, 4b, 8tap, 9shift, 10status
    # power_flow.py需要：
    # (起点, 终点, r, x, b, tap, shift, status)
    branch = []
    for row in branch_original:
        branch.append((int(row[0]), int(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[8]), float(row[9]), int(row[10])))


    # 4. 整理MATPOWER参考结果
    # bus_result的第7、8列分别为计算后的Vm和Va
    # 节点注入功率 = 节点在线发电机功率之和 - 节点负荷
    voltage = [float(row[7]) for row in bus_result]
    angle_degree = [float(row[8]) for row in bus_result]

    # 第2、3列为有功和无功的注入
    p_injection_mw = [-float(row[2]) for row in bus_original]
    q_injection_mvar = [-float(row[3]) for row in bus_original]

    # 母线编号和母线在列表中的位置
    bus_id_to_index = {int(row[0]): index for index, row in enumerate(bus_original)}

    # 把发电机功率加在对应的母线上
    for row in gen_result:
        status = int(row[7])

        if status <= 0:
            continue

        bus_id = int(row[0])
        bus_index = bus_id_to_index[bus_id]

        p_injection_mw[bus_index] += float(row[1])
        q_injection_mvar[bus_index] += float(row[2])

    # 第14～17列分别为PF、QF、PT、QT。
    branch_p_from_mw = [float(row[13]) for row in branch_result]
    branch_q_from_mvar = [float(row[14]) for row in branch_result]
    branch_p_to_mw = [float(row[15]) for row in branch_result]
    branch_q_to_mvar = [float(row[16]) for row in branch_result]

    case_data = {
        "name": case_name,
        "base_mva": base_mva,
        "bus": bus,
        "gen": gen,
        "branch": branch,
        "reference": {
            "voltage": voltage,
            "angle_degree": angle_degree,
            "p_injection_mw": p_injection_mw,
            "q_injection_mvar": q_injection_mvar,
            "branch_p_from_mw": branch_p_from_mw,
            "branch_q_from_mvar": branch_q_from_mvar,
            "branch_p_to_mw": branch_p_to_mw,
            "branch_q_to_mvar": branch_q_to_mvar,
        },
    }

    return case_data


def save_case_data(case_data, output_file, mat_file_name):
    # 把转换后的字典写入caseX_data.py文件
    # pformat用来控制输出格式，根据内容长度自动换行缩进
    # sort_dicts=False表示不要自动按照字典键名排序，而是保留原来的键顺序
    # width=120表示尽量把每行控制在 120 个字符以内，超过时自动换行。
    file_content = (
        '"""由try_mat4py.py根据'
        + mat_file_name
        + '自动生成的数据文件。"""\n\n\n'
        + "CASE_DATA = "
        + pformat(case_data, sort_dicts=False, width=120)
        + "\n"
    )

    output_file.write_text(file_content, encoding="utf-8")


def main():
    # 读取MAT文件，完成数据转换，并生成caseX_data.py

    current_folder = Path(__file__).resolve().parent
    mat_file = current_folder / MAT_FILE_NAME

    if not mat_file.exists():
        raise FileNotFoundError(f"找不到MAT文件：{mat_file}")

    case_data = read_mat_file(mat_file)

    output_file = (current_folder/f"{case_data['name']}_data.py")

    save_case_data(case_data, output_file, MAT_FILE_NAME)

    print("MAT文件读取成功：", mat_file)
    print("算例名称：", case_data["name"])
    print("母线数量：", len(case_data["bus"]))
    print("发电机数量：", len(case_data["gen"]))
    print("支路数量：", len(case_data["branch"]))
    print("Python数据文件已经生成：", output_file)


if __name__ == "__main__":
    main()
