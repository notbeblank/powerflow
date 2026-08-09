clear;
clc;

case_name = 'case145';

% 原始数据
mpc = loadcase(case_name);

baseMVA = mpc.baseMVA;
bus_original = mpc.bus;
gen_original = mpc.gen;
branch_original = mpc.branch;

% 运行结果
mpopt = mpoption('verbose', 0, 'out.all', 0);
[results, success] = runpf(mpc, mpopt);

bus_result = results.bus;
gen_result = results.gen;
branch_result = results.branch;
elapsed_time = results.et;


output_file = [case_name '_data.mat'];


save(output_file, ...
    'case_name', ...
    'baseMVA', ...
    'bus_original', ...
    'gen_original', ...
    'branch_original', ...
    'success', ...
    'elapsed_time', ...
    'bus_result', ...
    'gen_result', ...
    'branch_result', ...
    '-v7');

fprintf('算例：%s\n', case_name);
fprintf('潮流是否收敛：%d\n', success);
fprintf('数据已经保存到：%s\n', output_file);