import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False



c5_bus = [1, 2, 3, 4, 5]
c5_V   = [0.0, 0.0, 0.0, 0.0, 0.0]
c5_A   = [0.0, 0.0, 0.0, 0.0, 0.0]
c5_P   = [0.0, 0.0, 0.0, -0.003, 0.0]
c5_Q   = [-0.005, 0.0, 0.005, 0.003, 0.0]


c9_bus = [1, 2, 3, 4, 5, 6, 7, 8, 9]
c9_V   = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
c9_A   = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
c9_P   = [0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
c9_Q   = [-0.004, 0.004, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


c30_bus = list(range(1, 31))
c30_V   = [0,0,0,0,0,0,0,0,-0.001,0, -0.001,0,0,0,0,0,0,0,0,0,
           0,0,0,0,0,0,0,0,0,0]
c30_A   = [0,-0.001,0,0,0.004,0,0.002,0,0,0, 0,0,0,0,0,0,0,0,0,0,
           0,0,0,0.001,0.001,0,0,0,0,0.001]
c30_P   = [0.005,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
           0,0,0,0,0,0,0,0,0,0]
c30_Q   = [0.013,0.143,0,0,0,0,0,0,0,0, 0,0,0.009,0,0,0,0,0,0,0,
           0,0.036,0.017,0,0,0,0.017,0,0,0]



titles = ['电压幅值误差/p.u.', '电压相角误差/度', '有功注入误差/MW', '无功注入误差/MVAr']
all_data = [
    [(c5_bus, c5_V), (c9_bus, c9_V), (c30_bus, c30_V)],
    [(c5_bus, c5_A), (c9_bus, c9_A), (c30_bus, c30_A)],
    [(c5_bus, c5_P), (c9_bus, c9_P), (c30_bus, c30_P)],
    [(c5_bus, c5_Q), (c9_bus, c9_Q), (c30_bus, c30_Q)],
]
case_names = ['Case 5', 'Case 9', 'Case 30']

fig, axes = plt.subplots(4, 3, figsize=(15, 16))

for row in range(4):
    for col in range(3):
        ax = axes[row][col]
        buses, errors = all_data[row][col]
        ax.bar(buses, errors)
        ax.set_title(f'{case_names[col]} - {titles[row]}')
        ax.set_xlabel('节点号')
        ax.axhline(0, color='black', linewidth=0.5)

fig.suptitle('Python牛顿迭代法与MATPOWER结果误差对比', fontsize=14)
plt.tight_layout()
plt.savefig('error_comparison.png', dpi=150)
plt.show()
