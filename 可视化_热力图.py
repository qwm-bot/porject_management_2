import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import time

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("邻接矩阵热力图可视化")
print("=" * 60)

# 1. 读取图
print("\n[1] 读取数据中...")
start_time = time.time()
G = nx.DiGraph()
with open("Data.txt", "r") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        u, v = parts
        G.add_edge(int(u), int(v))
print(f"    节点数: {G.number_of_nodes()}, 边数: {G.number_of_edges()}")
print(f"    读取耗时: {time.time() - start_time:.2f}秒")

# 2. 计算入度并选择Top-N节点
print("\n[2] 计算入度并选择Top节点...")
in_degree = dict(G.in_degree())
out_degree = dict(G.out_degree())

# 按入度降序排列节点
top_n = min(200, G.number_of_nodes())  # 200个节点可视化效果更好
top_nodes_sorted = sorted(G.nodes(), key=lambda node: in_degree[node], reverse=True)[:top_n]

print(f"    选择 Top-{top_n} 节点")
print(f"    入度范围: {in_degree[top_nodes_sorted[0]]:.0f} ~ {in_degree[top_nodes_sorted[-1]]:.0f}")

# 3. 构造索引映射（保持节点的排序）
node_to_idx = {node: i for i, node in enumerate(top_nodes_sorted)}

# 4. 构造邻接矩阵
print("\n[3] 构造邻接矩阵...")
start_time = time.time()
adj_matrix = np.zeros((top_n, top_n), dtype=np.float32)
for u, v in G.edges():
    if u in node_to_idx and v in node_to_idx:
        adj_matrix[node_to_idx[u], node_to_idx[v]] = 1.0

non_zero = np.count_nonzero(adj_matrix)
density = non_zero / (top_n * top_n)
print(f"    矩阵形状: {adj_matrix.shape}")
print(f"    非零元素: {non_zero} ({density:.6f})")
print(f"    耗时: {time.time() - start_time:.2f}秒")

# 5. 绘制热力图
print("\n[4] 绘制热力图...")
fig = plt.figure(figsize=(18, 8))

# 左图：热力图
ax1 = plt.subplot(1, 2, 1)
im1 = ax1.imshow(adj_matrix, cmap='YlOrRd', aspect='auto', interpolation='nearest')
ax1.set_title(f"邻接矩阵热力图（Top-{top_n} 节点，按入度排序）\n行=源 | 列=目标 | 颜色深=连接多", 
              fontsize=13, fontweight='bold', pad=15)
ax1.set_xlabel("目标节点 (To)", fontsize=11)
ax1.set_ylabel("源节点 (From)", fontsize=11)
cbar1 = plt.colorbar(im1, ax=ax1, label='连接')

# 添加grid增强可读性
ax1.set_xticks(np.arange(0, top_n, 20))
ax1.set_yticks(np.arange(0, top_n, 20))
ax1.grid(True, which='major', color='gray', linestyle='--', alpha=0.2, linewidth=0.5)

# 右图：对数尺度（展示稀疏模式）
ax2 = plt.subplot(1, 2, 2)
# 计算连接概率（用于更好的可视化）
conn_prob = np.zeros_like(adj_matrix)
for i in range(top_n):
    for j in range(top_n):
        if adj_matrix[i, j] > 0:
            conn_prob[i, j] = 1.0 + np.log(np.abs(adj_matrix[i, j]) + 1)

im2 = ax2.imshow(conn_prob, cmap='RdYlBu_r', aspect='auto', interpolation='nearest')
ax2.set_title(f"连接强度分布\n白色=无连接 | 蓝=连接多", 
              fontsize=13, fontweight='bold', pad=15)
ax2.set_xlabel("目标节点 (To)", fontsize=11)
ax2.set_ylabel("源节点 (From)", fontsize=11)
cbar2 = plt.colorbar(im2, ax=ax2, label='强度')

ax2.set_xticks(np.arange(0, top_n, 20))
ax2.set_yticks(np.arange(0, top_n, 20))
ax2.grid(True, which='major', color='gray', linestyle='--', alpha=0.2, linewidth=0.5)

plt.tight_layout()

# 保存
output_path = "可视化_邻接矩阵热力图.pdf"
plt.savefig(output_path, format='pdf', dpi=150, bbox_inches='tight')
print(f"✓ 已保存为 {output_path}")

# 统计信息
print("\n[图的统计信息]")
print(f"  矩阵密度: {density:.6f}")
print(f"  平均出度: {adj_matrix.sum() / top_n:.2f}")
print(f"  平均入度: {adj_matrix.sum() / top_n:.2f}")

# 识别高度互连的节点对
print("\n[社区结构分析]")
mutual_count = 0
for i in range(top_n):
    for j in range(i+1, top_n):
        if adj_matrix[i, j] > 0 and adj_matrix[j, i] > 0:
            mutual_count += 1

reciprocal_ratio = mutual_count / max(1, non_zero // 2)
print(f"  相互指向的节点对: {mutual_count}")
print(f"  往返率: {reciprocal_ratio:.2%}")

# 节点入度分布
degrees = [in_degree[node] for node in top_nodes_sorted]
print(f"  Top-{top_n}节点的入度统计:")
print(f"    最大: {max(degrees):.0f}")
print(f"    最小: {min(degrees):.0f}")
print(f"    平均: {np.mean(degrees):.2f}")
print(f"    中位数: {np.median(degrees):.2f}")

print("\n完成！")