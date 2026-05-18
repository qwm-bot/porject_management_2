import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import time
from networkx.algorithms.community import louvain_communities

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("原始数据集可视化：社区聚类分析（为PageRank实现做准备）")
print("=" * 60)

# 1. 读取图（原始数据处理）
print("\n[1] 读取原始数据中...")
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

# 2. 计算原始拓扑特征：入度（PageRank核心基础）
print("\n[2] 计算原始特征：节点入度...")
in_degree = dict(G.in_degree())

# 3. 社区发现（Louvain算法，纯原始数据拓扑分析）
print("\n[3] 使用Louvain算法检测社区中...")
start_time = time.time()
# 转换为无向图进行社区检测
G_undirected = G.to_undirected()
communities = list(louvain_communities(G_undirected, seed=42))
print(f"    检测到 {len(communities)} 个社区")
print(f"    社区大小: {[len(c) for c in communities]}")
print(f"    耗时: {time.time() - start_time:.2f}秒")

# 4. 节点社区映射
node_community = {}
for comm_id, comm in enumerate(communities):
    for node in comm:
        node_community[node] = comm_id

# 5. 计算布局
print("\n[4] 计算spring layout布局中...")
start_time = time.time()
pos = nx.spring_layout(G, k=1.0, iterations=100, seed=42)
print(f"    耗时: {time.time() - start_time:.2f}秒")

# 6. 绘图：纯原始数据可视化
print("\n[5] 绘图中...")
fig, ax = plt.subplots(figsize=(16, 12))

# 原始特征：入度（节点大小） + 社区（节点颜色）
in_degree_values = np.array([in_degree[node] for node in G.nodes()])
node_sizes = 100 + 900 * (in_degree_values - in_degree_values.min()) / (in_degree_values.ptp() + 1e-6)
node_colors = np.array([node_community.get(node, 0) for node in G.nodes()])

# 绘制边
nx.draw_networkx_edges(
    G, pos,
    ax=ax,
    edge_color='gray',
    alpha=0.1,
    width=0.5,
    arrows=False
)

# 绘制节点
nodes = nx.draw_networkx_nodes(
    G, pos,
    ax=ax,
    node_size=node_sizes,
    node_color=node_colors,
    cmap=plt.cm.tab20,
    alpha=0.8,
    edgecolors='black',
    linewidths=0.5
)

ax.set_title("原始图数据集社区聚类可视化\n节点颜色=社区结构 | 节点大小=原始入度（PageRank计算基础）", 
             fontsize=16, fontweight='bold')
ax.axis('off')
plt.tight_layout()

# 保存
output_path = "可视化_原始数据_社区聚类.pdf"
plt.savefig(output_path, format='pdf', dpi=150, bbox_inches='tight')
print(f"\n✓ 已保存为 {output_path}")

# 社区统计（原始数据指标，无PageRank）
print("\n[社区统计 - 原始数据]")
for i, comm in enumerate(communities):
    node_count = len(comm)
    total_in = sum(in_degree[node] for node in comm)
    avg_in = total_in / node_count if node_count > 0 else 0
    print(f"  社区 {i}: {node_count:4d} 个节点, 总入度: {total_in:4d}, 平均入度: {avg_in:.2f}")

print("\n完成！")