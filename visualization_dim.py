import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import time
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("原始数据集探索性可视化（为PageRank实现做准备）")
print("=" * 60)

# 1. 读取图（原始数据处理，无任何算法计算）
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

# 2. 计算原始拓扑特征：入度（PageRank的核心基础特征，无算法参与）
print("\n[2] 计算原始拓扑特征（入度）...")
in_degree = dict(G.in_degree())  # 纯原始数据特征

# 3. 生成node embedding（仅用于可视化网络拓扑，与PageRank无关）
print("\n[3] 生成节点Embedding中...")
start_time = time.time()

try:
    from node2vec import Node2Vec
    print("    使用Node2Vec...")
    G_undirected = G.to_undirected()
    temp_folder = os.path.join("D:", os.sep, "Pagerank", "tmp")
    os.makedirs(temp_folder, exist_ok=True)
    n2v = Node2Vec(G_undirected, dimensions=64, walk_length=30, num_walks=200, workers=4, seed=42, temp_folder=temp_folder)
    model = n2v.fit(window=10, min_count=1, batch_words=4)
    embeddings = np.array([model.wv[str(node)] for node in G.nodes()])
    print(f"    Embedding维度: {embeddings.shape}")
    
except ImportError:
    print("    ⚠ 未找到node2vec库，使用备选方案（Spectral Embedding）...")
    from sklearn.manifold import SpectralEmbedding
    G_undirected = G.to_undirected()
    adj_matrix = nx.to_scipy_sparse_array(G_undirected)
    se = SpectralEmbedding(n_components=64, affinity='precomputed', random_state=42)
    embeddings = se.fit_transform(adj_matrix.toarray() + 1)

print(f"    耗时: {time.time() - start_time:.2f}秒")

# 4. 降维到2D（仅可视化拓扑结构）
print("\n[4] 降维到2D中...")
start_time = time.time()

try:
    from umap import UMAP
    print("    使用UMAP...")
    reducer = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    pos_2d = reducer.fit_transform(embeddings)
    
except ImportError:
    print("    ⚠ 未找到umap库，使用t-SNE...")
    from sklearn.manifold import TSNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    pos_2d = tsne.fit_transform(embeddings)

print(f"    耗时: {time.time() - start_time:.2f}秒")

# 5. 位置字典
pos = {node: pos_2d[i] for i, node in enumerate(G.nodes())}

# 6. 绘图：纯原始数据可视化，用【入度】编码节点（无PageRank）
print("\n[5] 绘制原始数据拓扑图中...")
fig, ax = plt.subplots(figsize=(16, 12))

# 原始特征：入度（核心！PageRank的计算基础）
in_degree_values = np.array([in_degree[node] for node in G.nodes()])
# 节点大小/颜色 = 原始入度（完全不使用PageRank）
node_sizes = 100 + 900 * (in_degree_values - in_degree_values.min()) / (in_degree_values.ptp() + 1e-6)
node_colors = in_degree_values

# 边采样优化（仅为可视化清晰，不修改原始数据）
edges = list(G.edges())
if len(edges) > 100000:
    sampled_edges = np.random.choice(len(edges), size=100000, replace=False)
    edges = [edges[i] for i in sampled_edges]

# 绘制边
from matplotlib.collections import LineCollection
edge_lines = []
for u, v in edges:
    if u in pos and v in pos:
        edge_lines.append((pos[u], pos[v]))

if edge_lines:
    lc = LineCollection(edge_lines, colors='gray', linewidths=0.3, alpha=0.1, zorder=1)
    ax.add_collection(lc)

# 绘制节点：编码原始入度
scatter = ax.scatter(
    pos_2d[:, 0], pos_2d[:, 1],
    s=node_sizes,
    c=node_colors,
    cmap=plt.cm.viridis,
    alpha=0.8,
    edgecolors='black',
    linewidths=0.3
)

# 图例：标注入度（原始特征）
cbar = plt.colorbar(scatter, ax=ax, label='节点入度（原始拓扑特征）')
ax.set_title("原始图数据集拓扑可视化\n节点大小和颜色=原始入度（PageRank计算基础）",
             fontsize=16, fontweight='bold')
ax.axis('off')
plt.tight_layout()

# 保存
output_path = "raw_data_visualization.pdf"
plt.savefig(output_path, format='pdf', dpi=150, bbox_inches='tight')
print(f"\n✓ 原始数据可视化已保存为 {output_path}")

print("\n完成！")