import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
import scipy.cluster.hierarchy as sch
import time
from fractions import Fraction

# GPU 可选
try:
    import cupy as cp
    use_gpu = True
    print("✓ GPU 加速已启用 (cupy)")
except ImportError:
    use_gpu = False
    print("⚠ GPU 加速不可用，使用 CPU")

plt.rcParams['font.sans-serif']=['SimHei'] #用来正常显示中文标签
plt.rcParams['axes.unicode_minus']=False #用来正常显示负号

# 分数格式化函数
def format_fraction(x, pos=None):
    """将小数转换为分数形式显示."""
    if x == 0:
        return '0'
    # 四舍五入到合理的小数位数
    frac = Fraction(x).limit_denominator(1000)
    if frac.denominator == 1:
        return f"{frac.numerator}"
    else:
        return f"{frac.numerator}/{frac.denominator}"

fraction_formatter = FuncFormatter(format_fraction)

print("="*60)
print("大规模邻接矩阵分块热力图可视化 (9500节点)")
print("="*60)

# ---------------------------
# 1. 读取图
start_time = time.time()
G = nx.DiGraph()
with open("Data.txt", "r") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        u, v = parts
        G.add_edge(int(u), int(v))
N = G.number_of_nodes()
print(f"节点数: {N}, 边数: {G.number_of_edges()}, 读取耗时: {time.time()-start_time:.2f}s")

# ---------------------------
# 2. 构造稀疏邻接矩阵
nodes = list(G.nodes())
node_to_idx = {node:i for i,node in enumerate(nodes)}

rows, cols = [], []
for u,v in G.edges():
    rows.append(node_to_idx[u])
    cols.append(node_to_idx[v])

data = np.ones(len(rows), dtype=np.float32)
adj_sparse = sp.csr_matrix((data, (rows, cols)), shape=(N,N))
print(f"稀疏矩阵非零元素: {adj_sparse.nnz}/{N*N} ({adj_sparse.nnz/(N*N):.6f})")

# ---------------------------
# 3. 全局稀疏概览
plt.figure(figsize=(10,10))
plt.spy(adj_sparse, markersize=0.5)
plt.title("全局网络稀疏概览 (9500节点)")
plt.xlabel("目标节点")
plt.ylabel("源节点")
plt.tight_layout()
plt.savefig("全局稀疏概览.pdf", dpi=150)
plt.close()
print("✓ 已保存全局稀疏概览 PDF")

# ---------------------------
# 4. Top-N 核心节点热力图 (聚类排序)
top_n = 500
in_degree = dict(G.in_degree())
top_nodes = sorted(G.nodes(), key=lambda n: in_degree[n], reverse=True)[:top_n]
node_to_idx_top = {node:i for i,node in enumerate(top_nodes)}

# 构造 Top-N 矩阵
if use_gpu:
    adj_top = cp.zeros((top_n, top_n), dtype=cp.float32)
    for u,v in G.edges():
        if u in node_to_idx_top and v in node_to_idx_top:
            adj_top[node_to_idx_top[u], node_to_idx_top[v]] = 1.0
    adj_top = cp.asnumpy(adj_top)
else:
    adj_top = np.zeros((top_n, top_n), dtype=np.float32)
    for u,v in G.edges():
        if u in node_to_idx_top and v in node_to_idx_top:
            adj_top[node_to_idx_top[u], node_to_idx_top[v]] = 1.0

# 聚类排序
linkage = sch.linkage(adj_top, method='average')
idx = sch.fcluster(linkage, t=top_n, criterion='maxclust')
sort_idx = np.argsort(idx)
adj_top_sorted = adj_top[sort_idx,:][:,sort_idx]

# 绘制 Top-N 热力图
fig, axes = plt.subplots(1,2, figsize=(18,8))
im1 = axes[0].imshow(adj_top_sorted, cmap='YlOrRd', norm=Normalize(vmin=0, vmax=1))
axes[0].set_title(f"Top-{top_n} 核心节点邻接矩阵 (聚类排序)")
axes[0].set_xlabel("目标节点")
axes[0].set_ylabel("源节点")
cbar1 = plt.colorbar(im1, ax=axes[0], label='连接强度')
cbar1.ax.yaxis.set_major_formatter(fraction_formatter)

im2 = axes[1].imshow(adj_top_sorted, cmap='RdYlBu_r', norm=Normalize(vmin=0, vmax=1))
axes[1].set_title("对数色彩显示稀疏模式")
axes[1].set_xlabel("目标节点")
axes[1].set_ylabel("源节点")
cbar2 = plt.colorbar(im2, ax=axes[1], label='连接强度')
cbar2.ax.yaxis.set_major_formatter(fraction_formatter)

plt.tight_layout()
plt.savefig("核心节点热力图.pdf", dpi=150)
plt.close()
print("✓ 已保存 Top-N 热力图 PDF")

# ---------------------------
# 5. 全局分块热力图
print("\n[5] 分块全局热力图...")
# 聚类排序全局节点（速度可接受）
linkage_global = sch.linkage(adj_sparse.toarray(), method='average')  # 小心内存：9500节点需 ~350MB
idx_global = sch.fcluster(linkage_global, t=20, criterion='maxclust')  # 20个块
sort_idx_global = np.argsort(idx_global)
adj_sorted_global = adj_sparse[sort_idx_global,:][:,sort_idx_global].toarray()

# 分块显示
block_size = 500
num_blocks = int(np.ceil(N/block_size))

fig, axes = plt.subplots(num_blocks, num_blocks, figsize=(20,20))
for i in range(num_blocks):
    for j in range(num_blocks):
        row_start = i*block_size
        row_end = min((i+1)*block_size, N)
        col_start = j*block_size
        col_end = min((j+1)*block_size, N)
        block = adj_sorted_global[row_start:row_end, col_start:col_end]
        ax = axes[i,j]
        if block.sum()>0:
            ax.imshow(block, cmap='YlOrRd', norm=Normalize(vmin=0, vmax=1))
        ax.axis('off')
plt.suptitle("分块全局热力图 (聚类排序)", fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("分块全局热力图.pdf", dpi=150)
plt.close()
print("✓ 已保存分块全局热力图 PDF")

print("\n完成！")