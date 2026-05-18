import networkx as nx
import matplotlib.pyplot as plt
import time
import torch
import numpy as np
from matplotlib.collections import LineCollection

# 检查GPU可用性
GPU_AVAILABLE = torch.cuda.is_available()
if GPU_AVAILABLE:
    print("✓ GPU可用（PyTorch）")
else:
    print("⚠ 未检测到可用GPU，将使用CPU")

# 1. 创建有向图
G = nx.DiGraph()

# 2. 读取文件
print("读取数据中...")
start_time = time.time()
with open("Data.txt", "r") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        u, v = parts
        G.add_edge(int(u), int(v))
print(f"读取耗时: {time.time() - start_time:.2f}秒")

# 3. 基本统计信息
print(f"节点数: {G.number_of_nodes()}")
print(f"边数: {G.number_of_edges()}")

# 4. 布局计算（PyTorch GPU/CPU spring layout）
print("计算布局中...")
layout_start = time.time()

def gpu_spring_layout(edges, node_list, device='cuda', iterations=200, lr=0.1, k=None):
    n_nodes = len(node_list)
    node2idx = {node: i for i, node in enumerate(node_list)}
    idx2node = {i: node for i, node in enumerate(node_list)}
    if k is None:
        k = (1.0 / (n_nodes ** 0.5))
    pos = torch.randn(n_nodes, 2, device=device) * 0.01
    src = torch.tensor([node2idx[e[0]] for e in edges], dtype=torch.long, device=device)
    dst = torch.tensor([node2idx[e[1]] for e in edges], dtype=torch.long, device=device)
    for _ in range(iterations):
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        dist = torch.clamp(torch.norm(diff, dim=2, keepdim=True), min=1e-4)
        repulse = (k**2 / dist**2) * (diff / dist)
        net_repulse = repulse.sum(dim=1)
        edge_diff = pos[src] - pos[dst]
        edge_dist = torch.clamp(torch.norm(edge_diff, dim=1, keepdim=True), min=1e-4)
        attract = (edge_dist**2 / k) * (edge_diff / edge_dist)
        net_attract = torch.zeros_like(pos)
        net_attract.index_add_(0, src, -attract)
        net_attract.index_add_(0, dst, attract)
        force = net_repulse + net_attract
        pos = pos + lr * force
        pos = pos * 0.99
    pos_np = pos.cpu().numpy()
    return {idx2node[i]: (float(pos_np[i,0]), float(pos_np[i,1])) for i in range(n_nodes)}

edges = list(G.edges())
node_list = list(G.nodes())
if GPU_AVAILABLE and len(node_list) > 10:
    try:
        print("使用PyTorch GPU spring layout...")
        pos = gpu_spring_layout(edges, node_list, device='cuda', iterations=200)
    except Exception as e:
        print(f"GPU计算失败: {e}，切换到CPU...")
        pos = nx.spring_layout(G, k=0.5, iterations=50, seed=42)
else:
    print("使用CPU计算布局...")
    pos = nx.spring_layout(G, k=0.5, iterations=50, seed=42)

# 检查布局是否包含 NaN/Inf，如果是则使用随机布局
pos_arr = np.array([[p[0], p[1]] for p in pos.values()], dtype=float)
if not np.isfinite(pos_arr).all():
    print(f"⚠ 布局包含 NaN/Inf，使用随机布局替代")
    pos = {node: (np.random.randn() * 0.5, np.random.randn() * 0.5) for node in G.nodes()}
else:
    print(f"✓ 布局计算正常，坐标范围: x=[{pos_arr[:,0].min():.4f}, {pos_arr[:,0].max():.4f}], y=[{pos_arr[:,1].min():.4f}, {pos_arr[:,1].max():.4f}]")

print(f"布局计算耗时: {time.time() - layout_start:.2f}秒")

# 5. 绘图（仅Matplotlib静态PDF输出）
print("使用Matplotlib渲染...")
plt.figure(figsize=(12, 8))
# 计算PageRank值
pr = nx.pagerank(G, alpha=0.85, max_iter=100)
pr_values = [pr.get(node, 0) for node in G.nodes()]
# 节点大小和颜色归一化
pr_arr = np.array(pr_values)
node_sizes = 1000 * (pr_arr - pr_arr.min()) / (pr_arr.ptp() + 1e-6) + 20  # 20~1020
node_colors = pr_arr
print(f"[DEBUG] node_sizes范围: {node_sizes.min():.2f} ~ {node_sizes.max():.2f}")
print(f"[DEBUG] node_colors范围: {node_colors.min():.6f} ~ {node_colors.max():.6f}")
# 画边，设置透明度（使用 LineCollection，避免 FancyArrowPatch 导致的崩溃）
# 在边非常多时进行采样以避免内存和渲染问题
max_edges_to_draw = 200000
all_edges = list(G.edges())
if len(all_edges) > max_edges_to_draw:
    import random
    sampled_edges = random.sample(all_edges, max_edges_to_draw)
else:
    sampled_edges = all_edges

edge_lines = []
for u, v in sampled_edges:
    if u in pos and v in pos:
        xu, yu = pos[u]
        xv, yv = pos[v]
        if np.isfinite(xu) and np.isfinite(yu) and np.isfinite(xv) and np.isfinite(yv):
            edge_lines.append(((xu, yu), (xv, yv)))

print(f"[DEBUG] edge_lines数量: {len(edge_lines)}")
print(f"[DEBUG] sampled_edges数量: {len(sampled_edges)}")

# 防止布局坐标范围过小或包含 NaN/Inf 导致绘图不可见：检测并适当放大/过滤
xs = np.array([p[0] for p in pos.values()], dtype=float)
ys = np.array([p[1] for p in pos.values()], dtype=float)
finite_mask = np.isfinite(xs) & np.isfinite(ys)
print(f"[DEBUG] 有效坐标数（finite）: {finite_mask.sum()} / {len(xs)}")
if finite_mask.sum() == 0:
    # 没有有效坐标，退回到默认范围
    xmin, xmax, ymin, ymax = -1.0, 1.0, -1.0, 1.0
else:
    xs_f = xs[finite_mask]
    ys_f = ys[finite_mask]
    print(f"[DEBUG] 坐标范围: x=[{xs_f.min():.4f}, {xs_f.max():.4f}], y=[{ys_f.min():.4f}, {ys_f.max():.4f}]")
    print(f"[DEBUG] 坐标跨度: dx={np.ptp(xs_f):.6f}, dy={np.ptp(ys_f):.6f}")
    # 若范围过小则放大
    if np.ptp(xs_f) < 1e-6 and np.ptp(ys_f) < 1e-6:
        scale = 1e3
        pos = {n: (p[0]*scale, p[1]*scale) for n, p in pos.items()}
        # 重新构造 edge_lines（使用放大后的位置）
        edge_lines = []
        for u, v in sampled_edges:
            if u in pos and v in pos:
                xu, yu = pos[u]
                xv, yv = pos[v]
                if np.isfinite(xu) and np.isfinite(yu) and np.isfinite(xv) and np.isfinite(yv):
                    edge_lines.append(((xu, yu), (xv, yv)))
        xs = np.array([p[0] for p in pos.values()], dtype=float)
        ys = np.array([p[1] for p in pos.values()], dtype=float)
        finite_mask = np.isfinite(xs) & np.isfinite(ys)
        xs_f = xs[finite_mask]
        ys_f = ys[finite_mask]

ax = plt.gca()
if edge_lines:
    lc = LineCollection(edge_lines, colors='gray', linewidths=0.5, alpha=0.15, zorder=1)
    ax.add_collection(lc)
# 根据有效节点位置设置轴范围，给一点边距
if finite_mask.sum() == 0:
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
else:
    xmin, xmax = float(xs_f.min()), float(xs_f.max())
    ymin, ymax = float(ys_f.min()), float(ys_f.max())
    dx = xmax - xmin
    dy = ymax - ymin
    if dx == 0:
        dx = 1.0
    if dy == 0:
        dy = 1.0
    margin = 0.05
    print(f"[DEBUG] 设置轴范围: xlim=[{xmin - dx * margin:.4f}, {xmax + dx * margin:.4f}], ylim=[{ymin - dy * margin:.4f}, {ymax + dy * margin:.4f}]")
    ax.set_xlim(xmin - dx * margin, xmax + dx * margin)
    ax.set_ylim(ymin - dy * margin, ymax + dy * margin)
    ax.set_aspect('equal', adjustable='box')
# 画节点，PageRank值映射到大小和颜色
nodes = nx.draw_networkx_nodes(
    G,
    pos,
    node_size=node_sizes,
    node_color=node_colors,
    cmap=plt.cm.viridis,
    alpha=0.8
)
plt.colorbar(nodes, label="PageRank")
plt.title("Graph Visualization from Data.txt (PageRank Highlighted)")
plt.axis('off')
plt.tight_layout()
plt.savefig("graph_output.pdf", format="pdf", bbox_inches="tight")
print("已保存为 graph_output.pdf")
# plt.show()  # 如需弹窗显示图片请取消注释

print("完成！")
