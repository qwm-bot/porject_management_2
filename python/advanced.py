class PageRank:
    def __init__(self, d=0.85, eps=1e-6, max_iter=100, block_size=10000):
        self.d = d
        self.eps = eps
        self.max_iter = max_iter
        self.block_size = block_size

        self.N = 0
        # 入边 CSR（压缩稀疏存储）：
        # in_offsets[v]..in_offsets[v+1] 是所有指向 v 的源点 u
        self.in_offsets = None
        self.in_neighbors = None

        # 出度与其倒数（用于减少迭代中的除法开销）
        self.outdeg = None
        self.inv_outdeg = None

        # dangling 节点列表（出度为 0），用于更快地计算 dangling mass
        self.dangling_nodes = None

        self.pr = []

    # ======================
    # 读取图（稀疏存储）
    # ======================
    def load_graph(self, file_path):
        """读取边列表文件，构建入边 CSR。

        相比 list-of-lists：
        - 不再缓存全部 edges（显著减少峰值内存）
        - 入边用两条连续数组表示（更省内存，遍历更快）
        """
        from array import array

        # -------- Pass 1: 仅统计最大点编号 --------
        max_node = -1
        with open(file_path, "r", buffering=1024 * 1024) as f:
            for line in f:
                if not line.strip():
                    continue
                u_str, v_str = line.split()
                u = int(u_str)
                v = int(v_str)
                if u > max_node:
                    max_node = u
                if v > max_node:
                    max_node = v

        self.N = max_node + 1
        N = self.N

        # -------- Pass 2: 统计出度与每个点的入度（用于建 CSR offsets） --------
        outdeg = array("I", [0]) * N
        indeg = array("I", [0]) * N
        edge_count = 0

        with open(file_path, "r", buffering=1024 * 1024) as f:
            for line in f:
                if not line.strip():
                    continue
                u_str, v_str = line.split()
                u = int(u_str)
                v = int(v_str)
                outdeg[u] += 1
                indeg[v] += 1
                edge_count += 1

        # -------- 建 offsets（前缀和） --------
        in_offsets = array("Q", [0]) * (N + 1)
        running = 0
        for i in range(N):
            in_offsets[i] = running
            running += indeg[i]
        in_offsets[N] = running

        # 这里 running 应等于 edge_count
        M = running
        in_neighbors = array("I", [0]) * M

        # -------- Pass 3: 填充 neighbors --------
        write_pos = array("Q", in_offsets)  # 可变游标（会被递增）
        with open(file_path, "r", buffering=1024 * 1024) as f:
            for line in f:
                if not line.strip():
                    continue
                u_str, v_str = line.split()
                u = int(u_str)
                v = int(v_str)
                pos = write_pos[v]
                in_neighbors[pos] = u
                write_pos[v] = pos + 1

        # -------- 预计算 inv_outdeg 与 dangling 列表 --------
        inv_outdeg = array("d", [0.0]) * N
        dangling_nodes = array("I")
        for i in range(N):
            od = outdeg[i]
            if od == 0:
                dangling_nodes.append(i)
            else:
                inv_outdeg[i] = 1.0 / od

        self.outdeg = outdeg
        self.inv_outdeg = inv_outdeg
        self.dangling_nodes = dangling_nodes
        self.in_offsets = in_offsets
        self.in_neighbors = in_neighbors

    # ======================
    # 初始化
    # ======================
    def init_rank(self):
        from array import array

        init = 1.0 / self.N
        self.pr = array("d", [init]) * self.N

    # ======================
    # Block + Sparse PageRank
    # ======================
    def iterate_block(self):
        from array import array

        N = self.N
        d = self.d
        pr = self.pr
        inv_outdeg = self.inv_outdeg
        in_offsets = self.in_offsets
        in_neighbors = self.in_neighbors
        dangling_nodes = self.dangling_nodes
        block_size = self.block_size

        # ---------- dangling 处理（只遍历 dangling 节点列表） ----------
        dangling_sum = 0.0
        for i in dangling_nodes:
            dangling_sum += pr[i]

        base = (1.0 - d) / N
        dangling_share = d * dangling_sum / N
        base_term = base + dangling_share

        # new_pr 初始化为 teleport + dangling 均匀分配
        new_pr = array("d", [base_term]) * N

        # ---------- Block 分块计算（入边 CSR 遍历） ----------
        for start in range(0, N, block_size):
            end = start + block_size
            if end > N:
                end = N

            for j in range(start, end):
                begin = in_offsets[j]
                stop = in_offsets[j + 1]
                rank_sum = 0.0
                for pos in range(begin, stop):
                    i = in_neighbors[pos]
                    rank_sum += pr[i] * inv_outdeg[i]
                new_pr[j] += d * rank_sum

        # ---------- 收敛判断 ----------
        diff = 0.0
        for i in range(N):
            diff += abs(new_pr[i] - pr[i])

        self.pr = new_pr
        return diff

    # ======================
    # 运行
    # ======================
    def run(self):
        self.init_rank()

        for it in range(self.max_iter):
            diff = self.iterate_block()
            print(f"iter {it}, diff = {diff:.10f}")

            if diff < self.eps:
                break

    # ======================
    # TopK
    # ======================
    def topk(self, k=100):
        import heapq

        if k <= 0:
            return []

        heap = []  # 存 (score, -node)，保证 tie 时 node 小者更优
        push = heapq.heappush
        replace = heapq.heapreplace

        for node, score in enumerate(self.pr):
            item = (score, -node)
            if len(heap) < k:
                push(heap, item)
            else:
                if item > heap[0]:
                    replace(heap, item)

        heap.sort(key=lambda x: (-x[0], -x[1]))
        return [(-neg_node, score) for score, neg_node in heap]

    # ======================
    # 保存全部
    # ======================
    def save_all(self, file_path):
        with open(file_path, "w") as f:
            for i in range(self.N):
                f.write(f"{i}\t{self.pr[i]:.12f}\n")

    # ======================
    # 保存 TopK
    # ======================
    def save_topk(self, file_path, k=100):
        topk = self.topk(k)

        with open(file_path, "w") as f:
            for node, score in topk:
                f.write(f"{node}\t{score:.12f}\n")


# ======================
# main
# ======================
if __name__ == "__main__":
    pr = PageRank(d=0.85, eps=1e-6, max_iter=100, block_size=10000)

    pr.load_graph("Data.txt")
    pr.run()

    pr.save_all("AllNodePageRank.txt")
    pr.save_topk("Res.txt", k=100)