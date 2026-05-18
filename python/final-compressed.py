# ==========================================
# Graph Compression: gap encoding + VarInt
# ==========================================

def encode_varint(value):
    """将整数编码为变长整数（1-4 字节）。"""
    result = bytearray()
    while value > 0x7f:
        result.append((value & 0x7f) | 0x80)
        value >>= 7
    result.append(value & 0x7f)
    return bytes(result)

def decode_varint(data, pos):
    """从字节流解码变长整数，返回 (value, new_pos)。"""
    value = 0
    shift = 0
    while pos < len(data):
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7f) << shift
        if byte < 0x80:
            break
        shift += 7
    return value, pos

def compress_neighbors(neighbors):
    """
    压缩邻接表：使用 gap encoding + varint。
    输入：[100, 103, 105, 200]
    过程：gap -> [100, 3, 2, 95]
    输出：varint 编码的字节流
    """
    result = bytearray()
    prev = 0
    for v in neighbors:
        gap = v - prev
        result.extend(encode_varint(gap))
        prev = v
    return bytes(result)

def decompress_neighbors(data):
    """解压缩邻接表。"""
    neighbors = []
    pos = 0
    prev = 0
    while pos < len(data):
        gap, pos = decode_varint(data, pos)
        v = prev + gap
        neighbors.append(v)
        prev = v
    return neighbors

class PageRank:
    def __init__(self, d=0.85, eps=1e-6, max_iter=100, block_size=10000):
        self.d = d
        self.eps = eps
        self.max_iter = max_iter
        self.block_size = block_size

        self.N = 0
        # 压缩出边存储：
        # out_offsets[u] 到 out_offsets[u+1] 是 u 的压缩邻接表数据
        self.out_offsets = None
        self.out_data = None  # 压缩后的字节流

        # 出度
        self.outdeg = None

        self.pr = []

    # ======================
    # 读取图（压缩存储）
    # ======================
    def load_graph(self, file_path):
        """读取边列表文件，构建压缩出边 CSR。"""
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

        # -------- Pass 2: 统计出度 --------
        outdeg = array("I", [0]) * N

        with open(file_path, "r", buffering=1024 * 1024) as f:
            for line in f:
                if not line.strip():
                    continue
                u_str, v_str = line.split()
                u = int(u_str)
                v = int(v_str)
                outdeg[u] += 1

        # -------- Pass 3: 按源点顺序读取并压缩（处理所有源点） --------
        # 读取所有边并排序
        edges = []
        with open(file_path, "r", buffering=1024 * 1024) as f:
            for line in f:
                if not line.strip():
                    continue
                u_str, v_str = line.split()
                u = int(u_str)
                v = int(v_str)
                edges.append((u, v))

        edges.sort()

        # 按源点分组压缩，为每个源点设置 offsets（包括无出边的节点）
        out_data = bytearray()
        out_offsets = array("I", [0]) * (N + 1)
        
        original_size = 0
        edge_idx = 0
        
        for src in range(N):
            out_offsets[src] = len(out_data)
            
            neighbors = []
            # 收集该源点的所有邻接表
            while edge_idx < len(edges) and edges[edge_idx][0] == src:
                neighbors.append(edges[edge_idx][1])
                edge_idx += 1
            
            # 如果有出边，压缩并记录
            if neighbors:
                compressed = compress_neighbors(neighbors)
                out_data.extend(compressed)
                original_size += len(neighbors) * 4
        
        out_offsets[N] = len(out_data)

        self.outdeg = outdeg
        self.out_offsets = out_offsets
        self.out_data = bytes(out_data)

        compressed_size = len(self.out_data)
        print(f"Compression ratio: {original_size / compressed_size:.2f}x "
              f"({original_size} -> {compressed_size} bytes)")

    # ======================
    # 初始化
    # ======================
    def init_rank(self):
        from array import array

        init = 1.0 / self.N
        self.pr = array("f", [init]) * self.N

    # ======================
    # Block + Sparse PageRank（压缩版）
    # ======================
    def iterate_block(self):
        from array import array

        N = self.N
        d = self.d
        pr = self.pr
        outdeg = self.outdeg
        out_offsets = self.out_offsets
        out_data = self.out_data
        block_size = self.block_size

        # ---------- dangling 处理 ----------
        dangling_sum = 0.0
        for i in range(N):
            if outdeg[i] == 0:
                dangling_sum += pr[i]

        base = (1.0 - d) / N
        dangling_share = d * dangling_sum / N
        base_term = base + dangling_share

        # new_pr 初始化
        new_pr = array("f", [base_term]) * N

        # ---------- Block 分块计算（解压缩遍历） ----------
        for start in range(0, N, block_size):
            end = start + block_size
            if end > N:
                end = N

            for i in range(start, end):
                if outdeg[i] == 0:
                    continue

                # 解压缩该节点的邻接表
                data_start = out_offsets[i]
                data_end = out_offsets[i + 1]
                compressed_data = out_data[data_start:data_end]
                neighbors = decompress_neighbors(compressed_data)

                share = d * pr[i] / outdeg[i]
                for j in neighbors:
                    new_pr[j] += share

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

        heap = []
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
