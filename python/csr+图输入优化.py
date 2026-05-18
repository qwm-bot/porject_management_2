import heapq
from array import array


class SparsePageRank:
    def __init__(
        self,
        d=0.85,
        eps=1e-6,
        max_iter=100
    ):
        self.d = d
        self.eps = eps
        self.max_iter = max_iter

        self.N = 0

        # CSR 稀疏矩阵
        self.row_ptr = None
        self.col_idx = None
        self.outdeg = None

        self.dangling = None

        self.pr = None

    # =====================================
    # 加载图并构建 CSR
    # 优化版本
    # =====================================
    def load_graph(self, file_path):

        # ---------------------------------
        # 第一遍：
        # 找到最大节点 ID
        # ---------------------------------
        max_node = -1

        with open(
            file_path,
            "r",
            buffering=1024 * 1024
        ) as f:

            for line in f:

                line = line.strip()

                if not line:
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

        # ---------------------------------
        # 计算出度
        # ---------------------------------
        self.outdeg = array(
            "I",
            [0]
        ) * N

        edge_count = 0

        with open(
            file_path,
            "r",
            buffering=1024 * 1024
        ) as f:

            for line in f:

                line = line.strip()

                if not line:
                    continue

                u_str, v_str = line.split()

                u = int(u_str)

                self.outdeg[u] += 1

                edge_count += 1

        # ---------------------------------
        # 构建 CSR row_ptr
        # ---------------------------------
        self.row_ptr = array(
            "Q",
            [0]
        ) * (N + 1)

        running = 0

        for i in range(N):

            self.row_ptr[i] = running

            running += self.outdeg[i]

        self.row_ptr[N] = running

        # ---------------------------------
        # 构建 CSR col_idx
        # ---------------------------------
        self.col_idx = array(
            "I",
            [0]
        ) * edge_count

        cur = array("Q", self.row_ptr)

        with open(
            file_path,
            "r",
            buffering=1024 * 1024
        ) as f:

            for line in f:

                line = line.strip()

                if not line:
                    continue

                u_str, v_str = line.split()

                u = int(u_str)
                v = int(v_str)

                pos = cur[u]

                self.col_idx[pos] = v

                cur[u] = pos + 1

        # ---------------------------------
        # 悬空节点
        # ---------------------------------
        self.dangling = array("I")

        for i in range(N):

            if self.outdeg[i] == 0:
                self.dangling.append(i)

    # =====================================
    # 初始化 PageRank
    # =====================================
    def init_rank(self):

        init = 1.0 / self.N

        self.pr = array(
            "d",
            [init]
        ) * self.N

    # =====================================
    # 一次幂迭代
    # =====================================
    def iterate(self):

        N = self.N
        d = self.d

        pr = self.pr

        row_ptr = self.row_ptr
        col_idx = self.col_idx
        outdeg = self.outdeg

        # ---------------------------------
        # 悬空质量
        # ---------------------------------
        dangling_sum = 0.0

        for node in self.dangling:
            dangling_sum += pr[node]

        base = (1.0 - d) / N

        dangling_share = (
            d * dangling_sum / N
        )

        base_term = (
            base + dangling_share
        )

        # ---------------------------------
        # 初始化 new_pr
        # ---------------------------------
        new_pr = array(
            "d",
            [base_term]
        ) * N

        # ---------------------------------
        # 稀疏矩阵乘法
        # ---------------------------------
        for u in range(N):

            deg = outdeg[u]

            if deg == 0:
                continue

            share = (
                d * pr[u] / deg
            )

            start = row_ptr[u]
            end = row_ptr[u + 1]

            for idx in range(start, end):

                v = col_idx[idx]

                new_pr[v] += share

        # ---------------------------------
        # 收敛检查
        # ---------------------------------
        diff = 0.0

        for i in range(N):

            diff += abs(
                new_pr[i] - pr[i]
            )

        self.pr = new_pr

        return diff

    # =====================================
    # 运行 PageRank
    # =====================================
    def run(self):

        self.init_rank()

        for it in range(self.max_iter):

            diff = self.iterate()

            print(
                f"iter {it}, "
                f"diff = {diff:.12f}"
            )

            if diff < self.eps:

                print("converged")

                break

    # =====================================
    # 前 K 个
    # =====================================
    def topk(self, k=100):

        if k <= 0:
            return []

        heap = []

        for node, score in enumerate(self.pr):

            item = (score, -node)

            if len(heap) < k:

                heapq.heappush(
                    heap,
                    item
                )

            else:

                if item > heap[0]:

                    heapq.heapreplace(
                        heap,
                        item
                    )

        heap.sort(
            key=lambda x: (-x[0], -x[1])
        )

        return [
            (-neg_node, score)
            for score, neg_node in heap
        ]

    # =====================================
    # 保存所有节点
    # =====================================
    def save_all(self, file_path):

        with open(file_path, "w") as f:

            for node, score in enumerate(self.pr):

                f.write(
                    f"{node}\t"
                    f"{score:.12f}\n"
                )

    # =====================================
    # 保存前 K 个
    # =====================================
    def save_topk(
        self,
        file_path,
        k=100
    ):

        top_nodes = self.topk(k)

        with open(file_path, "w") as f:

            for node, score in top_nodes:

                f.write(
                    f"{node}\t"
                    f"{score:.12f}\n"
                )


# =====================================
# 主函数
# =====================================
if __name__ == "__main__":

    pr = SparsePageRank(
        d=0.85,
        eps=1e-6,
        max_iter=100
    )

    pr.load_graph("Data.txt")

    print("graph loaded")
    

    pr.run()

    pr.save_all("AllNodePageRank.txt")

    pr.save_topk("Res.txt", k=100)

    print("finished")