class PageRank:
    def __init__(self, d=0.85, eps=1e-6, max_iter=100):
        self.d = d
        self.eps = eps
        self.max_iter = max_iter

        self.N = 0
        self.adj = []
        self.outdeg = []

        self.pr = []
        self.new_pr = []

    # ======================
    # 读取图
    # ======================
    def load_graph(self, file_path):
        edges = []
        max_node = 0

        with open(file_path, "r") as f:
            for line in f:
                u, v = map(int, line.split())
                edges.append((u, v))
                max_node = max(max_node, u, v)

        self.N = max_node + 1

        self.adj = [[] for _ in range(self.N)]
        self.outdeg = [0] * self.N

        for u, v in edges:
            self.adj[u].append(v)
            self.outdeg[u] += 1

    # ======================
    # 初始化
    # ======================
    def init_rank(self):
        self.pr = [1.0 / self.N] * self.N
        self.new_pr = [0.0] * self.N

    # ======================
    # 单次迭代
    # ======================
    def iterate(self):
        base = (1 - self.d) / self.N
        self.new_pr = [base] * self.N   # teleport 项

        # -------- 1. 计算 dangling mass --------
        dangling_sum = 0.0
        for i in range(self.N):
            if self.outdeg[i] == 0:
                dangling_sum += self.pr[i]

        dangling_share = self.d * dangling_sum / self.N

        # 先加 dangling teleport 贡献
        for i in range(self.N):
            self.new_pr[i] += dangling_share

        # -------- 2. 正常链接传播 --------
        for i in range(self.N):
            if self.outdeg[i] == 0:
                continue

            share = self.d * self.pr[i] / self.outdeg[i]
            for j in self.adj[i]:
                self.new_pr[j] += share

        # -------- 3. 收敛判断 --------
        diff = 0.0
        for i in range(self.N):
            diff += abs(self.new_pr[i] - self.pr[i])

        self.pr = self.new_pr[:]
        return diff

    # ======================
    # run
    # ======================
    def run(self):
        self.init_rank()

        for it in range(self.max_iter):
            diff = self.iterate()
            print(f"iter {it}, diff = {diff:.10f}")

            if diff < self.eps:
                break

    # ======================
    # TopK
    # ======================
    def topk(self, k=100):
        result = list(enumerate(self.pr))
        result.sort(key=lambda x: (-x[1], x[0]))
        return result[:k]

    # ======================
    # 输出全部
    # ======================
    def save_all(self, file_path):
        with open(file_path, "w") as f:
            for i in range(self.N):
                f.write(f"{i}\t{self.pr[i]:.12f}\n")

    # ======================
    # 输出 TopK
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
    pr = PageRank(d=0.85, eps=1e-6, max_iter=100)

    pr.load_graph("Data.txt")
    pr.run()

    pr.save_all("AllNodePageRank.txt")
    pr.save_topk("Res.txt", k=100)