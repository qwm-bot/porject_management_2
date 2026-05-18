import numpy as np

class PageRank:
    def __init__(self, d=0.85, eps=1e-6, max_iter=100):
        self.d = d
        self.eps = eps
        self.max_iter = max_iter
        self.N = 0
        self.M = None
        self.pr = None

    # 读取图 + 构建矩阵
    def load_graph(self, file_path):
        edges = []
        max_node = 0

        with open(file_path, "r") as f:
            for line in f:
                u, v = map(int, line.split())
                edges.append((u, v))
                max_node = max(max_node, u, v)

        self.N = max_node + 1

        # 初始化矩阵
        self.M = np.zeros((self.N, self.N))

        outdeg = [0] * self.N
        for u, v in edges:
            outdeg[u] += 1

        # 构建 M 
        # M[j][i] 表示 i -> j 的概率
        for u, v in edges:
            if outdeg[u] > 0:
                self.M[v][u] = 1.0 / outdeg[u]

        # dangling node
        for i in range(self.N):
            if outdeg[i] == 0:
                for j in range(self.N):
                    self.M[j][i] = 1.0 / self.N

    # 初始化
    def init_rank(self):
        self.pr = np.ones(self.N) / self.N

    # ======================
    # 单次迭代（矩阵乘法）
    # ======================
    def iterate(self):
        new_pr = self.d * np.dot(self.M, self.pr) + (1 - self.d) / self.N

        diff = np.sum(np.abs(new_pr - self.pr))

        self.pr = new_pr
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


