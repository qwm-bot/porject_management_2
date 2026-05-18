class SparsePageRank:
    def __init__(self, d=0.85, eps=1e-6, max_iter=100):
        self.d = d
        self.eps = eps
        self.max_iter = max_iter

        self.N = 0

        # CSR sparse matrix
        self.row_ptr = []
        self.col_idx = []
        self.outdeg = []

        self.dangling = []

        self.pr = []

    # =====================================
    # Load graph and build CSR
    # =====================================
    def load_graph(self, file_path):

        edges = []
        max_node = 0

        with open(file_path, "r") as f:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                u, v = map(int, line.split())

                edges.append((u, v))

                if u > max_node:
                    max_node = u

                if v > max_node:
                    max_node = v

        self.N = max_node + 1

        # ---------------------------------
        # out degree
        # ---------------------------------
        self.outdeg = [0] * self.N

        for u, v in edges:
            self.outdeg[u] += 1

        # ---------------------------------
        # build CSR row_ptr
        # ---------------------------------
        self.row_ptr = [0] * (self.N + 1)

        for i in range(self.N):
            self.row_ptr[i + 1] = (
                self.row_ptr[i] + self.outdeg[i]
            )

        # ---------------------------------
        # build CSR col_idx
        # ---------------------------------
        self.col_idx = [0] * len(edges)

        cur = self.row_ptr[:]

        for u, v in edges:
            self.col_idx[cur[u]] = v
            cur[u] += 1

        # ---------------------------------
        # dangling nodes
        # ---------------------------------
        self.dangling = []

        for i in range(self.N):
            if self.outdeg[i] == 0:
                self.dangling.append(i)

    # =====================================
    # init pagerank
    # =====================================
    def init_rank(self):

        self.pr = [1.0 / self.N] * self.N

    # =====================================
    # One power iteration
    # =====================================
    def iterate(self):

        base = (1.0 - self.d) / self.N

        # teleport initialization
        new_pr = [base] * self.N

        # ---------------------------------
        # dangling mass
        # ---------------------------------
        dangling_sum = 0.0

        for node in self.dangling:
            dangling_sum += self.pr[node]

        dangling_share = (
            self.d * dangling_sum / self.N
        )

        if dangling_share > 0.0:
            for i in range(self.N):
                new_pr[i] += dangling_share

        # ---------------------------------
        # sparse matrix multiplication
        # ---------------------------------
        for u in range(self.N):

            deg = self.outdeg[u]

            if deg == 0:
                continue

            share = self.d * self.pr[u] / deg

            start = self.row_ptr[u]
            end = self.row_ptr[u + 1]

            for idx in range(start, end):
                v = self.col_idx[idx]
                new_pr[v] += share

        # ---------------------------------
        # convergence check
        # ---------------------------------
        diff = 0.0

        for i in range(self.N):
            diff += abs(new_pr[i] - self.pr[i])

        self.pr = new_pr

        return diff

    # =====================================
    # Run PageRank
    # =====================================
    def run(self):

        self.init_rank()

        for it in range(self.max_iter):

            diff = self.iterate()

            print(f"iter {it}, diff = {diff:.12f}")

            if diff < self.eps:
                print("converged")
                break

    # =====================================
    # TopK
    # =====================================
    def topk(self, k=100):

        result = list(enumerate(self.pr))

        result.sort(
            key=lambda x: (-x[1], x[0])
        )

        return result[:k]

    # =====================================
    # Save all nodes
    # =====================================
    def save_all(self, file_path):

        with open(file_path, "w") as f:

            for node, score in enumerate(self.pr):

                f.write(
                    f"{node}\t{score:.12f}\n"
                )

    # =====================================
    # Save topk
    # =====================================
    def save_topk(self, file_path, k=100):

        top_nodes = self.topk(k)

        with open(file_path, "w") as f:

            for node, score in top_nodes:

                f.write(
                    f"{node}\t{score:.12f}\n"
                )


# =====================================
# main
# =====================================
if __name__ == "__main__":

    pr = SparsePageRank(
        d=0.85,
        eps=1e-6,
        max_iter=100
    )

    pr.load_graph("Data.txt")

    print("graph loaded")
    print("nodes =", pr.N)
    print("edges =", len(pr.col_idx))

    pr.run()

    pr.save_all("AllNodePageRank.txt")

    pr.save_topk("Res.txt", k=100)

    print("finished")