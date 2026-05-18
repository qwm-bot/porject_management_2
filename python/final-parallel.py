import heapq
import os
from array import array
from multiprocessing import Pool


_STRIPES = None
_OUTDEG = None
_BLOCK_SIZE = None
_N = None


def _init_worker(stripes, outdeg, block_size, n):
    global _STRIPES, _OUTDEG, _BLOCK_SIZE, _N
    _STRIPES = stripes
    _OUTDEG = outdeg
    _BLOCK_SIZE = block_size
    _N = n


def _block_worker(args):
    block_id, pr, d = args

    block_start = block_id * _BLOCK_SIZE
    block_end = min(block_start + _BLOCK_SIZE, _N)
    block_scores = array("d", [0.0]) * (block_end - block_start)

    stripe = _STRIPES[block_id]

    for u, v in stripe:
        deg = _OUTDEG[u]
        if deg == 0:
            continue

        share = d * pr[u] / deg
        block_scores[v - block_start] += share

    return block_id, block_scores


class BlockStripePageRank:
    def __init__(
        self,
        d=0.85,
        eps=1e-6,
        max_iter=100,
        block_size=1000,
        num_workers=4
    ):
        self.d = d
        self.eps = eps
        self.max_iter = max_iter
        self.block_size = block_size
        self.num_workers = num_workers

        self.N = 0

        # CSR (compact storage using array)
        self.row_ptr = None
        self.col_idx = None
        self.outdeg = None

        # Block-Stripe
        self.num_blocks = 0
        self.stripes = []

        self.dangling = []
        self.pr = None
        self.pool = None

    # =====================================
    # Load Graph + Build CSR (optimized)
    # =====================================
    def load_graph(self, file_path):
        # ---------- Pass 1: find max node id ----------
        max_node = -1
        with open(file_path, "r", buffering=1024 * 1024) as f:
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

        # ---------- Pass 2: count out-degree and number of edges ----------
        self.outdeg = array("I", [0]) * N
        edge_count = 0
        with open(file_path, "r", buffering=1024 * 1024) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                u_str, v_str = line.split()
                u = int(u_str)
                self.outdeg[u] += 1
                edge_count += 1

        # ---------- Build row_ptr (prefix sum) ----------
        ptr_type = "I" if edge_count <= 0xFFFFFFFF else "Q"
        self.row_ptr = array(ptr_type, [0]) * (N + 1)
        running = 0
        for i in range(N):
            self.row_ptr[i] = running
            running += self.outdeg[i]
        self.row_ptr[N] = running

        # ---------- Pass 3: fill col_idx ----------
        self.col_idx = array("I", [0]) * edge_count
        cur = array(ptr_type, self.row_ptr)
        with open(file_path, "r", buffering=1024 * 1024) as f:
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

        # ---------- Dangling nodes ----------
        self.dangling = []
        for i in range(N):
            if self.outdeg[i] == 0:
                self.dangling.append(i)

        # =====================================
        # Build Block Stripes (based on CSR)
        # =====================================
        self.num_blocks = (self.N + self.block_size - 1) // self.block_size
        self.stripes = [[] for _ in range(self.num_blocks)]

        for u in range(self.N):
            start = self.row_ptr[u]
            end = self.row_ptr[u + 1]
            for idx in range(start, end):
                v = self.col_idx[idx]
                block_id = v // self.block_size
                self.stripes[block_id].append((u, v))

    # =====================================
    # init pagerank
    # =====================================
    def init_rank(self):
        init = 1.0 / self.N
        self.pr = array("d", [init]) * self.N

    # =====================================
    # pool lifecycle
    # =====================================
    def ensure_pool(self):
        if self.pool is not None:
            return

        workers = min(self.num_workers, os.cpu_count() or 1)
        self.pool = Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(self.stripes, self.outdeg, self.block_size, self.N)
        )

    # =====================================
    # Block-Stripe Parallel Iteration
    # =====================================
    def iterate(self):
        base = (1.0 - self.d) / self.N

        dangling_sum = 0.0
        for node in self.dangling:
            dangling_sum += self.pr[node]
        dangling_share = self.d * dangling_sum / self.N

        base_term = base + dangling_share
        new_pr = array("d", [base_term]) * self.N

        self.ensure_pool()
        tasks = [
            (block_id, self.pr, self.d)
            for block_id in range(self.num_blocks)
        ]

        for block_id, block_scores in self.pool.map(_block_worker, tasks):
            block_start = block_id * self.block_size
            for offset, score in enumerate(block_scores):
                new_pr[block_start + offset] += score

        diff = 0.0
        for i in range(self.N):
            diff += abs(new_pr[i] - self.pr[i])

        self.pr = new_pr
        return diff

    # =====================================
    # run
    # =====================================
    def run(self):
        self.init_rank()
        try:
            for it in range(self.max_iter):
                diff = self.iterate()
                print(f"iter {it}, diff = {diff:.12f}")
                if diff < self.eps:
                    print("converged")
                    break
        finally:
            if self.pool is not None:
                self.pool.close()
                self.pool.join()
                self.pool = None

    # =====================================
    # topk
    # =====================================
    def topk(self, k=100):
        if k <= 0:
            return []
        heap = []
        for node, score in enumerate(self.pr):
            item = (score, -node)
            if len(heap) < k:
                heapq.heappush(heap, item)
            else:
                if item > heap[0]:
                    heapq.heapreplace(heap, item)
        heap.sort(key=lambda x: (-x[0], -x[1]))
        return [(-neg_node, score) for score, neg_node in heap]

    # =====================================
    # save all
    # =====================================
    def save_all(self, file_path):
        with open(file_path, "w") as f:
            for node, score in enumerate(self.pr):
                f.write(f"{node}\t{score:.12f}\n")

    # =====================================
    # save topk
    # =====================================
    def save_topk(self, file_path, k=100):
        top_nodes = self.topk(k)
        with open(file_path, "w") as f:
            for node, score in top_nodes:
                f.write(f"{node}\t{score:.12f}\n")


# =====================================
# main
# =====================================
if __name__ == "__main__":
    pr = BlockStripePageRank(
        d=0.85,
        eps=1e-6,
        max_iter=100,
        block_size=1000,
        num_workers=4
    )
    pr.load_graph("Data.txt")
    print("graph loaded")
    print("nodes =", pr.N)
    print("edges =", len(pr.col_idx))
    print("blocks =", pr.num_blocks)
    print("num_workers =", pr.num_workers)
    pr.run()
    pr.save_all("AllNodePageRank.txt")
    pr.save_topk("Res.txt", k=100)
    print("finished")
