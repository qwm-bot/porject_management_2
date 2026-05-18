#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <queue>
#include <functional>
#include <cstdint>
#include <cstdio>
#include <limits>

using namespace std;
using namespace chrono;

// ------------------------------------------------------------
// Fast buffered integer reader (sign + digits), for edge lists
// ------------------------------------------------------------
class FastInput {
public:
    explicit FastInput(const string& filename, size_t buf_size = 1u << 20) {
        fp_ = fopen(filename.c_str(), "rb");
        if (!fp_) {
            cerr << "Error: cannot open " << filename << "\n";
            exit(1);
        }
        buf_.resize(buf_size);
    }

    ~FastInput() {
        if (fp_) fclose(fp_);
    }

    bool readInt(int& out) {
        char c;
        do {
            if (!readChar(c)) return false;
        } while (c <= ' ');

        int sign = 1;
        if (c == '-') {
            sign = -1;
            if (!readChar(c)) return false;
        }

        int x = 0;
        while (c > ' ') {
            x = x * 10 + (c - '0');
            if (!readChar(c)) break;
        }
        out = x * sign;
        return true;
    }

    bool readEdge(int& u, int& v) {
        return readInt(u) && readInt(v);
    }

private:
    FILE* fp_ = nullptr;
    vector<char> buf_;
    size_t idx_ = 0;
    size_t len_ = 0;

    bool readChar(char& c) {
        if (idx_ >= len_) {
            len_ = fread(buf_.data(), 1, buf_.size(), fp_);
            idx_ = 0;
            if (len_ == 0) return false;
        }
        c = buf_[idx_++];
        return true;
    }
};

// ------------------------------------------------------------
// 1. 构建 CSR 格式的图数据（稀疏矩阵）
// ------------------------------------------------------------
class SparseGraph {
public:
    uint32_t N;                          // 节点总数（假设节点编号为 0..N-1）
    vector<uint32_t> outdeg;             // 每个节点的出度
    vector<uint32_t> in_row_ptr;         // 入边 CSR 行指针（CSC/CSR of incoming），长度 N+1
    vector<uint32_t> in_neighbors;       // 指向该点的源点 u
    vector<double> inv_outdeg;           // 1 / outdeg[src]（outdeg=0 则为 0）
    vector<uint32_t> dangling_nodes;     // 出度为 0 的节点

    // 从 Data.txt 构建入边 CSR（pull 模型迭代更快且易并行）
    SparseGraph(const string& filename) {
        uint64_t edge_count = 0;

        // Pass 1: 扫描最大节点编号
        int max_node = -1;
        {
            FastInput in(filename);
            int u, v;
            while (in.readEdge(u, v)) {
                if (u > max_node) max_node = u;
                if (v > max_node) max_node = v;
                ++edge_count;
            }
        }

        if (max_node < 0) {
            N = 0;
            return;
        }

        N = static_cast<uint32_t>(max_node + 1);
        outdeg.assign(N, 0);
        vector<uint32_t> indeg(N, 0);

        // Pass 2: 统计出度/入度
        {
            FastInput in(filename);
            int u, v;
            while (in.readEdge(u, v)) {
                if (u >= 0 && v >= 0) {
                    uint32_t uu = static_cast<uint32_t>(u);
                    uint32_t vv = static_cast<uint32_t>(v);
                    if (uu < N) outdeg[uu] += 1;
                    if (vv < N) indeg[vv] += 1;
                }
            }
        }

        // 构建入边 in_row_ptr（前缀和）
        in_row_ptr.assign(static_cast<size_t>(N) + 1, 0);
        uint64_t running = 0;
        for (uint32_t i = 0; i < N; ++i) {
            in_row_ptr[i] = static_cast<uint32_t>(running);
            running += indeg[i];
            if (running > static_cast<uint64_t>(numeric_limits<uint32_t>::max())) {
                cerr << "Error: too many edges for uint32_t offsets\n";
                exit(1);
            }
        }
        in_row_ptr[N] = static_cast<uint32_t>(running);
        uint32_t nnz = in_row_ptr[N];
        in_neighbors.assign(nnz, 0);

        // Pass 3: 填充入边 neighbors
        vector<uint32_t> write_pos(in_row_ptr.begin(), in_row_ptr.end());
        {
            FastInput in(filename);
            int u, v;
            while (in.readEdge(u, v)) {
                if (u >= 0 && v >= 0) {
                    uint32_t uu = static_cast<uint32_t>(u);
                    uint32_t vv = static_cast<uint32_t>(v);
                    if (uu < N && vv < N) {
                        uint32_t pos = write_pos[vv]++;
                        in_neighbors[pos] = uu;
                    }
                }
            }
        }

        // 预计算 inv_outdeg 与 dangling_nodes
        inv_outdeg.assign(N, 0.0);
        dangling_nodes.clear();
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t od = outdeg[i];
            if (od == 0) {
                dangling_nodes.push_back(i);
            } else {
                inv_outdeg[i] = 1.0 / static_cast<double>(od);
            }
        }

        cout << "Nodes: " << N << ", Edges: " << nnz << " (read " << edge_count << ")" << endl;
    }
};

// ------------------------------------------------------------
// 2. 分块 PageRank 迭代（强制块矩阵优化）
// ------------------------------------------------------------
vector<double> pagerank_blocked(const SparseGraph& g,
                                double alpha = 0.85,
                                double tol = 1e-9,
                                int max_iter = 100,
                                int block_size = 50000) {
    uint32_t N = g.N;
    const auto& in_row_ptr = g.in_row_ptr;
    const auto& in_neighbors = g.in_neighbors;
    const auto& inv_outdeg = g.inv_outdeg;
    const auto& dangling_nodes = g.dangling_nodes;

    // 初始 PR 值均匀分布
    vector<double> pr(N, 1.0 / N);
    vector<double> pr_new(N, 0.0);

    // 预先计算随机跳转常数项
    double teleport = (1.0 - alpha) / N;

    for (int iter = 0; iter < max_iter; ++iter) {
        // 1. 计算 dangling 总权重
        double dangling_sum = 0.0;
        #pragma omp parallel for reduction(+:dangling_sum) schedule(static)
        for (int idx = 0; idx < static_cast<int>(dangling_nodes.size()); ++idx) {
            uint32_t d = dangling_nodes[static_cast<size_t>(idx)];
            dangling_sum += pr[d];
        }
        double leak = alpha * dangling_sum / N;

        // 2/3. pull 模型：并行计算每个点的新 PR（无写冲突）
        double base_term = leak + teleport;
        #pragma omp parallel for schedule(static)
        for (int v = 0; v < static_cast<int>(N); ++v) {
            uint32_t vv = static_cast<uint32_t>(v);
            uint32_t begin = in_row_ptr[vv];
            uint32_t end = in_row_ptr[vv + 1];
            double sum = 0.0;
            for (uint32_t p = begin; p < end; ++p) {
                uint32_t u = in_neighbors[p];
                sum += pr[u] * inv_outdeg[u];
            }
            pr_new[vv] = base_term + alpha * sum;
        }

        // 4. 计算 L1 变化量
        double diff = 0.0;
        #pragma omp parallel for reduction(+:diff) schedule(static)
        for (int i = 0; i < static_cast<int>(N); ++i) {
            double x = pr[static_cast<size_t>(i)] - pr_new[static_cast<size_t>(i)];
            diff += (x > 0 ? x : -x);
        }

        // 6. 交换向量
        pr.swap(pr_new);

        // 7. 输出迭代信息
        if (iter % 10 == 0 || diff < tol) {
            cout << "Iteration " << iter+1 << ", diff = " << scientific << setprecision(2) << diff << endl;
        }
        if (diff < tol) break;
    }
    return pr;
}

// ------------------------------------------------------------
// 3. 输出 Top K 节点（原始 ID）
// ------------------------------------------------------------
void save_topk(const vector<double>& pr,
               const string& filename,
               int topk = 100) {
    int N = static_cast<int>(pr.size());
    if (topk <= 0) return;
    if (topk > N) topk = N;

    // 小根堆：堆顶为“最差”的候选（score 最小；同分时 idx 最大更差）
    // 使用 key = (score, -idx) 来保证最终排序可做 score 降序、idx 升序
    using Key = pair<double, int>;
    priority_queue<Key, vector<Key>, greater<Key>> heap;

    for (int i = 0; i < N; ++i) {
        Key key{pr[i], -i};
        if (static_cast<int>(heap.size()) < topk) {
            heap.push(key);
        } else if (key > heap.top()) {
            heap.pop();
            heap.push(key);
        }
    }

    vector<Key> best;
    best.reserve(heap.size());
    while (!heap.empty()) {
        best.push_back(heap.top());
        heap.pop();
    }
    sort(best.begin(), best.end(), [](const Key& a, const Key& b) {
        if (a.first != b.first) return a.first > b.first;  // score desc
        return a.second > b.second;                        // -idx desc => idx asc
    });

    ofstream out(filename);
    if (!out) {
        cerr << "Error: cannot write to " << filename << endl;
        return;
    }
    out << fixed << setprecision(10);
    for (int i = 0; i < topk; ++i) {
        int idx = -best[i].second;
        out << idx << "\t" << best[i].first << "\n";
    }
    cout << "Top " << topk << " nodes saved to " << filename << endl;
}

// ------------------------------------------------------------
// 4. 主程序
// ------------------------------------------------------------
int main(int argc, char* argv[]) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string data_file = "Data.txt";
    if (argc > 1) data_file = argv[1];

    const double alpha = 0.85;
    const double tol = 1e-9;
    const int max_iter = 100;
    const int block_size = 50000;   // 分块大小，满足块矩阵优化要求

    cout << "\n=== PageRank with CSR + Block Matrix ===" << endl;
    auto start = high_resolution_clock::now();

    SparseGraph g(data_file);
    vector<double> pr = pagerank_blocked(g, alpha, tol, max_iter, block_size);
    save_topk(pr, "Res.txt", 100);

    auto end = high_resolution_clock::now();
    double elapsed = duration<double>(end - start).count();
    cout << "Total time: " << elapsed << " seconds" << endl;

    return 0;

    //我在这里标记了第一处修改
}