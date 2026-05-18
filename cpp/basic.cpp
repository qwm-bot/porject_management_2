#include <iostream>
#include <vector>
#include <fstream>
#include <iomanip>
#include <algorithm>
using namespace std;
//我在这里标记了第二次修改
class PageRank {
private:
    double d;
    double eps;
    int max_iter;

    int N;
    vector<vector<int>> adj;
    vector<int> outdeg;

    vector<double> pr;
    vector<double> new_pr;

public:
    PageRank(double d = 0.85, double eps = 1e-6, int max_iter = 100)
        : d(d), eps(eps), max_iter(max_iter), N(0) {}

    // ======================
    // 读取图
    // ======================
    void load_graph(const string& file_path) {
        vector<pair<int, int>> edges;
        int u, v;
        int max_node = 0;

        ifstream fin(file_path);
        if (!fin) {
            cerr << "Cannot open file\n";
            exit(1);
        }

        while (fin >> u >> v) {
            edges.push_back({u, v});
            if (u > max_node) max_node = u;
            if (v > max_node) max_node = v;
        }

        N = max_node + 1;

        adj.assign(N, vector<int>());
        outdeg.assign(N, 0);

        for (auto &e : edges) {
            adj[e.first].push_back(e.second);
            outdeg[e.first]++;
        }
    }

    // ======================
    // 初始化
    // ======================
    void init_rank() {
        pr.assign(N, 1.0 / N);
        new_pr.assign(N, 0.0);
    }

    // ======================
    // 单次迭代（核心）
    // ======================
    double iterate() {
        double base = (1.0 - d) / N;

        // teleport 初始化
        for (int i = 0; i < N; i++) {
            new_pr[i] = base;
        }

        // dangling node 处理
        double dangling_sum = 0.0;
        for (int i = 0; i < N; i++) {
            if (outdeg[i] == 0) {
                dangling_sum += pr[i];
            }
        }

        double dangling_share = d * dangling_sum / N;

        for (int i = 0; i < N; i++) {
            new_pr[i] += dangling_share;
        }

        // 正常 link 传播
        for (int i = 0; i < N; i++) {
            if (outdeg[i] == 0) continue;

            double share = d * pr[i] / outdeg[i];

            for (int j : adj[i]) {
                new_pr[j] += share;
            }
        }

        // 收敛判断（不用 cmath）
        double diff = 0.0;
        for (int i = 0; i < N; i++) {
            double x = new_pr[i] - pr[i];
            diff += (x > 0 ? x : -x);
        }

        pr = new_pr;
        return diff;
    }

    // ======================
    // 运行
    // ======================
    void run() {
        init_rank();

        for (int it = 0; it < max_iter; it++) {
            double diff = iterate();

            cout << "iter " << it << ", diff = "
                 << fixed << setprecision(10)
                 << diff << endl;

            if (diff < eps) break;
        }
    }

    // ======================
    // 输出全部
    // ======================
    void save_all(const string& file_path) {
        ofstream fout(file_path);
        fout << fixed << setprecision(12);

        for (int i = 0; i < N; i++) {
            fout << i << "\t" << pr[i] << "\n";
        }
    }

    // ======================
    // TopK
    // ======================
    vector<pair<int, double>> topk(int k) {
        vector<pair<int, double>> res;

        for (int i = 0; i < N; i++) {
            res.push_back({i, pr[i]});
        }

        sort(res.begin(), res.end(),
             [](const pair<int, double>& a, const pair<int, double>& b) {
                 if (a.second != b.second)
                     return a.second > b.second;
                 return a.first < b.first;
             });

        if (k > N) k = N;
        res.resize(k);
        return res;
    }

    // ======================
    // 输出 TopK
    // ======================
    void save_topk(const string& file_path, int k) {
        auto res = topk(k);

        ofstream fout(file_path);
        fout << fixed << setprecision(12);

        for (auto &p : res) {
            fout << p.first << "\t" << p.second << "\n";
        }
    }
};

// ======================
// main
// ======================
int main() {
    PageRank pr(0.85, 1e-6, 100);

    pr.load_graph("Data.txt");
    pr.run();

    pr.save_all("AllNodePageRank.txt");
    pr.save_topk("Res.txt", 100);

    return 0;
}