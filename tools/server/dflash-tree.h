// Greedy speculative verification. The lattice is produced by DFlash2.
// Candidate probabilities choose which prefixes to verify. The target model
// always selects the next token on the accepted path.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <vector>

namespace dflash_tree {

// One bit per sequence (leaf), irrespective of the number of query rows.
constexpr int max_rows = 64;
constexpr int max_leaves = 32;

// Every leaf can add at most block-1 rows beyond the shared anchor.
// Sharing longer prefixes can only reduce this upper bound.
constexpr int row_bound(int block, int leaves) {
    return 1 + (block - 1) * leaves;
}

struct node {
    int id;
    int parent;
    int depth;
    int candidate;
    int rank;
    double score;
    uint32_t mask = 0;
};

struct alternative {
    node value;
    bool operator<(const alternative & other) const {
        if (value.score != other.value.score) return value.score < other.value.score;
        if (value.parent != other.value.parent) return value.parent > other.value.parent;
        return value.candidate > other.value.candidate;
    }
};

struct plan {
    std::vector<node> rows;
    int leaves = 0;

    // The sequence IDs for a prefix are the union of the IDs of its
    // descendants. Each query sees exactly its own path in a unified KV cache.
    void assign() {
        if (rows.empty() || rows.size() > max_rows || rows.front().parent != -1 || rows.front().depth != 0) {
            throw std::invalid_argument("invalid verification tree");
        }
        // Reassigning after a budget change must not retain obsolete leaf bits.
        for (auto & row : rows) {
            row.mask = 0;
        }
        leaves = 0;
        for (int i = int(rows.size()) - 1; i >= 0; --i) {
            node & v = rows[i];
            if (!v.mask) {
                if (leaves >= max_leaves) throw std::invalid_argument("too many verification leaves");
                v.mask = 1u << leaves++;
            }
            if (i > 0) {
                if (v.parent < 0 || v.parent >= i || v.depth < 1 || v.depth > i || rows[v.parent].depth != v.depth - 1) {
                    throw std::invalid_argument("invalid verification parent");
                }
                rows[v.parent].mask |= v.mask;
            }
        }
    }

    int child(int parent, int token) const {
        for (int i = parent + 1; i < int(rows.size()); ++i) {
            if (rows[i].parent == parent && rows[i].id == token) return i;
        }
        return -1;
    }
};

inline plan propose(const float * lattice, int stride, int k, int block, int budget,
                    int anchor, int n_vocab, int max_leaves, double temperature, double bias) {
    if (!lattice || k < 1 || k > 128 || stride < k * (k + 1) || block < 1 ||
        n_vocab < k || anchor < 0 || anchor >= n_vocab ||
        budget < 1 || budget > max_rows || max_leaves < 1 || max_leaves > dflash_tree::max_leaves ||
        !std::isfinite(temperature) || temperature <= 0 || !std::isfinite(bias)) {
        throw std::invalid_argument("invalid draft configuration");
    }
    plan tree;
    tree.rows.reserve(budget);
    tree.rows.push_back({anchor, -1, 0, 0, 0, 0.0});
    std::vector<int> children(budget);
    int leaves = 1;
    std::priority_queue<alternative> queue;
    auto expand = [&](int i) {
        const node & prev = tree.rows[i];
        const int depth = prev.depth + 1;
        if (depth >= block) return;
        const float * row = lattice + size_t(depth) * stride;
        const float * s = row + (1 + prev.candidate) * k;
        const double mx = *std::max_element(s, s + k);
        if (!std::isfinite(mx)) throw std::runtime_error("invalid selector maximum");
        double z = 0.0;
        for (int j = 0; j < k; ++j) z += std::exp((double(s[j]) - mx) / temperature);
        const double log_z = std::log(z);
        if (!std::isfinite(log_z)) throw std::runtime_error("invalid selector scores");
        for (int j = 0; j < k; ++j) {
            if (!std::isfinite(s[j])) continue;
            if (!(0 <= row[j] && row[j] < n_vocab && row[j] == std::floor(row[j]))) {
                throw std::runtime_error("invalid candidate token");
            }
            int rank = 0;
            for (int t = 0; t < k; ++t) rank += s[t] > s[j] || (s[t] == s[j] && t < j);
            if (max_leaves == 1 && rank) continue;
            const double score = prev.score + (double(s[j]) - mx) / temperature - log_z + bias;
            queue.push({{int(row[j]), i, depth, j, rank, score}});
        }
    };
    expand(0);
    while (!queue.empty() && int(tree.rows.size()) < budget) {
        const node v = queue.top().value;
        queue.pop();
        if (children[v.parent] && leaves >= max_leaves) continue;
        if (children[v.parent]++) ++leaves;
        tree.rows.push_back(v);
        expand(int(tree.rows.size()) - 1);
    }
    tree.assign();
    if (tree.leaves != leaves || leaves > max_leaves) throw std::runtime_error("invalid draft tree");
    return tree;
}

} // namespace dflash_tree
