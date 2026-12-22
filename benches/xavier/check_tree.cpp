// CPU checks for DFlash2 selector walking and unified-cache membership.
// The lattice is synthetic. No GPU, GGUF, server, or network is required.
#include "../../tools/server/dflash-tree.h"

#include <cstdio>
#include <numeric>
#include <random>
#include <set>
#include <utility>

namespace {
using dflash_tree::plan;
using dflash_tree::propose;

void check(bool ok, const char * reason) {
    if (!ok) throw std::runtime_error(reason);
}

template<class Fn> void invalid(const Fn & fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("accepted invalid options");
}

// Each query must see every ancestor exactly once and no siblings.
void check_masks(const plan & tree, int limit) {
    check(tree.leaves > 0 && tree.leaves <= limit, "leaf budget");
    const auto & rows = tree.rows;
    const uint32_t valid = uint32_t((uint64_t(1) << tree.leaves) - 1);
    check(rows.front().mask == valid && rows.front().parent == -1, "root");
    std::set<std::pair<int, int>> edges;
    std::vector<uint32_t> descendants(rows.size());
    for (int i = 0; i < int(rows.size()); ++i) {
        const auto & n = rows[i];
        check(n.mask && !(n.mask & ~valid), "invalid sequence bits");
        if (i > 0) {
            check(n.parent >= 0 && n.parent < i && n.depth == rows[n.parent].depth + 1, "ancestry");
            check(tree.child(n.parent, n.id) == i && edges.emplace(n.parent, n.id).second, "duplicate token");
            check(!(descendants[n.parent] & n.mask), "overlapping siblings");
            descendants[n.parent] |= n.mask;
        }
        for (int s = 0; s < tree.leaves; ++s) {
            if (!(n.mask & (1u << s))) continue;
            int parent = i;
            for (int j = int(rows.size()) - 1; j >= 0; --j) {
                const bool visible = (rows[j].mask & (1u << s)) && rows[j].depth <= n.depth;
                check(visible == (j == parent), "invalid causal view");
                if (visible) parent = rows[j].parent;
            }
            check(parent == -1, "incomplete path");
        }
    }
    int count = 0;
    for (int i = 0; i < int(rows.size()); ++i) {
        if (descendants[i]) {
            check(descendants[i] == rows[i].mask, "unused sequence ID");
        } else {
            check(!(rows[i].mask & (rows[i].mask - 1)), "multi-ID leaf");
            ++count;
        }
    }
    check(count == tree.leaves, "leaf count");
}

void random_lattices() {
    std::mt19937 rng(72);
    for (int run = 0; run < 256; ++run) {
        const int k = 1 + int(rng() % 16);
        const int stride = k * (k + 1) + 11;
        const int block = 2 + int(rng() % 15);
        std::vector<float> lattice(stride * block, 0.0f);
        for (int d = 1; d < block; ++d) {
            float * row = lattice.data() + d * stride;
            for (int j = 0; j < k; ++j) {
                row[j] = float(100 * d + j);
                for (int i = 0; i < k; ++i) {
                    // Deliberate ties and logits requiring a stable softmax.
                    row[(i + 1) * k + j] = float(int(rng() % 33) - 16 + (d % 2 ? 1000 : -1000));
                }
            }
        }
        const auto line = propose(lattice.data(), stride, k, block, block, 5, 2048, 1, 1, 0);
        check(int(line.rows.size()) == block && line.leaves == 1, "short greedy chain");
        int prev = 0;
        for (int d = 1; d < block; ++d) {
            const float * row = &lattice[d * stride];
            const float * logits = row + k * (prev + 1);
            prev = int(std::max_element(logits, logits + k) - logits);
            check(line.rows[d].id == int(row[prev]), "greedy disagreement");
        }
        for (int limit : {1, 2, 4, 8, 16, 32}) {
            const int budget = run % 4 == 0 ? block : 16 * (1 + run % 4);
            const auto tree = propose(lattice.data(), stride, k, block, budget, 5, 2048, limit, 1.5, 0.05);
            check(int(tree.rows.size()) <= budget, "too many nodes");
            for (const auto & v : tree.rows) check(v.depth < block, "draft position out of bounds");
            check_masks(tree, limit);
            for (int n : {8, 12}) {
                if (int(tree.rows.size()) < n) continue;
                auto small = tree;
                small.rows.resize(n);
                small.assign();
                const auto exact = propose(lattice.data(), stride, k, block, n, 5, 2048, limit, 1.5, 0.05);
                check(small.leaves == exact.leaves && int(exact.rows.size()) == n, "pruned tree size");
                for (int i = 0; i < n; ++i) {
                    const auto & x = small.rows[i];
                    const auto & y = exact.rows[i];
                    check(x.id == y.id && x.parent == y.parent && x.mask == y.mask, "pruned tree path");
                }
                check_masks(small, limit);
            }
        }
    }
}

void wide_budgets() {
    // Equal scores create distinct first-token branches before going
    // deeper, reaching the row bound exactly when the leaf limit binds.
    constexpr int k = 8, block = 16, stride = k * (k + 1);
    float lattice[block * stride] = {};
    for (int d = 1; d < block; ++d) {
        for (int j = 0; j < k; ++j) lattice[d * stride + j] = float(d * k + j);
    }
    for (int budget : {20, 24, 28, 32, 48, 64}) {
        const int short_limit = budget / block;
        for (int leaves : {short_limit, short_limit + 1}) {
            const auto t = propose(lattice, stride, k, block, budget, 0, block * k, leaves, 1.0, 0.0);
            const int bound = dflash_tree::row_bound(block, leaves);
            check(int(t.rows.size()) == std::min(bound, budget), "unexpected wide tree size");
            check((bound < budget) == (leaves == short_limit), "wide tree leaf threshold");
            check_masks(t, leaves);
        }
    }
}

void weighted_paths() {
    // The more likely second symbol depends on the chosen predecessor.
    const float l[] = {
            0, 0, 0, 0, 0, 0,
            1, 2, 0.3f, 0, 0, 0,
            3, 4, 10, 0, 0, 10,
            5, 6,  0, 0, 0,  0,
    };
    const auto t = propose(l, 6, 2, 4, 5, 0, 10, 2, 1, 0);
    check_masks(t, 2);
    auto rerouted = t;
    rerouted.rows.pop_back();
    rerouted.assign();
    check_masks(rerouted, 2);
    const auto leaves = rerouted.leaves;
    rerouted.assign();
    check(rerouted.leaves == leaves, "stale leaf bits");
    check_masks(rerouted, 2);
    rerouted.rows.back().parent = int(rerouted.rows.size());
    invalid([&] { rerouted.assign(); });
    invalid([&] { propose(l, 6, 2, 4, 5, -1, 10, 2, 1, 0); });
    invalid([&] { propose(l, 6, 2, 4, 5, 10, 10, 2, 1, 0); });
    const int a = t.child(0, 1), b = t.child(0, 2);
    check(a >= 0 && b >= 0 && t.child(a, 3) >= 0 && t.child(b, 4) >= 0, "conditional selector");
    check(t.child(a, 4) == -1 && t.child(b, 3) == -1, "wrong branch");
    invalid([&] { propose(l, 5, 2, 4, 5, 0, 10, 2, 1, 0); });
    invalid([&] { propose(l, 6, 2, 4, 65, 0, 10, 2, 1, 0); });
    plan star;
    star.rows.push_back({0, -1, 0, 0, 0, 0});
    for (int i = 1; i <= 32; ++i) star.rows.push_back({i, 0, 1, i-1, i-1, 0});
    star.assign();
    check_masks(star, 32);
    star.rows.push_back({33, 0, 1, 32, 32, 0});
    invalid([&] { star.assign(); });
    invalid([&] { propose(l, 6, 2, 4, 5, 0, 10, 2, 0, 0); });
    invalid([&] { propose(l, 6, 2, 4, 5, 0, 1, 2, 1, 0); });
    invalid([&] { propose(nullptr, 6, 2, 4, 5, 0, 10, 2, 1, 0); });
}
} // namespace

int main() try {
    random_lattices();
    wide_budgets();
    weighted_paths();
    std::puts("DFlash2 selector, greedy equivalence and path masks passed");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "check_tree: %s\n", e.what());
    return 1;
}
