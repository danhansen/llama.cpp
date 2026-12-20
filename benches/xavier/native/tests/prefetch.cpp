// Run with two distinct, locally compiled programs. Host only.
#include "dla_prefetch.hpp"
#include <cstdio>
#include <cstdlib>

using namespace tegra_dla;
using Hash = std::array<uint8_t, 32>;

static void expect(bool ok) {
    if (!ok) throw std::runtime_error("prefetch check");
}
static Hash fingerprint(const Module &m) {
    dlaModuleInfo info{};
    expect(dlaModuleGetInfo(m.get(), &info) == dlaSuccess);
    Hash h{};
    std::copy_n(info.fingerprint, h.size(), h.data());
    return h;
}
template<class E, class Work> static void reject(Work f) {
    try { f(); }
    catch (const E &) { return; }
    throw std::runtime_error("missing error");
}

int main(int argc, char **argv) try {
    if (argc != 3) return EXIT_FAILURE;
    ModuleFile left{argv[1]}, right{argv[2]};
    left.expected = fingerprint(load(left));
    right.expected = fingerprint(load(right));
    expect(left.expected != right.expected);
    std::vector<ModuleFile> list;
    for (unsigned i = 0; i < 53; ++i) list.push_back(i % 3 ? left : right);
    for (unsigned n : {0u, 1u, 4u}) {
        for (size_t w : {1u, 8u}) {
            Module retained;
            {
                ModuleQueue q(list, n, w);
                for (const auto &item : list) {
                    retained = q.take();
                    expect(fingerprint(retained) == *item.expected);
                }
                reject<std::out_of_range>([&] { (void) q.take(); });
            }
            expect(fingerprint(retained) == *list.back().expected);
            ModuleQueue partial(list, n, w);
            expect(fingerprint(partial.take()) == *list.front().expected);
        }
        auto bad = list;
        bad[12].expected = left.expected;
        reject<std::runtime_error>([&] {
            ModuleQueue q(bad, n, 3);
            for (size_t i = 0; i < bad.size(); ++i) (void) q.take();
        });
        reject<std::system_error>([&] {
            ModuleQueue q({ModuleFile{""}}, n, 1);
            (void) q.take();
        });
        reject<std::out_of_range>([&] {
            ModuleQueue q({}, n, 1);
            (void) q.take();
        });
    }
    reject<std::invalid_argument>([&] { ModuleQueue q(list, 1, 0); });
    std::puts("PASS ordered, bounded reads, early destruction and error propagation");
    return EXIT_SUCCESS;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return EXIT_FAILURE;
}
