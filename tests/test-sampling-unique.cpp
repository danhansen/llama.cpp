#include "sampling-unique.h"
#include <cmath>
#include <random>

static void test_unique_choice() {
    using namespace common_greedy;
    common_params_sampling p;
    p.temp = 0.0f;
    GGML_ASSERT(eligible(p));
    auto changed = p;
    changed.samplers.erase(changed.samplers.begin());
    GGML_ASSERT(!eligible(changed));
    changed = p;
    changed.logit_bias.push_back({ 1, 0.25f });
    GGML_ASSERT(!eligible(changed));
    p.penalty_repeat = 1.1f;
    GGML_ASSERT(!eligible(p));
    p.penalty_repeat = 1.0f;
    p.n_probs = 1;
    GGML_ASSERT(!eligible(p));
    for (int n : {1, 3, 4, 17, 202048}) {
        std::vector<float> a(n, -3.0f);
        for (int i : { 0, n/2, n-1 }) {
            for (float x : { -1.0f, 1.0f, 1234.5f }) {
                a[i] = x;
                GGML_ASSERT(unique_max(a.data(), n) == i);
                if (n > 1) {
                    a[(i+1)%n] = x;
                    GGML_ASSERT(unique_max(a.data(), n) == LLAMA_TOKEN_NULL);
                    a[(i+1)%n] = -3.0f;
                }
            }
            a[i] = -3.0f;
        }
    }
    for (float x : { INFINITY, -INFINITY, NAN }) {
        const float b[] = { 1.0f, x, 2.0f };
        GGML_ASSERT(unique_max(b, 3) == LLAMA_TOKEN_NULL);
    }
    const float zeros[] = { -0.0f, 0.0f, -1.0f };
    GGML_ASSERT(unique_max(zeros, 3) == LLAMA_TOKEN_NULL);
}

int main(void) {
    test_unique_choice();
    std::mt19937 rng(72);
    std::uniform_real_distribution<float> logits(-24.0f, 18.0f);
    int hits = 0;
    auto * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 0));
    llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05f, 0));
    llama_sampler_chain_add(chain, llama_sampler_init_temp_ext(0.0f, 0.0f, 1.0f));
    llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    for (int cols : {47, 256, 1025, 202048}) {
        std::vector<float> scores(cols);
        std::vector<llama_token_data> candidates(cols);
        for (int trial = 0; trial < 24; ++trial) {
            for (int i = 0; i < cols; ++i) {
                scores[i] = logits(rng);
                candidates[i] = {i, scores[i], 0.0f};
            }
            llama_token_data_array cur{candidates.data(), candidates.size(), -1, false};
            const auto fast = common_greedy::unique_max(scores.data(), cols);
            llama_sampler_apply(chain, &cur);
            GGML_ASSERT(cur.selected >= 0);
            if (fast != LLAMA_TOKEN_NULL) {
                GGML_ASSERT(cur.data[cur.selected].id == fast);
                ++hits;
            }
        }
    }
    GGML_ASSERT(hits >= 80);
    llama_sampler_free(chain);
    return 0;
}
