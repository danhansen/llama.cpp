#pragma once

#include <cstdint>

struct llama_hparams;

// One committed state and two banks of rank-one updates. On overflow the
// kernel commits the accepted prefix and starts writing the other bank.
// The banks prevent a producer CTA from overwriting another CTA's input.
namespace llama_replay {
uint32_t capacity(const llama_hparams & hp);

constexpr uint32_t marker = 0x80000000u;
constexpr int32_t  op_tag = 0x52534d31;

// Low bits hold the pending length shared with convolution. A partial
// rollback subtracts from these bits only. A one-token batch commits its
// convolution immediately while its GDN update can remain in the bank.
constexpr uint32_t recent(uint32_t word) { return word & 255u; }
constexpr uint32_t total (uint32_t word) { return recent(word) + ((word >> 8) & 255u); }
constexpr uint32_t bank  (uint32_t word) { return (word >> 16) & 1u; }

constexpr bool valid(uint32_t word, uint32_t window, uint32_t limit) {
    return limit == 0 ? word <= window :
           word == 0 || ((word & 0xfffe0000u) == marker && recent(word) <= window &&
                         total(word) > 0 && total(word) <= limit);
}

constexpr uint32_t append(uint32_t word, uint32_t tokens, uint32_t window, uint32_t limit) {
    if (tokens == 0 || tokens > window) return 0;
    const uint32_t prefix = total(word);
    const bool flush = prefix + tokens > limit;
    const uint32_t pending = tokens == 1 ? 0 : tokens;
    const uint32_t older = (flush ? 0 : prefix) + tokens - pending;
    return marker | ((bank(word) ^ uint32_t(flush)) << 16) | (older << 8) | pending;
}
} // namespace llama_replay
