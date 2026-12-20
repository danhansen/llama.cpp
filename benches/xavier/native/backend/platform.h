// Internal functions implement the Linux driver ABI and CUDA calls.
// The Rust layer owns lifetimes and launch state. No exceptions cross the ABI.
#pragma once
#include "dla.h"
extern "C" {
int xdla_alloc(void **memory, void **device, size_t bytes);
void xdla_free(void *memory);
int xdla_prepare_slots(void **exec, dlaModule_t mod, const dlaExecConfig *cfg,
                       void *input, void *output, dlaResetView *reset, void *sibling, uint32_t input_slots);
void xdla_release(void *exec);
int xdla_add(void *exec, dlaModule_t module, uint32_t *index);
int xdla_select(void *exec, cudaStream_t stream, const uint32_t *indices, uint32_t count, int wait);
int xdla_record(void *exec, cudaStream_t stream, uint32_t ticket, unsigned flags);
int xdla_submit(void *exec, uint32_t start, uint32_t count);
int xdla_wait(void *exec, cudaStream_t stream, uint32_t ticket, uint32_t prefix);
int xdla_done(void *exec, int block);
}
