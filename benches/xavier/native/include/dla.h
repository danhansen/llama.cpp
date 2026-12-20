// Stream interface for the T194 Linux backend. See README.md for ownership.
#ifndef TEGRA_DLA_H
#define TEGRA_DLA_H
#include "dla_module.h"
#include <cuda_runtime_api.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct dlaBuffer *dlaBuffer_t;
typedef struct dlaExec *dlaExec_t;

// Each tile is one independent invocation. Each group is one kernel ioctl.
// Tiles share a queue and may reuse the same scratch after completion.
typedef struct dlaExecConfig {
    uint32_t core;           // 0 or 1
    uint32_t tiles;          // 1..64, contiguous CHW32 tensors
    uint32_t groupSize;      // 1..16, last group may be smaller
} dlaExecConfig;

typedef struct dlaResetView {
    void *dest;
    const void *initial;
    uint32_t bytes;
    uint32_t stride;
    uint32_t tiles;
} dlaResetView;

enum {
    dlaDefault = 0,
    dlaResetInProducer = 1   // producer has already restored every tile
};

// Allocations are GPU-mapped and compatible with both DLA queues. The
// returned device pointer is borrowed. Do not free it with cudaFree.
dlaError_t dlaMalloc(dlaBuffer_t *out, size_t bytes);
dlaError_t dlaBufferGetDevicePointer(void **out, dlaBuffer_t memory);
dlaError_t dlaFree(dlaBuffer_t memory);

// One exec represents one reusable group of tensor slots on one core.
// Exec creation retains the allocations and copies the module images.
// Serialize host access to each exec. Distinct execs can run concurrently.
dlaError_t dlaExecCreate(dlaExec_t *out, dlaModule_t module, const dlaExecConfig *config,
                          dlaBuffer_t input, dlaBuffer_t output);
// Create a different fixed layout on the same core and driver queue.
// Create while idle. Only one sibling may own a launch. Check query or
// synchronize on the previous owner before recording another sibling.
// The new exec retains the queue independently of the original handle.
dlaError_t dlaExecCreateOnQueue(dlaExec_t *out, dlaExec_t sibling, dlaModule_t module,
                                const dlaExecConfig *config, dlaBuffer_t input, dlaBuffer_t output);
// Bind tile i to input slot (i % inputSlots). The positive slot count
// must divide config.tiles. All output, dependency and status slots stay
// distinct. A null sibling creates a queue, otherwise use an idle sibling.
// Keep every input immutable until the final wait, including prefix users.
dlaError_t dlaExecCreateWithInputReuse(dlaExec_t *out, dlaExec_t sibling, dlaModule_t module,
                                       const dlaExecConfig *config, dlaBuffer_t input,
                                       dlaBuffer_t output, uint32_t inputSlots);
dlaError_t dlaExecDestroy(dlaExec_t exec);
dlaError_t dlaExecQuery(dlaExec_t exec);
dlaError_t dlaExecSynchronize(dlaExec_t exec);

// Preload compatible constant images before launching. Module zero is the
// original. Selection never creates a queue or replaces the SRAM scratch.
// Acquire once before a producer, then record on the same stream.
dlaError_t dlaExecAddModule(uint32_t *index, dlaExec_t exec, dlaModule_t module);
dlaError_t dlaStreamAcquireExec(cudaStream_t stream, dlaExec_t exec, uint32_t index);

// Select one resident module per tile. Pass exactly config.tiles indices.
// This reads the array synchronously. No task is changed if any index is
// invalid. The selected layout persists until the next successful acquire.
dlaError_t dlaStreamAcquireExecTiles(cudaStream_t stream, dlaExec_t exec,
                                    const uint32_t *indices, uint32_t count);

// Enqueue on a nonblocking CUDA stream. The CPU submits the work. The GPU
// waits for completion on the stream without a host relay.
dlaError_t dlaLaunchAsync(dlaExec_t exec, cudaStream_t stream);

// Optional split path. Record once on the producer stream. Submit one or
// more whole groups on the host. Join once on the desired consumer stream.
dlaError_t dlaExecGetResetView(dlaResetView *out, dlaExec_t exec);
dlaError_t dlaExecRecordInput(dlaExec_t exec, cudaStream_t stream, unsigned flags);
dlaError_t dlaExecSubmitNext(dlaExec_t exec);
dlaError_t dlaExecSubmit(dlaExec_t exec);  // submit remaining groups
// While a launch is in flight, wait for outputs [0, count) on stream.
// The prefix must be submitted and strictly larger than any previous wait.
// Enqueue prefix consumers on this stream before the next wait. Use the
// same stream for the mandatory final wait, even after a prefix wait.
// Only a subsequent successful query or synchronization checks task status.
dlaError_t dlaStreamWaitExecPrefix(cudaStream_t stream, dlaExec_t exec, uint32_t count);
dlaError_t dlaStreamWaitExec(cudaStream_t stream, dlaExec_t exec);
#ifdef __cplusplus
}
#endif
#endif
