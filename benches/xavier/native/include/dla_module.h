// CPU-only interface to the T194 loadable reader. Compatible with C11 and C++17.
#ifndef TEGRA_DLA_MODULE_H
#define TEGRA_DLA_MODULE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum dlaError {
    dlaSuccess = 0,
    dlaErrorInvalidValue = 1,
    dlaErrorFormat = 2,
    dlaErrorFirmware = 3,
    dlaErrorUnsupported = 4,
    dlaErrorMismatch = 5,
    dlaErrorDevice = 6,
    dlaErrorBusy = 7,
    dlaErrorNotReady = 8,
    dlaErrorState = 9,
    dlaErrorCuda = 10,
    dlaErrorInternal = 11
} dlaError_t;

typedef struct dlaModule *dlaModule_t;

typedef struct dlaShape {
    uint32_t channels, height, width, bytes;
} dlaShape;

typedef struct dlaModuleInfo {
    dlaShape input, output;
    uint32_t segments;
    uint8_t fingerprint[32];
} dlaModuleInfo;

typedef struct dlaSegmentInfo {
    uint32_t bytes, domain, flags, dependency;
    const uint8_t *image;
} dlaSegmentInfo;

// Offline 1x1 filter preparation. Inputs and outputs are channel counts,
// respectively multiples of 64 and 32, each at most 8192. Weights contain
// outputs contiguous rows of inputs FP32 values. Supply disjoint, aligned
// buffers for inputs*outputs signed filter bytes, outputs multipliers,
// outputs gains, and one shift. Outputs remain unchanged on error.
// No module is modified. The caller must match the program's scale policy.
dlaError_t dlaPackInt8Projection(const float *weights, uint32_t inputs, uint32_t outputs,
                                float clip, int8_t *filters, int16_t *multipliers,
                                float *gains, uint32_t *shift);

// The source buffer can be released on return. A module does not open any
// devices. Load only trusted programs built for this firmware. Optionally
// supply a 32-byte fingerprint from a known working module.
dlaError_t dlaModuleLoadData(dlaModule_t *out, const void *data, size_t size, const uint8_t *expected);
dlaError_t dlaModuleGetInfo(dlaModule_t module, dlaModuleInfo *info);
// An image pointer remains valid until unload. A null image denotes uninitialized storage.
dlaError_t dlaModuleGetSegment(dlaModule_t module, uint32_t index, dlaSegmentInfo *segment);
dlaError_t dlaModuleUnload(dlaModule_t module);
const char *dlaGetErrorString(dlaError_t status);

#ifdef __cplusplus
}
#endif
#endif
