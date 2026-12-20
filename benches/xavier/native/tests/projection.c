#include "dla_module.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    int8_t data[64*32];
    int16_t scales[32];
    float gain[32], w[32*64] = { 0 };
    uint32_t shift = 42;
    memset(data, 42, sizeof(data));
    for (int i = 0; i < 32; ++i) {
        w[64*i + i] = i & 1 ? -3.0f : 3.0f;
        scales[i] = 42;
        gain[i] = 42;
    }
    w[2047] = NAN;
    assert(dlaPackInt8Projection(w, 64, 32, 1, data, scales, gain, &shift) == dlaErrorInvalidValue);
    w[2047] = 0;
    assert(dlaPackInt8Projection(w, 64, 0, 1, data, scales, gain, &shift) == dlaErrorInvalidValue);
    assert(dlaPackInt8Projection(w, 64, 32, 0, data, scales, gain, &shift) == dlaErrorInvalidValue);
    assert(dlaPackInt8Projection(w, 64, 32, 1, data, NULL, gain, &shift) == dlaErrorInvalidValue);
    assert(dlaPackInt8Projection(NULL, 64, 32, 1, data, scales, gain, &shift) == dlaErrorInvalidValue);
    for (size_t i = 0; i < sizeof(data); ++i) assert(data[i] == 42);
    for (int i = 0; i < 32; ++i) assert(scales[i] == 42 && gain[i] == 42);
    assert(shift == 42);
    assert(dlaPackInt8Projection(w, 64, 32, 1, data, scales, gain, &shift) == dlaSuccess);
    assert(shift == 21);
    for (int i = 0; i < 32; ++i) {
        assert(data[i*64+i] == ((i & 1) ? -127 : 127));
        assert(scales[i] == 16513);
        assert(fabsf(gain[i]*127.0f - 3.0f) < 1e-6f);
    }
    puts("Checked int8 projection layout and unchanged outputs on error");
    return 0;
}
