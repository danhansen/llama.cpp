// Host ABI test with the caller's generated DLA module, no driver required.
#include <dla_module.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    assert(argc == 2);
    FILE *f = fopen(argv[1], "rb");
    assert(f && !fseek(f, 0, SEEK_END));
    long size = ftell(f);
    assert(size > 0 && size <= (128L << 20));
    rewind(f);
    unsigned char *data = malloc((size_t)size);
    assert(data && fread(data, 1, (size_t)size, f) == (size_t)size);
    fclose(f);
    dlaModule_t m = NULL, other = NULL;
    assert(dlaModuleLoadData(&m, data, size, NULL) == dlaSuccess);
    dlaModuleInfo a = {0}, b = {0};
    assert(dlaModuleGetInfo(m, &a) == dlaSuccess);
    assert(dlaModuleLoadData(&other, data, size, a.fingerprint) == dlaSuccess);
    assert(dlaModuleGetInfo(other, &b) == dlaSuccess && !memcmp(&a, &b, sizeof(a)));
    assert(dlaModuleUnload(other) == dlaSuccess);
    b.fingerprint[2] ^= 1;
    assert(dlaModuleLoadData(&other, data, size, b.fingerprint) == dlaErrorMismatch && !other);
    assert(dlaModuleLoadData(&other, data, 8, NULL) == dlaErrorFormat && !other);
    free(data);
    unsigned input = 0, output = 0, dep = 0;
    dlaSegmentInfo v;
    for (unsigned i = 0; i < a.segments; ++i) {
        assert(dlaModuleGetSegment(m, i, &v) == dlaSuccess);
        if (v.flags == 5) { assert(v.bytes == a.input.bytes); ++input; }
        if (v.flags == 9) { assert(v.bytes == a.output.bytes); ++output; }
        if (v.dependency) { assert(v.image && v.bytes > 0); ++dep; }
        assert((v.flags == 3) == (v.image != NULL));
    }
    assert(input == 1 && output == 1 && dep == 1);
    assert(dlaModuleGetSegment(m, a.segments, &v) == dlaErrorInvalidValue);
    assert(dlaModuleUnload(m) == dlaSuccess);
    printf("%u addresses, %u input bytes, %u output bytes, ", a.segments, a.input.bytes, a.output.bytes);
    for (size_t i = 0; i < sizeof(a.fingerprint); ++i) printf("%02x", a.fingerprint[i]);
    puts("");
    return 0;
}
