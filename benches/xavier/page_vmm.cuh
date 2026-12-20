// Use explicit, 2 MiB-aligned virtual placement on the single Xavier GPU.
// Smaller physical handles keep a scattered tail local to one mapping.
// The CUDA driver decides how to back each handle.
struct sm72_vmm_allocation {
    CUdeviceptr base = 0;
    size_t reserved = 0;
    size_t mapped = 0;
    static constexpr size_t segment = 128u << 20;
    static constexpr size_t unit = 2u << 20;

    CUresult destroy() {
        while (mapped > 0) {
            size_t n = 1 + ((mapped - 1) % segment);
            CUresult rc = cuMemUnmap(base + mapped - n, n);
            if (rc != CUDA_SUCCESS) return rc;
            mapped -= n;
        }
        if (reserved) {
            CUresult rc = cuMemAddressFree(base, reserved);
            if (rc != CUDA_SUCCESS) return rc;
            base = 0;
            reserved = 0;
        }
        return CUDA_SUCCESS;
    }

    CUresult create(size_t bytes, int device) {
        if (!bytes || reserved || bytes > SIZE_MAX - (unit - 1)) return CUDA_ERROR_INVALID_VALUE;
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        size_t minimum = 0;
        CUresult rc = cuMemGetAllocationGranularity(&minimum, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (rc != CUDA_SUCCESS) return rc;
        if (!minimum || unit % minimum) return CUDA_ERROR_NOT_SUPPORTED;
        const size_t total = (bytes + unit - 1) & ~(unit - 1);
        rc = cuMemAddressReserve(&base, total, unit, 0, 0);
        if (rc != CUDA_SUCCESS) return rc;
        reserved = total;
        if (base % unit) return CUDA_ERROR_INVALID_VALUE;
        CUmemAccessDesc allow = {};
        allow.location = prop.location;
        allow.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        while (mapped < reserved) {
            const size_t n = (reserved - mapped < segment) ? reserved - mapped : segment;
            CUmemGenericAllocationHandle h;
            rc = cuMemCreate(&h, n, &prop, 0);
            if (rc != CUDA_SUCCESS) return rc;
            const CUdeviceptr pos = base + mapped;
            rc = cuMemMap(pos, n, 0, h, 0);
            CUresult released = cuMemRelease(h);
            if (rc != CUDA_SUCCESS) return rc;
            mapped += n;
            if (released != CUDA_SUCCESS) return released;
            rc = cuMemSetAccess(pos, n, &allow, 1);
            if (rc != CUDA_SUCCESS) return rc;
        }
        return CUDA_SUCCESS;
    }
};
