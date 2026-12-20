// Exact matches only. Entries borrow pin handles from a single execution.
// Copying an index shares its immutable keys so a failed installation can
// discard its changes without leaving a borrowed handle in the live table.
#pragma once
#include "dla_module.h"
#include <cstring>
#include <memory>
#include <vector>

namespace xdla {
class SmallImages {
    struct Image {
        unsigned slot;
        uint32_t handle;
        std::vector<uint8_t> data;
        Image(unsigned i, uint32_t h, const dlaSegmentInfo &s)
            : slot(i), handle(h), data(s.image, s.image+s.bytes) {}
    };
    std::vector<std::shared_ptr<const Image>> entries;
    size_t bytes = 0;
    static bool eligible(const dlaSegmentInfo &s) {
        return s.flags == 3 && !s.domain && !s.dependency &&
               s.image && s.bytes && s.bytes <= 65536;
    }

public:
    uint32_t find(unsigned slot, const dlaSegmentInfo &s) const {
        if (eligible(s)) {
            for (const auto &item : entries) {
                if (item->slot == slot && item->data.size() == s.bytes &&
                    std::memcmp(item->data.data(), s.image, s.bytes) == 0)
                    return item->handle;
            }
        }
        return 0;
    }
    void remember(unsigned slot, const dlaSegmentInfo &s, uint32_t handle) {
        if (eligible(s) && handle && entries.size() < 64 && bytes + s.bytes <= 512*1024) {
            entries.push_back(std::make_shared<Image>(slot, handle, s));
            bytes += s.bytes;
        }
    }
};
} // namespace xdla
