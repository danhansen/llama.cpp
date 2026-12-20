// Host test. No device nodes, image parser or CUDA runtime needed.
#include "small-images.h"
#include <cassert>
#include <type_traits>

int main() {
    static_assert(std::is_nothrow_move_assignable<xdla::SmallImages>::value);
    xdla::SmallImages live;
    uint8_t data[] = {1, 2, 3, 4};
    dlaSegmentInfo s{4, 0, 3, 0, data};
    live.remember(0, s, 17);
    assert(live.find(0, s) == 17);
    assert(!live.find(1, s));
    data[3] = 42;
    assert(!live.find(0, s));
    {
        auto pending = live;
        pending.remember(0, s, 19);
        assert(pending.find(0, s) == 19);
    }
    assert(!live.find(0, s));
    live.remember(0, s, 23);
    assert(live.find(0, s) == 23);
    data[3] = 4;
    assert(live.find(0, s) == 17);

    for (auto other : {dlaSegmentInfo{4, 0, 3, 1, data}, dlaSegmentInfo{4, 1, 3, 0, data},
                       dlaSegmentInfo{4, 0, 1, 0, data}, dlaSegmentInfo{4, 0, 5, 0, data},
                       dlaSegmentInfo{4, 0, 9, 0, data}, dlaSegmentInfo{4, 0, 3, 0, nullptr},
                       dlaSegmentInfo{3, 0, 3, 0, data}}) {
        assert(!live.find(0, other));
        live.remember(1, other, 29);
        assert(!live.find(1, s));
    }
    std::vector<uint8_t> original(65537, 11);
    dlaSegmentInfo large{65537, 0, 3, 0, original.data()};
    xdla::SmallImages limited;
    limited.remember(0, large, 777);
    assert(!limited.find(0, large));
    --large.bytes;
    for (unsigned i = 0; i < 9; ++i) {
        limited.remember(i, large, 100+i);
        assert(limited.find(i, large) == (i < 8 ? 100+i : 0));
    }
    xdla::SmallImages count;
    for (unsigned i = 0; i < 65; ++i) {
        count.remember(i, s, 100+i);
        assert(count.find(i, s) == (i < 64 ? 100+i : 0));
    }
}
