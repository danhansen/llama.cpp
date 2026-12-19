#pragma once
// The only source for these records is the pinned local CUDA file.
// The large Q/K/V dumps stay on the board.
#include <array>
#include <istream>
#include <ostream>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
namespace samples {
constexpr int D=256,H=16,HK=2;
constexpr std::array<int,10> boundaries={2048,3072,4096,6144,8192,10240,12288,16384,24576,32768};
inline void require(bool ok,const std::string &s){if(!ok)throw std::runtime_error(s);}
inline std::string tag(int boundary,int n){return "b"+std::to_string(boundary)+"q"+std::to_string(n);}
struct Header {
    int32_t magic,version,boundary,n,kv,group,layer,choices;
    float scale;
};
static_assert(sizeof(Header)==36);
template<class T> void write(std::ostream &s,const std::vector<T> &a) {
    s.write(reinterpret_cast<const char*>(a.data()),sizeof(T)*a.size());
    require(bool(s),"write record");
}
template<class T> void read(std::istream &s,std::vector<T> &a) {
    s.read(reinterpret_cast<char*>(a.data()),sizeof(T)*a.size());
    require(bool(s),"read record");
}
}
