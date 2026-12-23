#pragma once

#include "dla_prefetch.hpp"
#include "layout.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace glimmer {
// The model and offline programs are an inseparable set. Resolve all
// filenames below an explicit asset directory, never the process CWD.
struct Assets {
    std::string               root;
    std::string               model;
    std::vector<int>          expansion_layers;
    static constexpr unsigned readers = 3;

    static int expansion_count() {
        const char * layers = std::getenv("LLAMA_XAVIER_GLIMMER_BANK");
        if (!layers || std::string_view(layers) == "28") {
            return 28;
        }
        if (std::string_view(layers) == "39") {
            return 39;
        }
        throw std::invalid_argument("expected 28 or 39 DLA expansions");
    }

    explicit Assets(const char * dir) {
        const char * gguf = std::getenv("LLAMA_XAVIER_GLIMMER_MODEL");
        if (!dir || dir[0] != '/' || !gguf || gguf[0] != '/') {
            throw std::invalid_argument("absolute DLA and target model paths required");
        }
        root     = dir;
        model    = gguf;
        const int size  = expansion_count();
        const int first = Layout::first_expansion(size);
        for (int i = 0; i < size; ++i) {
            expansion_layers.push_back(first + i);
        }
    }

    static std::string expansion(int layer, int tokens) {
        return "tiles/L" + std::to_string(layer) + "-M8192-N" + std::to_string(tokens) + "-W64-P4-U1.25-G1.25";
    }

    static std::string down(int layer) { return "down/L" + std::to_string(layer) + "-M1152-N2048-W64-P12-X0.625"; }

    static std::string gate(int layer) { return "equal_gate/L" + std::to_string(layer); }

    std::string file(const std::string & name) const { return root + "/" + name; }

    tegra_dla::ModuleFile program(const std::string & name) const {
        const bool gate_name = name.rfind("equal_gate/", 0) == 0;
        return { file((gate_name ? "attn-layout/tight/" : "layout/tight/") + name) };
    }

    static std::vector<float> gains(const std::string & path, size_t count, float lo = 0.f, float hi = 0.f) {
        std::ifstream      file(path, std::ios::binary | std::ios::ate);
        const auto         bytes = std::streamsize(sizeof(float) * count);
        std::vector<float> data(count);
        if (!file || file.tellg() != bytes || !file.seekg(0) ||
            !file.read(reinterpret_cast<char *>(data.data()), bytes)) {
            throw std::runtime_error("Missing or truncated DLA scales " + path);
        }
        if (!std::all_of(data.begin(), data.end(),
                         [=](float v) { return std::isfinite(v) && v > 0 && v >= lo && (hi == 0 || v <= hi); })) {
            throw std::runtime_error("Invalid DLA scales " + path);
        }
        return data;
    }
};

// Overlap CPU loading with installation. Keep the order identical on
// both cores. Each execution indexes its own fixed collection of weights.
class Programs {
    std::vector<tegra_dla::ModuleFile> paths;
  public:
    template <class Layers, class Stem>
    Programs(const Assets & assets, const Layers & layers, Stem stem, int parts, bool expansion) {
        for (int layer : layers) {
            for (int part = 0; part < parts; ++part) {
                for (int core = 0; core < 2; ++core) {
                    const std::string name = expansion ? (core ? "gate" : "up") : std::to_string(core);
                    paths.push_back(assets.program(stem(layer) + "-" + std::to_string(part) + "-" + name + ".dla"));
                }
            }
        }
    }

    tegra_dla::ModuleQueue load() {
        return tegra_dla::ModuleQueue(std::move(paths), Assets::readers, 2 * Assets::readers);
    }
};
}  // namespace glimmer
