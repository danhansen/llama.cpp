// Loader for the standalone Xavier Glimmer pass. Stream rows through a
// bounded staging buffer. No second copy of the entire model is needed.
#pragma once

namespace mega {

static void require(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static void gpu(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(e));
    }
}

struct allocations {
    std::vector<void *> pointers;
    size_t bytes = 0;

    allocations() = default;
    allocations(const allocations &) = delete;
    allocations & operator=(const allocations &) = delete;

    template<typename T>
    T * reserve(size_t n) {
        T * ptr = nullptr;
        gpu(cudaMalloc(&ptr,sizeof(T)*n));
        pointers.push_back(ptr);
        bytes += n*sizeof(T);
        return ptr;
    }

    template<typename T>
    T * upload(const T * a, size_t n) {
        T * result = reserve<T>(n);
        gpu(cudaMemcpy(result,a,sizeof(T)*n,cudaMemcpyHostToDevice));
        return result;
    }

    ~allocations() {
        for (auto * p : pointers) {
            cudaFree(p);
        }
    }
};

struct loader {
    static constexpr int chunk = 1 << 18; // 36 MiB of Q4_K
    std::ifstream file;
    std::unique_ptr<gguf_context,decltype(&gguf_free)> context;
    gguf_context * meta;
    allocations & final;
    allocations staging;
    std::vector<block_q4_K> buffer;
    block_q4_K * input;
    int * rejected;
    int read = 0;

    loader(const char * path, allocations & out) :
            file(path,std::ios::binary), context(gguf_init_from_file(path,{true,nullptr}),gguf_free),
            meta(context.get()), final(out), buffer(chunk), input(staging.reserve<block_q4_K>(chunk)),
            rejected(staging.reserve<int>(1)) {
        require(file && meta,"open model");
    }

    int64_t field(const std::string & key, gguf_type kind) const {
        const auto index = gguf_find_key(meta,key.c_str());
        require(index >= 0 && gguf_get_kv_type(meta,index) == kind,"metadata "+key);
        return index;
    }

    float scalar(const std::string & name) const {
        const float value = gguf_get_val_f32(meta,field("muse-glimmer."+name,GGUF_TYPE_FLOAT32));
        require(std::isfinite(value),"nonfinite "+name);
        return value;
    }

    void dimension(const std::string & key, unsigned expected) const {
        require(gguf_get_val_u32(meta,field("muse-glimmer."+key,GGUF_TYPE_UINT32)) == expected,key);
    }

    void seek(const std::string & name, ggml_type kind, int k, int m, size_t size) {
        const auto index = gguf_find_tensor(meta,(name+".weight").c_str());
        require(index >= 0 && gguf_get_tensor_type(meta,index) == kind,"missing or wrong type "+name);
        const auto * ne = gguf_get_tensor_ne(meta,index);
        require(ne[0] == k && ne[1] == m && ne[2] == 1 && ne[3] == 1 &&
                gguf_get_tensor_size(meta,index) == size,"tensor extent "+name);
        file.seekg(gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,index));
        require(bool(file),"seek "+name);
        ++read;
    }

    const float * gains(const std::string & name, int k = hidden) {
        std::vector<float> a(k);
        seek(name,GGML_TYPE_F32,k,1,k*sizeof(float));
        require(bool(file.read(reinterpret_cast<char *>(a.data()),k*sizeof(float))),name);
        require(std::all_of(a.begin(),a.end(),[](float x){return std::isfinite(x);}),"gain "+name);
        return final.upload(a.data(),a.size());
    }

    // Only the embedding stays in file order. All other weights are
    // converted to the exact same full operand tables used in tile_probe.
    template<bool Embed = false>
    auto matrix(const std::string & name, int m, int k) {
        const int nb = k/256;
        require(m%64 == 0 && k%256 == 0 && nb > 0,"tile size");
        const int step = (chunk/nb/64)*64;
        require(step > 0,"staging size");
        const size_t size = size_t(m)*nb*sizeof(block_q4_K);
        seek(name,GGML_TYPE_Q4_K,k,m,size);
        using element = std::conditional_t<Embed,block_q4_K,uint4>;
        constexpr size_t words = sm72_t_size<15>::words;
        auto * dst = final.reserve<element>(Embed ? size_t(m)*nb : size_t(m/16)*nb*words);
        gpu(cudaMemset(rejected,0,sizeof(int)));
        for (int row = 0; row < m; row += step) {
            const int rows = std::min(step,m-row);
            const size_t n = size_t(rows)*nb;
            const size_t bytes = n*sizeof(block_q4_K);
            require(bool(file.read(reinterpret_cast<char *>(buffer.data()),bytes)),"read "+name);
            if constexpr (Embed) {
                for (size_t i = 0; i < n; ++i) {
                    const auto * h = buffer[i].header;
                    const unsigned a = h[2]&63;
                    require(h[1]==0x01010101u && h[2]==(a|((a>>4)<<6))*0x01010101u &&
                            h[3]==(1u|((a&15u)<<4))*0x01010101u,"nonuniform embedding");
                }
                gpu(cudaMemcpy(dst+size_t(row)*nb,buffer.data(),bytes,cudaMemcpyHostToDevice));
            } else {
                gpu(cudaMemcpy(input,buffer.data(),bytes,cudaMemcpyHostToDevice));
                sm72_t_prepare<15,1,0><<<dim3(rows/64,nb),dim3(32,4)>>>(
                        input,dst+size_t(row/16)*nb*words,nb,rejected);
                gpu(cudaGetLastError());
            }
        }
        int invalid = -1;
        gpu(cudaMemcpy(&invalid,rejected,sizeof(int),cudaMemcpyDeviceToHost));
        require(invalid == 0,"nonuniform affine transform "+name);
        return dst;
    }

    model load() {
        require(std::string(gguf_get_val_str(meta,field("general.architecture",GGUF_TYPE_STRING))) ==
                "muse-glimmer","architecture");
        dimension("block_count",layers);
        dimension("embedding_length",hidden);
        dimension("feed_forward_length",expanded);
        dimension("attention.head_count",heads);
        dimension("attention.head_count_kv",kv_heads);
        dimension("attention.key_length",head_dim);
        dimension("attention.value_length",head_dim);
        dimension("attention.sliding_window",window);
        dimension("rope.dimension_count",head_dim);
        dimension("vocab_size",vocab);
        const auto ix = field("muse-glimmer.attention.sliding_window_pattern",GGUF_TYPE_ARRAY);
        require(gguf_get_arr_n(meta,ix) == layers && gguf_get_arr_type(meta,ix) == GGUF_TYPE_BOOL,"SWA metadata");
        for (int i = 0; i < layers; ++i) {
            require(static_cast<const int8_t *>(gguf_get_arr_data(meta,ix))[i] == (i%4 != 3),"SWA pattern");
        }
        model net{};
        net.eps = scalar("attention.layer_norm_rms_epsilon");
        net.scale = scalar("logit_scale");
        net.cap = scalar("final_logit_softcapping");
        const float base = scalar("rope.freq_base_swa");
        require(net.cap > 0 && net.eps > 0 && net.scale > 0 && base == 500000.0f,"model constants");
        float omega[head_dim/2];
        for (int j = 0; j < head_dim/2; ++j) {
            omega[j] = powf(base,-2.0f*j/head_dim);
        }
        net.freq = final.upload(omega,head_dim/2);
        net.embedding = matrix<true>("token_embd",vocab,hidden);
        net.output = matrix("output",vocab,hidden);
        net.final_norm = gains("output_norm");
        layer w[layers]{};
        for (int i = 0; i < layers; ++i) {
            const std::string b = "blk."+std::to_string(i)+".";
            layer & l = w[i];
            l.q        = matrix(b+"attn_q",channels,hidden);
            l.k        = matrix(b+"attn_k",kv,hidden);
            l.v        = matrix(b+"attn_v",kv,hidden);
            l.gate     = matrix(b+"attn_gate",channels,hidden);
            l.out      = matrix(b+"attn_output",hidden,channels);
            l.up       = matrix(b+"ffn_up",expanded,hidden);
            l.ffn_gate = matrix(b+"ffn_gate",expanded,hidden);
            l.down     = matrix(b+"ffn_down",hidden,expanded);
            l.pre_a    = gains(b+"attn_norm");
            l.post_a   = gains(b+"post_attention_norm");
            l.pre_f    = gains(b+"ffn_norm");
            l.post_f   = gains(b+"post_ffw_norm");
            l.q_norm   = gains(b+"attn_q_norm",head_dim);
            l.k_norm   = gains(b+"attn_k_norm",head_dim);
        }
        net.weights = final.upload(w,layers);
        require(read == 731 && gguf_get_n_tensors(meta) == read,"weight coverage");
        fprintf(stderr,"weights=%d layers=%d resident=%zu\n",read,layers,final.bytes);
        return net;
    }
};
} // namespace mega
