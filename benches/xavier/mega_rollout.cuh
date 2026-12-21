// Greedy, fixed-length, single-sequence decoding. Count only predictions
// after the first token selected during the unmeasured prompt pass.
#pragma once

namespace mega {

static void rollout(pass p, int first, int sms, bool profile, cudaStream_t s, const std::string & output) {
    constexpr int n = rollout_steps;
    const int start = p.position;
    require(p.rows == 1 && start+n < p.capacity && !p.output && first >= 0 && first < vocab,"rollout extent");
    allocations buffers;
    feedback seed{};
    seed.ids[0] = first;
    p.output = buffers.reserve<feedback>(1);
    layer weights[layers];
    gpu(cudaMemcpy(weights,p.net.weights,sizeof(weights),cudaMemcpyDeviceToHost));
    graph_owner graph(p,s,0,weights);
    const approach paths[] = {{"tuned",nullptr,0,0,0,0,&graph},make_mega<3,true>("mega3",sms)};
    std::vector<unsigned char> prefix(size_t(2)*layers*p.capacity*kv*sizeof(half));
    gpu(cudaMemcpy(prefix.data(),p.cache,prefix.size(),cudaMemcpyDeviceToHost));

    const auto reset = [&](bool alternate_fill = false) {
        // WMMA reads whole tiles, so masked values must stay finite. Vary
        // the fill on the device checks to expose missed elements and
        // dependencies on future rows even when all paths share a kernel.
        // Leave both the committed prefix and the guard rows untouched.
        const int fill = alternate_fill ? 0x3c : 0x5a;
        gpu(cudaMemset2DAsync(p.cache+start*kv,p.capacity*kv*sizeof(half),fill,
                              n*kv*sizeof(half),2*layers,s));
        gpu(cudaMemsetAsync(p.tmp,0,sizeof(scratch),s));
        gpu(cudaMemsetAsync(p.tmp->logits,0xff,sizeof(p.tmp->logits),s));
        gpu(cudaMemcpyAsync(p.output,&seed,sizeof(seed),cudaMemcpyHostToDevice,s));
        gpu(cudaStreamSynchronize(s));
    };

    // First evaluate with explicit positions and input IDs from the host.
    // Compare every vocabulary score at every step, not just the last ID.
    feedback reference = seed;
    std::vector<float> scores(size_t(n)*vocab);
    std::vector<float> row(vocab);
    int * token = buffers.reserve<int>(1);
    result expected;
    for (int k = -1; k < 2; ++k) {
        reset(k >= 0);
        pass ref = p;
        ref.output = nullptr;
        ref.ids = token;
        for (int j = 0; j < n; ++j) {
            if (k < 0) {
                ref.position = start+j;
                gpu(cudaMemcpyAsync(token,&reference.ids[j],sizeof(int),cudaMemcpyHostToDevice,s));
                tuned(ref,weights,s);
                gpu(cudaGetLastError());
            } else {
                paths[k].launch(p,s);
            }
            auto * target = scores.data()+size_t(j)*vocab;
            gpu(cudaMemcpyAsync(row.data(),p.tmp->logits,vocab*sizeof(float),cudaMemcpyDeviceToHost,s));
            gpu(cudaStreamSynchronize(s));
            if (k < 0) {
                require(std::all_of(row.begin(),row.end(),[](float v){return std::isfinite(v);}),"reference logits");
                std::copy(row.begin(),row.end(),target);
                reference.ids[++reference.count] = int(std::max_element(row.begin(),row.end())-row.begin());
            } else {
                require(!memcmp(target,row.data(),vocab*sizeof(float)),"rollout logits");
            }
        }
        auto current = read_back(p,prefix,n);
        if (k < 0) {
            expected = std::move(current);
        } else {
            feedback check;
            gpu(cudaMemcpy(&check,p.output,sizeof(check),cudaMemcpyDeviceToHost));
            require(check.count==n && std::equal(reference.ids,reference.ids+n+1,check.ids),"rollout IDs");
            compare(current,expected);
            fprintf(stderr,"rollout path=%s steps=%d logits=%zu kv_planes=%d first=%d last=%d\n",
                    paths[k].name,n,scores.size(),2*layers,first,check.ids[n]);
        }
    }
    if (!output.empty()) {
        const auto path = output+".ids";
        require(!std::ifstream(path).good(),"refuse to overwrite rollout");
        std::ofstream f(path);
        for (int id : reference.ids) {
            f << id << '\n';
        }
        f.close();
        require(bool(f),"save rollout");
    }

    // The streaming control also feeds the next token on the GPU but waits
    // for its ID after every step. Bulk mode performs one final read only.
    int * ids;
    gpu(cudaMallocHost(&ids,n*sizeof(int)));
    cudaEvent_t a,b;
    gpu(cudaEventCreate(&a));
    gpu(cudaEventCreate(&b));
    constexpr int cases = 4;
    const int rounds = profile ? 1 : 4;
    std::vector<double> timings[cases], events[cases];
    if (profile) {
        gpu(cudaProfilerStart());
    }
    for (int i = 0; i < rounds; ++i) {
        for (int j = 0; j < cases; ++j) {
            // Counterbalance order and the immediately preceding path.
            constexpr int order[] = {0,1,3,2};
            const int slot = (i+order[j])%cases;
            const auto & v = paths[slot%2];
            const bool streaming = slot >= 2;
            reset();
            const auto label = std::string(v.name)+(streaming ? "_stream" : "_bulk");
            if (profile) {
                nvtxRangePushA(label.c_str());
            }
            const auto t = clock_type::now();
            gpu(cudaEventRecord(a,s));
            for (int l = 0; l < n; ++l) {
                v.launch(p,s);
                if (streaming) {
                    gpu(cudaMemcpyAsync(ids+l,p.tmp->best,sizeof(int),cudaMemcpyDeviceToHost,s));
                    if (l+1 < n) {
                        gpu(cudaStreamSynchronize(s));
                    }
                }
            }
            if (!streaming) {
                gpu(cudaMemcpyAsync(ids,p.output->ids+1,n*sizeof(int),cudaMemcpyDeviceToHost,s));
            }
            gpu(cudaEventRecord(b,s));
            gpu(cudaEventSynchronize(b));
            const auto end = clock_type::now();
            if (profile) {
                nvtxRangePop();
            }
            float ms;
            gpu(cudaEventElapsedTime(&ms,a,b));
            timings[slot].push_back(std::chrono::duration<double,std::milli>(end-t).count());
            events[slot].push_back(ms);
            require(std::equal(reference.ids+1,reference.ids+n+1,ids),"timed predictions");
            compare(read_back(p,prefix,n),expected);
            fprintf(stderr,"round path=%s index=%d wall_ms=%.6f gpu_ms=%.6f\n",
                    label.c_str(),i,timings[slot].back(),ms);
        }
    }
    if (profile) {
        gpu(cudaProfilerStop());
    }
    puts("path,mode,prefix,tokens,grid,registers,local_bytes,repeats,gpu_ms,median_ms,min_ms,max_ms,tps");
    for (int j = 0; j < cases; ++j) {
        const auto & v = paths[j%2];
        const auto mid = [&](std::vector<double> & x) {
            std::sort(x.begin(),x.end());
            return (x[(rounds-1)/2]+x[rounds/2])*0.5;
        };
        auto & w = timings[j];
        const double elapsed = mid(w);
        printf("%s,%s,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",v.name,
               j < 2 ? "bulk" : "stream",start,n,v.grid,v.registers,v.local,rounds,
               mid(events[j]),elapsed,w.front(),w.back(),n*1000./elapsed);
    }
    gpu(cudaFreeHost(ids));
    gpu(cudaEventDestroy(a));
    gpu(cudaEventDestroy(b));
}

} // namespace mega
