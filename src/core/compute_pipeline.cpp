#include "strata2/core/compute_pipeline.hpp"
#include <cuda_runtime.h>
#include <chrono>

namespace strata2::core {

struct ComputePipeline::Impl {
    PipelineConfig             cfg;
    std::vector<PipelineStage> stages;
    PipelineProfile            profile;
    std::vector<void*>         stage_bufs;
    std::vector<cudaStream_t>  streams;

    explicit Impl(const PipelineConfig& c) : cfg(c) {
        for (int i = 0; i < c.n_cuda_streams; ++i) {
            cudaStream_t s;
            cudaStreamCreate(&s);
            streams.push_back(s);
        }
    }
    ~Impl() {
        free_staging();
        for (auto s : streams) cudaStreamDestroy(s);
    }
    void free_staging() {
        for (auto p : stage_bufs) if (p) cudaFree(p);
        stage_bufs.clear();
    }
    bool alloc_staging(std::string& err) {
        free_staging();
        for (size_t i = 0; i + 1 < stages.size(); ++i) {
            void* p = nullptr;
            if (cudaMalloc(&p, stages[i].output_bytes) != cudaSuccess) {
                err = "cudaMalloc failed for pipeline stage " + stages[i].name;
                return false;
            }
            stage_bufs.push_back(p);
        }
        return true;
    }
};

ComputePipeline::ComputePipeline(const PipelineConfig& cfg)
    : impl_(std::make_unique<Impl>(cfg)) {}
ComputePipeline::~ComputePipeline() = default;

ComputePipeline& ComputePipeline::add(const PipelineStage& stage) {
    impl_->stages.push_back(stage);
    return *this;
}

bool ComputePipeline::run(void* initial_input, void* final_output,
                          std::string& err) {
    auto& stages = impl_->stages;
    if (stages.empty()) return true;
    if (!impl_->alloc_staging(err)) return false;

    impl_->profile.stage_names.clear();
    impl_->profile.stage_ms.clear();
    impl_->profile.total_ms = 0;

    auto wall = std::chrono::steady_clock::now();

    for (size_t i = 0; i < stages.size(); ++i) {
        void* in  = (i == 0) ? initial_input : impl_->stage_bufs[i - 1];
        void* out = (i + 1 == stages.size()) ? final_output : impl_->stage_bufs[i];
        int   si  = (stages[i].can_overlap_prev && i > 0)
                    ? (int)(i % impl_->streams.size()) : 0;
        auto t0 = std::chrono::steady_clock::now();

        if (stages[i].can_overlap_prev && i > 0) {
            cudaEvent_t ev;
            cudaEventCreate(&ev);
            cudaEventRecord(ev, impl_->streams[(i - 1) % impl_->streams.size()]);
            cudaStreamWaitEvent(impl_->streams[si], ev, 0);
            cudaEventDestroy(ev);
        }
        void* st = stages[i].is_io_stage ? nullptr : (void*)impl_->streams[si];
        stages[i].fn(in, out, st);

        if (i + 1 < stages.size() && !stages[i + 1].can_overlap_prev)
            cudaStreamSynchronize(impl_->streams[si]);

        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        impl_->profile.stage_names.push_back(stages[i].name);
        impl_->profile.stage_ms.push_back(ms);
    }
    for (auto s : impl_->streams) cudaStreamSynchronize(s);
    impl_->profile.total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wall).count();
    return true;
}

const PipelineProfile& ComputePipeline::last_profile() const { return impl_->profile; }
void ComputePipeline::clear() { impl_->stages.clear(); impl_->free_staging(); }
int  ComputePipeline::stage_count() const { return (int)impl_->stages.size(); }

} // namespace strata2::core
