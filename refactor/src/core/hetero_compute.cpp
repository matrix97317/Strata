#include "strata2/core/hetero_compute.hpp"
#include <cuda_runtime.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <unordered_map>
#include <functional>
#include <queue>
#include <atomic>
#include <chrono>
#include <stdexcept>

namespace strata2::core {

// ------------------------------------------------------------
// DoorbellScheduler: CPU worker pool + GPU stream, flag A/B sync
// ------------------------------------------------------------
class DoorbellScheduler : public IHeteroScheduler {
public:
    explicit DoorbellScheduler(const SchedulerConfig& cfg)
        : cfg_(cfg), next_id_(1), running_(true)
    {
        cudaStreamCreate(&gpu_stream_);
        set_cpu_workers(cfg.cpu_workers);
    }

    ~DoorbellScheduler() override {
        {
            std::unique_lock<std::mutex> lk(mu_);
            running_ = false;
            cv_.notify_all();
        }
        for (auto& t : workers_) if (t.joinable()) t.join();
        cudaStreamDestroy(gpu_stream_);
    }

    uint64_t submit(const ComputeTask& task) override {
        uint64_t id = next_id_++;
        bool use_gpu = decide_gpu(task);
        {
            std::lock_guard<std::mutex> lk(done_mu_);
            done_map_[id] = false;
        }
        if (use_gpu && task.gpu_fn) {
            // GPU path: run on our stream, mark done via callback
            auto t0 = std::chrono::steady_clock::now();
            task.gpu_fn(gpu_stream_);
            // Record event to know when done
            cudaEvent_t ev;
            cudaEventCreate(&ev);
            cudaEventRecord(ev, gpu_stream_);
            // Poll in a detached thread (lightweight for now)
            uint64_t cap_id = id;
            std::thread([this, ev, cap_id, t0]() {
                cudaEventSynchronize(ev);
                cudaEventDestroy(ev);
                double ms = std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                {
                    std::lock_guard<std::mutex> lk(stats_mu_);
                    stats_.gpu_tasks++;
                    stats_.gpu_ms += ms;
                }
                mark_done(cap_id);
            }).detach();
        } else if (task.cpu_fn) {
            // CPU path: enqueue to worker pool
            uint64_t cap_id = id;
            auto fn = task.cpu_fn;
            auto t0 = std::chrono::steady_clock::now();
            {
                std::unique_lock<std::mutex> lk(mu_);
                q_.push([this, fn, cap_id, t0]() {
                    fn();
                    double ms = std::chrono::duration<double,std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    {
                        std::lock_guard<std::mutex> lk2(stats_mu_);
                        stats_.cpu_tasks++;
                        stats_.cpu_ms += ms;
                    }
                    mark_done(cap_id);
                });
            }
            cv_.notify_one();
        } else {
            mark_done(id);
        }
        return id;
    }

    void submit_batch(const std::vector<ComputeTask>& tasks,
                      std::vector<uint64_t>& out_ids) override {
        out_ids.clear();
        out_ids.reserve(tasks.size());
        for (auto& t : tasks) out_ids.push_back(submit(t));
    }

    void wait(uint64_t task_id) override {
        while (true) {
            {
                std::lock_guard<std::mutex> lk(done_mu_);
                auto it = done_map_.find(task_id);
                if (it == done_map_.end() || it->second) return;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
    }

    void wait_all() override {
        while (true) {
            bool all_done = true;
            {
                std::lock_guard<std::mutex> lk(done_mu_);
                for (auto& [id, done] : done_map_)
                    if (!done) { all_done = false; break; }
            }
            if (all_done) return;
            std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
    }

    void set_cpu_workers(int n) override {
        // stop existing workers
        {
            std::unique_lock<std::mutex> lk(mu_);
            running_ = false;
            cv_.notify_all();
        }
        for (auto& t : workers_) if (t.joinable()) t.join();
        workers_.clear();
        running_ = true;
        for (int i = 0; i < n; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    void set_pcie_fraction(float frac) override {
        cfg_.pcie_fraction = frac;
    }

    SchedulerStats stats() const override {
        std::lock_guard<std::mutex> lk(stats_mu_);
        return stats_;
    }

    void reset_stats() override {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_ = {};
    }

private:
    bool decide_gpu(const ComputeTask& task) const {
        if (task.preferred == DeviceType::GPU) return true;
        if (task.preferred == DeviceType::CPU) return false;
        // ANY: use gpu_fn if available, else cpu_fn
        return task.gpu_fn != nullptr;
    }

    void mark_done(uint64_t id) {
        std::lock_guard<std::mutex> lk(done_mu_);
        done_map_[id] = true;
    }

    void worker_loop() {
        while (true) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]{ return !running_ || !q_.empty(); });
                if (!running_ && q_.empty()) return;
                fn = std::move(q_.front()); q_.pop();
            }
            fn();
        }
    }

    SchedulerConfig cfg_;
    cudaStream_t    gpu_stream_;
    std::atomic<uint64_t> next_id_;
    std::atomic<bool>     running_;

    std::mutex              mu_;
    std::condition_variable cv_;
    std::queue<std::function<void()>> q_;
    std::vector<std::thread> workers_;

    std::mutex done_mu_;
    std::unordered_map<uint64_t, bool> done_map_;

    mutable std::mutex stats_mu_;
    SchedulerStats     stats_;
};

std::unique_ptr<IHeteroScheduler> make_hetero_scheduler(const SchedulerConfig& cfg) {
    return std::make_unique<DoorbellScheduler>(cfg);
}

} // namespace strata2::core
