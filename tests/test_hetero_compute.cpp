// tests/test_hetero_compute.cpp — TDD: IHeteroScheduler CPU/GPU 调度
#include <gtest/gtest.h>
#include "strata2/core/hetero_compute.hpp"
#include <atomic>
#include <chrono>
#include <thread>

using namespace strata2::core;

class HeteroComputeTest : public ::testing::Test {
protected:
    void SetUp() override {
        SchedulerConfig cfg;
        cfg.cpu_workers   = 4;
        cfg.pcie_fraction = 0.5f;
        sched = make_hetero_scheduler(cfg);
    }
    std::unique_ptr<IHeteroScheduler> sched;
};

TEST_F(HeteroComputeTest, CpuTaskExecutes) {
    std::atomic<bool> ran{false};
    ComputeTask task;
    task.name     = "cpu_task";
    task.preferred = DeviceType::CPU;
    task.cpu_fn   = [&ran]() { ran = true; };

    auto id = sched->submit(task);
    sched->wait(id);
    EXPECT_TRUE(ran);
}

TEST_F(HeteroComputeTest, GpuTaskExecutes) {
    std::atomic<bool> ran{false};
    ComputeTask task;
    task.name      = "gpu_task";
    task.preferred = DeviceType::GPU;
    task.gpu_fn    = [&ran](void* /*stream*/) { ran = true; };

    auto id = sched->submit(task);
    sched->wait(id);
    EXPECT_TRUE(ran);
}

TEST_F(HeteroComputeTest, BatchSubmitAll) {
    const int N = 8;
    std::atomic<int> count{0};
    std::vector<ComputeTask> tasks(N);
    for (int i = 0; i < N; ++i) {
        tasks[i].name      = "batch_" + std::to_string(i);
        tasks[i].preferred = DeviceType::CPU;
        tasks[i].cpu_fn    = [&count]() { count++; };
    }
    std::vector<uint64_t> ids;
    sched->submit_batch(tasks, ids);
    EXPECT_EQ((int)ids.size(), N);
    sched->wait_all();
    EXPECT_EQ(count.load(), N);
}

TEST_F(HeteroComputeTest, StatsCountTasks) {
    sched->reset_stats();
    ComputeTask cpu_task, gpu_task;
    cpu_task.preferred = DeviceType::CPU;
    cpu_task.cpu_fn    = [](){};
    gpu_task.preferred = DeviceType::GPU;
    gpu_task.gpu_fn    = [](void*){};

    auto id1 = sched->submit(cpu_task);
    auto id2 = sched->submit(gpu_task);
    sched->wait(id1); sched->wait(id2);

    auto s = sched->stats();
    EXPECT_GE(s.cpu_tasks, 1u);
    EXPECT_GE(s.gpu_tasks, 1u);
}

TEST_F(HeteroComputeTest, AnyPreferenceUsesGpuFnIfAvailable) {
    std::atomic<bool> gpu_ran{false}, cpu_ran{false};
    ComputeTask task;
    task.preferred = DeviceType::ANY;
    task.gpu_fn    = [&gpu_ran](void*) { gpu_ran = true; };
    task.cpu_fn    = [&cpu_ran]()      { cpu_ran = true; };

    auto id = sched->submit(task);
    sched->wait(id);
    // ANY with gpu_fn available should prefer GPU
    EXPECT_TRUE(gpu_ran);
    EXPECT_FALSE(cpu_ran);
}
