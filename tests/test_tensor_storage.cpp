// tests/test_tensor_storage.cpp — TDD: ITensorStorage 分配和查询
#include <gtest/gtest.h>
#include "strata2/core/tensor_storage.hpp"
#include <cuda_runtime.h>

using namespace strata2::core;

class TensorStorageTest : public ::testing::Test {
protected:
    void SetUp() override {
        StorageConfig cfg;
        cfg.vram_budget_bytes   = 256ull << 20;  // 256 MiB test budget
        cfg.pinned_budget_bytes = 128ull << 20;
        storage = make_tensor_storage(cfg);
    }
    std::unique_ptr<ITensorStorage> storage;
};

TEST_F(TensorStorageTest, AllocateSmallVram) {
    TensorDescriptor desc;
    desc.name          = "test.weight";
    desc.bytes         = 4 * 1024 * 1024;  // 4 MiB
    desc.preferred_loc = TensorLocation::VRAM;
    desc.min_loc       = TensorLocation::PagedRAM;

    auto h = storage->allocate(desc);
    EXPECT_NE(h.ptr, nullptr);
    EXPECT_EQ(h.bytes, desc.bytes);
    EXPECT_TRUE(h.location == TensorLocation::VRAM ||
                h.location == TensorLocation::PinnedRAM ||
                h.location == TensorLocation::PagedRAM);
}

TEST_F(TensorStorageTest, QueryAfterAllocate) {
    TensorDescriptor desc;
    desc.name  = "query.test";
    desc.bytes = 1 << 20;
    desc.preferred_loc = TensorLocation::PagedRAM;
    desc.min_loc       = TensorLocation::PagedRAM;

    storage->allocate(desc);
    const TensorHandle* h = storage->query("query.test");
    ASSERT_NE(h, nullptr);
    EXPECT_EQ(h->bytes, desc.bytes);
    EXPECT_NE(h->ptr, nullptr);
}

TEST_F(TensorStorageTest, QueryMissingReturnsNull) {
    EXPECT_EQ(storage->query("does.not.exist"), nullptr);
}

TEST_F(TensorStorageTest, FreeReducesBytesAt) {
    TensorDescriptor desc;
    desc.name  = "free.test";
    desc.bytes = 2 << 20;
    desc.preferred_loc = TensorLocation::PagedRAM;
    desc.min_loc       = TensorLocation::PagedRAM;

    auto h = storage->allocate(desc);
    uint64_t before = storage->bytes_at(h.location);
    storage->free("free.test");
    uint64_t after = storage->bytes_at(h.location);
    EXPECT_LT(after, before);
    EXPECT_EQ(storage->query("free.test"), nullptr);
}

TEST_F(TensorStorageTest, LocationNameStrings) {
    EXPECT_STREQ(location_name(TensorLocation::VRAM),      "VRAM");
    EXPECT_STREQ(location_name(TensorLocation::PinnedRAM), "PinnedRAM");
    EXPECT_STREQ(location_name(TensorLocation::MappedSSD), "MappedSSD");
}

TEST_F(TensorStorageTest, MultipleAllocations) {
    for (int i = 0; i < 8; ++i) {
        TensorDescriptor desc;
        desc.name  = "batch." + std::to_string(i);
        desc.bytes = 1 << 20;
        desc.preferred_loc = TensorLocation::PagedRAM;
        desc.min_loc       = TensorLocation::PagedRAM;
        auto h = storage->allocate(desc);
        EXPECT_NE(h.ptr, nullptr);
    }
    EXPECT_GE(storage->count_at(TensorLocation::PagedRAM), 8u);
}
