// tests/host/test_metrics.cpp
#include "hexcore/host/metrics.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <thread>

using namespace hexcore::host;

namespace {
int g_failures = 0;
int g_checks = 0;

void expect(bool cond, const std::string& msg) {
    g_checks++;
    if (!cond) {
        g_failures++;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

void expect_near(double actual, double expected, double tol, const std::string& msg) {
    g_checks++;
    if (std::abs(actual - expected) > tol) {
        g_failures++;
        std::fprintf(stderr, "FAIL: %s -- expected ~%f, got %f\n", msg.c_str(), expected, actual);
    }
}
} // namespace

int main() {
    // --- hit rate ---
    {
        MetricsCollector m;
        expect_near(m.hit_rate(), 0.0, 1e-9, "hit_rate is 0.0 with no accesses (not NaN)");
        m.record_cache_hit();
        m.record_cache_hit();
        m.record_cache_hit();
        m.record_cache_miss();
        expect(m.cache_hits() == 3, "3 hits recorded");
        expect(m.cache_misses() == 1, "1 miss recorded");
        expect_near(m.hit_rate(), 0.75, 1e-9, "hit_rate = 3/4 = 0.75");
    }

    // --- active block gauge ---
    {
        MetricsCollector m;
        expect(m.active_block_count() == 0, "starts at 0");
        m.set_active_block_count(100);
        expect(m.active_block_count() == 100, "set to 100");
        m.increment_active_blocks(5);
        expect(m.active_block_count() == 105, "incremented to 105");
        m.increment_active_blocks(-10);
        expect(m.active_block_count() == 95, "decremented to 95 (gauge, can go down)");
    }

    // --- allocation latency ---
    {
        MetricsCollector m;
        expect(m.allocation_count() == 0, "no samples yet");
        expect_near(m.avg_allocation_latency_us(), 0.0, 1e-9, "avg is 0 with no samples");

        m.record_allocation_latency(std::chrono::microseconds(10));
        m.record_allocation_latency(std::chrono::microseconds(20));
        m.record_allocation_latency(std::chrono::microseconds(30));
        expect(m.allocation_count() == 3, "3 samples recorded");
        expect_near(m.avg_allocation_latency_us(), 20.0, 1e-6, "avg = (10+20+30)/3 = 20us");
        expect_near(m.min_allocation_latency_us(), 10.0, 1e-6, "min = 10us");
        expect_near(m.max_allocation_latency_us(), 30.0, 1e-6, "max = 30us");
    }

    // --- ScopedTimer records on scope exit, even without an explicit call ---
    {
        MetricsCollector m;
        {
            MetricsCollector::ScopedTimer timer(m);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        expect(m.allocation_count() == 1, "ScopedTimer recorded exactly one sample");
        expect(m.avg_allocation_latency_us() >= 1000.0, "recorded latency reflects the ~2ms sleep");
    }

    // --- reset ---
    {
        MetricsCollector m;
        m.record_cache_hit();
        m.set_active_block_count(42);
        m.record_allocation_latency(std::chrono::microseconds(5));
        m.reset();
        expect(m.cache_hits() == 0, "hits reset to 0");
        expect(m.active_block_count() == 0, "gauge reset to 0");
        expect(m.allocation_count() == 0, "latency samples reset to 0");
        expect_near(m.hit_rate(), 0.0, 1e-9, "hit_rate back to 0.0 after reset");
    }

    // --- to_string doesn't crash and contains expected fields ---
    {
        MetricsCollector m;
        m.record_cache_hit();
        m.set_active_block_count(7);
        std::string s = m.to_string();
        expect(s.find("hit_rate=") != std::string::npos, "to_string contains hit_rate");
        expect(s.find("active_blocks=7") != std::string::npos, "to_string contains active_blocks=7");
    }

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "%d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
