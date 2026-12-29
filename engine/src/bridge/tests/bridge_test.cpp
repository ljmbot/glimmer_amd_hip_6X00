// Bridge test driver: exercises IdleBridge against the fake
// idle-miner library (fake_miner.cpp). Build:
//   g++ -std=c++20 -I../../include -I../tests \
//       bridge_test.cpp ../idle_bridge.cpp fake_miner.cpp -ldl -o bridge_test
// (fake_miner.cpp is built as a shared lib by the build script.)
#include "strata/bridge/idle_bridge.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

using strata::bridge::IdleBridge;
using strata::bridge::IdleResult;

static int failures = 0;

#define CHECK(cond, what) do { \
    if (!(cond)) { std::cerr << "FAIL: " << what << "\n"; ++failures; } \
    else { std::cout << "PASS: " << what << "\n"; } \
} while (0)

static std::string read_log(const std::string& path) {
    std::ifstream in(path);
    std::string out, line;
    while (std::getline(in, line)) out += line + "\n";
    return out;
}

static void set_env(const char* k, const char* v) {
    if (v) ::setenv(k, v, 1); else ::unsetenv(k);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <fake_miner.so>\n";
        return 2;
    }
    const std::string lib = argv[1];
    const std::string log = "/tmp/idle_bridge_test.log";
    std::remove(log.c_str());
    set_env("FAKE_MINER_LOG", log.c_str());

    uint64_t big[4] = {0x100000000000ULL, 0x200000000000ULL, 0x300000000000ULL, 0x400000000000ULL};
    const uint64_t small = 0x500000000000ULL;
    const uint64_t small_bytes = 256ull << 20;

    // 1. load a missing library -> LoadError
    {
        IdleBridge b;
        CHECK(b.load("/nonexistent/libidle.so") == IdleResult::LoadError, "load missing -> LoadError");
        CHECK(b.start(big, small, small_bytes, "host=x") == IdleResult::NotLoaded, "start before load -> NotLoaded");
        CHECK(b.pause(1000) == IdleResult::NotLoaded, "pause before load -> NotLoaded");
    }
    // 2. happy path: start, pause drains
    set_env("FAKE_MINER_MODE", "ok");
    {
        IdleBridge b;
        std::string err;
        CHECK(b.load(lib, &err) == IdleResult::Ok, "load fake library");
        CHECK(b.loaded(), "loaded() true");
        CHECK(b.start(big, small, small_bytes, "host=127.0.0.1 port=1234 worker=w wallet=bc1q") == IdleResult::Ok,
              "start ok");
        CHECK(b.pause(10000) == IdleResult::Ok, "pause drains (0)");
        const std::string logtxt = read_log(log);
        CHECK(logtxt.find("pm_start_ex:ok") != std::string::npos, "fake saw start");
        CHECK(logtxt.find("pm_pause:10000") != std::string::npos, "fake saw pause timeout");
    }
    // 3. second start with same args ok, different args refused
    {
        IdleBridge b;
        CHECK(b.load(lib) == IdleResult::Ok, "reload");
        CHECK(b.start(big, small, small_bytes, "host=127.0.0.1 port=1234 worker=w wallet=bc1q") == IdleResult::Ok,
              "start again same args");
        CHECK(b.start(big, small, small_bytes, "host=other port=9999 worker=w wallet=bc1q") == IdleResult::Refused,
              "start different args refused");
        CHECK(b.start(big, small + 4096, small_bytes, "host=127.0.0.1 port=1234 worker=w wallet=bc1q") == IdleResult::Refused,
              "start different memory refused");
        CHECK(b.pause(10000) == IdleResult::Ok, "pause after refusals");
    }
    // 4. refuse mode
    set_env("FAKE_MINER_MODE", "refuse");
    {
        IdleBridge b;
        CHECK(b.load(lib) == IdleResult::Ok, "load refuse-mode");
        CHECK(b.start(big, small, small_bytes, "host=x") == IdleResult::Refused, "refuse mode -> Refused");
    }
    // 5. undrained: pause returns -1
    set_env("FAKE_MINER_MODE", "undrained");
    {
        IdleBridge b;
        CHECK(b.load(lib) == IdleResult::Ok, "load undrained-mode");
        CHECK(b.start(big, small, small_bytes, "host=x") == IdleResult::Ok, "start undrained-mode");
        CHECK(b.pause(5000) == IdleResult::NotDrained, "undrained -> NotDrained");
    }
    // 6. fail mode: pause returns 1
    set_env("FAKE_MINER_MODE", "fail");
    {
        IdleBridge b;
        CHECK(b.load(lib) == IdleResult::Ok, "load fail-mode");
        CHECK(b.start(big, small, small_bytes, "host=x") == IdleResult::Ok, "start fail-mode");
        CHECK(b.pause(5000) == IdleResult::DrainedFailed, "fail -> DrainedFailed");
    }
    // 7. args string is passed verbatim (no truncation of the wallet).
    // Pause first so the fake's started state resets (a drained
    // pause makes it restartable, like a real miner).
    set_env("FAKE_MINER_MODE", "ok");
    {
        IdleBridge b;
        CHECK(b.load(lib) == IdleResult::Ok, "load args check");
        CHECK(b.pause(10000) == IdleResult::Ok, "pause resets fake state");
        CHECK(b.start(big, small, small_bytes, "host=h port=8610 worker=idle wallet=bc1qs7n4tmcqgp0gkjf6g7g804jnxa5247l4x2yu35 log_level=status") == IdleResult::Ok,
              "start with full args");
    }
    if (failures) {
        std::cerr << failures << " bridge test(s) FAILED\n";
        return 1;
    }
    std::cout << "ALL BRIDGE TESTS PASSED\n";
    return 0;
}
