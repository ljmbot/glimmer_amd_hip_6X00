// Fake idle-miner library for bridge tests. Implements the
// pm_api.h surface with controllable behaviour via environment:
//   FAKE_MINER_MODE = ok | refuse | undrained | fail
//     ok        pm_pause drains immediately (0)
//     refuse    pm_start_ex returns -1
//     undrained pm_pause returns -1 (never drains)
//     fail      pm_pause returns 1 (drained but failed)
// Records calls to FAKE_MINER_LOG (one line per call) so the
// driver can assert on them.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static std::string g_mode;
static std::string g_last_args;
static uint64_t g_big[4];
static uint64_t g_small = 0, g_small_bytes = 0;
static bool g_started = false;
static int g_pause_calls = 0;

static void log_call(const char* what) {
    const char* path = std::getenv("FAKE_MINER_LOG");
    if (!path || !*path) return;
    FILE* f = fopen(path, "a");
    if (!f) return;
    fprintf(f, "%s\n", what);
    fclose(f);
}

static std::string mode() {
    const char* m = std::getenv("FAKE_MINER_MODE");
    return (m && *m) ? m : "ok";
}

extern "C" int pm_start_ex(const uint64_t big[4], uint64_t small, uint64_t small_bytes,
                           const char* args) {
    g_mode = mode();
    char buf[1024];
    if (g_mode == "refuse") {
        log_call("pm_start_ex:refuse");
        return -1;
    }
    if (g_started) {
        bool same = (small == g_small && small_bytes == g_small_bytes &&
                     std::memcmp(big, g_big, sizeof g_big) == 0 &&
                     (args ? args : "") == g_last_args);
        log_call(same ? "pm_start_ex:again-same" : "pm_start_ex:again-different");
        return same ? 0 : -1;
    }
    std::memcpy(g_big, big, sizeof g_big);
    g_small = small;
    g_small_bytes = small_bytes;
    g_last_args = args ? args : "";
    g_started = true;
    snprintf(buf, sizeof buf, "pm_start_ex:ok big0=%llu small=%llu bytes=%llu args_len=%zu",
             (unsigned long long)big[0], (unsigned long long)small,
             (unsigned long long)small_bytes, g_last_args.size());
    log_call(buf);
    return 0;
}

extern "C" int pm_start(const uint64_t big[4], uint64_t small, uint64_t small_bytes) {
    return pm_start_ex(big, small, small_bytes, nullptr);
}

extern "C" int pm_pause(int timeout_ms) {
    ++g_pause_calls;
    char buf[256];
    snprintf(buf, sizeof buf, "pm_pause:%d", timeout_ms);
    log_call(buf);
    const std::string m = mode();
    if (m == "undrained") return -1;
    if (m == "fail") return 1;
    // A drained pause makes the fake restartable, like a real
    // miner's worker parked in pm_wait_resume.
    g_started = false;
    return 0;
}
