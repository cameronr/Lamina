// tests/server/queue_restart_test.cpp - the control lines during an engine restart: the wait keeps its
// heartbeat and costs no CPU. The engine is an alive()==false, starting()==true stand-in: the window of a
// model load, where take_control used to grant-then-refuse with zero sleep between retries.
//   add_executable(queue_restart_test tests/server/queue_restart_test.cpp)
//   add_test(NAME queue_restart_test COMMAND queue_restart_test)
#include "engine.hpp"

#include <atomic>
#include <cstdio>
#include <ctime>
#include <string>
#include <thread>

using namespace lamina;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

#ifdef _WIN32   // MSVC has no clock_gettime: GetThreadTimes is the same measurement
#define NOMINMAX
#include <windows.h>
double cpu_ms() {   // this thread's own CPU, so wall-clock waiting cannot inflate it
    FILETIME creation, exit_, kernel, user;
    GetThreadTimes(GetCurrentThread(), &creation, &exit_, &kernel, &user);
    const ULARGE_INTEGER k = {kernel.dwLowDateTime, kernel.dwHighDateTime};
    const ULARGE_INTEGER u = {user.dwLowDateTime, user.dwHighDateTime};
    return static_cast<double>(k.QuadPart + u.QuadPart) / 1e4;   // 100 ns units to ms
}
#else
double cpu_ms() {   // this thread's own CPU, so wall-clock waiting cannot inflate it
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
#endif

class Restarting : public LaminaEngine {
public:
    Restarting() : LaminaEngine({}, "", true) {}
    std::atomic<bool> up_{false};
    std::atomic<int> beats_{0};
    bool alive() override { return up_.load(); }
    bool starting() const override { return true; }   // forever mid-restart, until up_ flips
    bool get(Cancel& cancel, Hold& ctl) { return take_control(cancel, 64, ctl, false, [this] { ++beats_; }); }
};

}  // namespace

int main() {
    std::printf("queue restart: waiting through a model load sleeps and beats\n");
    Restarting eng;
    Cancel cancel;
    Hold ctl;
    bool got = false;
    double cpu0 = 0.0, cpu1 = 0.0;
    std::thread waiter([&] {
        cpu0 = cpu_ms();
        got = eng.get(cancel, ctl);
        cpu1 = cpu_ms();
    });
    std::this_thread::sleep_for(std::chrono::seconds(11));   // one full beat period of restart window
    const int beats = eng.beats_.load();
    eng.up_.store(true);   // the engine is back: the line takes whoever asked
    waiter.join();
    check(got, "the request completes when the engine is back");
    check(static_cast<bool>(ctl), "and it holds the control lines on the way out");
    check(beats >= 1, "and it kept its ~10 s heartbeat through the restart");
    std::printf("  %-78s %.0f ms\n", "CPU the wait cost over 11 s (must stay a sleep, not a spin)", cpu1 - cpu0);
    check(cpu1 - cpu0 < 150.0, "and the retry loop slept instead of re-joining instantly");
    std::printf("%s\n", g_fail ? "FAILURES" : "all ok");
    return g_fail ? 1 : 0;
}
