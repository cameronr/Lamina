// tests/server/queue_slot_test.cpp - the batch-slot line: a freed slot must reach the waiter at its front even
// while the control lines are busy, and the waiters behind must sleep while they cannot claim, never spin.
//   add_executable(queue_slot_test tests/server/queue_slot_test.cpp)
//   add_test(NAME queue_slot_test COMMAND queue_slot_test)
#include "engine.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace lamina;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

double cpu_ms() {   // this thread's own CPU, so sleeping in a wait cannot inflate it
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

double wall() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

class Slots : public LaminaEngine {
public:
    Slots() : LaminaEngine({}, "", true) {}
    bool alive() override { return true; }

    void open(int n) { test_open_slots(n); }
    void give_back(int b) { test_free_slot(b); }
    bool hold_lines(Cancel& cancel, Hold& lines) { return take_control(cancel, 10, lines, false, [] {}); }

    // one waiter's whole stay in the slot line: the slot it claimed, when it came back, and the CPU its thread spent
    bool get_slot(int& slot, double& cpu, double& until) {
        Cancel cancel;
        cancel.queue_deadline = mono() + 120.0;   // generous: a wait that would hit it has already failed
        std::optional<int> s;
        Hold ctl;   // the wait's own lines: empty, as a promoted request's are after it gave them back
        const double c0 = cpu_ms();
        bool got = false;
        try {
            got = wait_for_slot(cancel, ctl, std::vector<int32_t>(10, 1), s, [] {}, [] {});
        } catch (const std::exception& e) {
            std::printf("  a waiter ended in error: %s\n", e.what());
        }
        cpu = cpu_ms() - c0;
        until = wall();
        if (got) slot = *s;
        return got;
    }
};

}  // namespace

int main() {
    std::printf("slot line: a freed slot goes to the front, and the line sleeps behind it\n");
    Slots eng;
    eng.open(2);

    // the control lines are busy, as during a long prompt read, and they will stay that way for the window
    Cancel holder;
    Hold lines;
    check(eng.hold_lines(holder, lines), "the control lines are busy");

    // two waiters take the two free slots right away (claiming never needs the control lines)
    int s0 = -1, s1 = -1;
    double c = 0.0, u = 0.0;
    const bool got0 = eng.get_slot(s0, c, u);
    const bool got1 = eng.get_slot(s1, c, u);
    check(got0 && got1 && s0 != s1, "two waiters claim the two free slots in line, without the control lines");

    // the front of the line waits now (both slots are busy); it gave the control lines back while it waits
    std::atomic<bool> front_claimed{false};
    int front_slot = -1;
    double front_cpu = 0.0, front_returned = 0.0;
    std::thread front([&] {
        front_claimed = eng.get_slot(front_slot, front_cpu, front_returned);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));   // it is waiting in line by now

    // a slot frees while the lines stay busy: it must reach the front of the line, and a later arrival that
    // cannot claim it must sleep rather than watch it spin
    const int freed = (s0 == 0 || s1 == 0) ? 0 : 1;
    const double freed_at = wall();
    eng.give_back(freed);
    std::atomic<bool> late_done{false};
    int late_s = -1;
    double late_cpu = 0.0, late_u = 0.0;   // written inside the thread, read below the join
    std::thread late([&] {
        late_done = eng.get_slot(late_s, late_cpu, late_u);
    });
    std::this_thread::sleep_for(std::chrono::seconds(2));
    const bool claimed_in_window = front_claimed.load();
    lines.release();   // let everyone out, whoever the line is still waiting for
    front.join();
    eng.give_back(0);
    eng.give_back(1);
    late.join();

    const double latency = front_returned - freed_at;   // valid now: the join ordered the write
    check(claimed_in_window && latency < 1.5, "the freed slot reached the front while the control lines stayed busy");
    if (!claimed_in_window)
        std::printf("  %-78s still parked when the window closed\n", "the front of the slot line");
    else
        std::printf("  %-78s %.2f s\n", "front took the freed slot after", latency);
    check(late_cpu < 200.0, "and the waiter behind it slept instead of spinning on the free slot");
    check(late_done.load() && late_s >= 0, "and everyone got a slot in the end");
    std::printf("  %-78s %.0f ms (front %.0f ms)\n", "CPU the late waiter cost across its ~4 s of waiting", late_cpu, front_cpu);
    check(front_cpu < 200.0, "and the front slept as well");

    std::printf("%s\n", g_fail ? "FAILURES" : "all ok");
    return g_fail ? 1 : 0;
}
