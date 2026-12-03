// tests/server/queue_slot_test.cpp - the batch-slot line: a freed slot must reach the waiter at its front even
// while the control lines are busy, and the waiters behind must sleep while they cannot claim, never spin.
//   add_executable(queue_slot_test tests/server/queue_slot_test.cpp)
//   add_test(NAME queue_slot_test COMMAND queue_slot_test)
#include "engine.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <sstream>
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

#ifdef _WIN32   // MSVC has neither clock_gettime nor setenv; the same two measurements, their Windows shapes
#define NOMINMAX
#include <windows.h>
double cpu_ms() {   // this thread's own CPU, so sleeping in a wait cannot inflate it
    FILETIME creation, exit_, kernel, user;
    GetThreadTimes(GetCurrentThread(), &creation, &exit_, &kernel, &user);
    const ULARGE_INTEGER k = {kernel.dwLowDateTime, kernel.dwHighDateTime};
    const ULARGE_INTEGER u = {user.dwLowDateTime, user.dwHighDateTime};
    return static_cast<double>(k.QuadPart + u.QuadPart) / 1e4;   // 100 ns units to ms
}
void set_env(const char* key, const char* val) { _putenv_s(key, val); }
#else
double cpu_ms() {   // this thread's own CPU, so sleeping in a wait cannot inflate it
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
void set_env(const char* key, const char* val) { setenv(key, val, 1); }
#endif

double wall() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

class Slots : public LaminaEngine {
public:
    Slots() : LaminaEngine({}, "", true) {}
    bool alive() override { return true; }

    void open(int n) { test_open_slots(n); }
    void give_back(int b) { test_free_slot(b); }
    void beat_s(double s) { test_slot_beat_s(s); }
    bool hold_lines(Cancel& cancel, Hold& lines) { return take_control(cancel, 10, lines, false, [] {}); }

    // engine lines into figures, the way the pump and cleanup hand them over
    void apply_line(const std::string& line) {
        std::vector<std::string> f;
        std::istringstream in(line);
        for (std::string w; in >> w;) f.push_back(w);
        apply_bdone(f);
    }
    int64_t figure_i(const std::string& key) {
        json& l = figures();
        return l.contains(key) && l[key].is_number() ? l[key].get<int64_t>() : -1;
    }

    // one waiter's whole stay in the slot line: the slot it claimed, when it came back, and the CPU its thread spent
    bool get_slot(int& slot, double& cpu, double& until, size_t plen = 10, bool re_entry = false) {
        Cancel cancel;
        cancel.queue_deadline = mono() + 120.0;   // generous: a wait that would hit it has already failed
        std::optional<int> s;
        Hold ctl;   // the wait's own lines: empty, as a promoted request's are after it gave them back
        const double c0 = cpu_ms();
        bool got = false;
        try {
            got = wait_for_slot(cancel, ctl, std::vector<int32_t>(plen, 1), s, [] {}, re_entry);
        } catch (const std::exception& e) {
            std::printf("  a waiter ended in error: %s\n", e.what());
        }
        cpu = cpu_ms() - c0;
        until = wall();
        if (got) slot = *s;
        return got;
    }

    // the wait with a beat callback, the way generate's legs hand one in
    bool wait_slot_beat(int& slot, double& until, std::atomic<int>& beats, bool client_gone) {
        Cancel cancel;
        cancel.queue_deadline = mono() + 5.0;   // generous: a wait that runs this long has already failed
        std::optional<int> s;
        Hold ctl;
        bool got = false;
        auto check_deadline = [&cancel] {
            if (cancel.queue_deadline && mono() >= *cancel.queue_deadline)
                throw std::runtime_error("the beating waiter's own deadline expired");
        };
        try {
            got = wait_for_slot(cancel, ctl, std::vector<int32_t>(40, 1), s, check_deadline, false,
                                 [&] { ++beats; if (client_gone) throw ConsumerLeft(); });
        } catch (const std::exception& e) {
            std::printf("  a beating waiter ended in error: %s\n", e.what());
        }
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

    // ---- the knob's view of the slot line (LAMINA_ADMIT_SHORT_FIRST, read at this engine's construction) ----
    set_env("LAMINA_ADMIT_SHORT_FIRST", "5");
    Slots eng2;
    eng2.open(1);

    {   // a leg that comes back for a slot re-joins as a re-admission (ranked false), so the knob cannot lift it
        // above a fresh arrival the way it lifts long prompts: the first join is ranked, every re-entry is not
        int t1_s = -1;
        double c1 = 0.0, u1 = 0.0, c2 = 0.0, u2 = 0.0;   // each waiter its own timings: shared ones would race,
                                                         // and the ordering check could read the other's stamp
        check(eng2.get_slot(t1_s, c1, u1, 40), "the first join claims the free slot (a long prompt, ranked)");
        std::atomic<bool> t1_done{false}, t2_done{false};
        double t1_at = 0.0, t2_at = 0.0;
        std::thread t1([&] { int s; t1_done = eng2.get_slot(s, c1, u1, 40, true); t1_at = u1; });   // the leg came back for a slot
        std::this_thread::sleep_for(std::chrono::milliseconds(300));   // the re-entry took its place first
        std::thread t2([&] { int s; t2_done = eng2.get_slot(s, c2, u2, 40); t2_at = u2; });         // a fresh arrival
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const double rel_at = wall();
        eng2.give_back(0);   // one slot frees at a time: whoever the line puts first takes it
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        eng2.give_back(0);
        t1.join();
        t2.join();
        check(t1_done && t2_done, "both waiters finished");
        check(t2_at > 0.0 && t1_at > t2_at, "the fresh arrival went ahead of the slot line's re-entry");
        if (t1_done && t2_done)
            std::printf("  %-78s re-entry %.2f s, fresh %.2f s\n", "claim times after the release", t1_at - rel_at, t2_at - rel_at);
    }

    // ---- the beat through a slot wait: the control lines' wait kept its heartbeat when that wait moved into a
    // line, and the slot line lost it. A client queued behind busy slots must keep hearing from the server, and
    // a beat that finds the client gone must end the wait there, not only after a claim
    {
        Slots eng4;
        eng4.open(1);
        eng4.beat_s(0.2);
        int held = -1;
        double c = 0.0, u = 0.0;
        check(eng4.get_slot(held, c, u, 40), "the one slot is taken: everyone else waits now");
        std::atomic<int> beats{0};
        std::atomic<bool> got{false};
        std::thread w([&] { int s; got = eng4.wait_slot_beat(s, u, beats, false); });
        std::this_thread::sleep_for(std::chrono::milliseconds(2200));   // the wait wakes on 1 s slices, so two
                                                                        // beats must have landed by here
        eng4.give_back(0);   // the waiter is the line's front: it claims on the wake
        w.join();
        check(got, "the beating waiter took the freed slot");
        check(beats >= 2, "and it beat through the wait (1 s slices across 2.2 s of busy)");
        std::atomic<int> beats2{0};
        const bool got2 = eng4.wait_slot_beat(held, u, beats2, true);   // the first beat finds the client gone
        check(beats2 > 0 && !got2, "a beat that finds the client gone ends the wait");
    }

    // ---- the solo line's ticket drawer: the first generation round rides the route's accept stamp, and a later
    // round of the same request (a tool-loop continuation, which gave the turn back between rounds) draws a
    // fresh number and re-joins at the back, like every other re-admission
    {
        std::atomic<uint64_t> next{100};
        Cancel c;
        c.ticket = 7;
        c.queued_at = 555.0;
        uint64_t seq = 0;
        double at = 0.0;
        c.next_round_ticket(next, 900.0, seq, at);
        check(seq == 7 && at == 555.0, "the first round keeps the route's accept stamp");
        c.next_round_ticket(next, 901.0, seq, at);
        check(seq == 100 && at == 901.0, "a continuation draws fresh: the seat at the back, not the kept one");
        Cancel bare;
        bare.next_round_ticket(next, 902.0, seq, at);
        check(seq == 101 && at == 902.0, "a Cancel without a route stamp never passes 0 into the Ticket");
    }

    // ---- the figures a BDONE line writes: one malformed field must not throw (this parse runs inside
    // cleanup(), and an exception thrown there skipped the slot's release paths below it) ----
    {
        Slots eng3;
        eng3.open(1);
        eng3.apply_line("BDONE 0 12 stop 340.5");
        check(eng3.figure_i("generated") == 12, "a well-formed BDONE writes its figures");
        bool threw = false;
        try {
            eng3.apply_line("BDONE 0 99999999999999999999 stop 1.0");   // 20 digits: past int64's reach
        } catch (...) { threw = true; }
        check(!threw, "a produced count that overflows int64 does not throw");
        check(eng3.figure_i("generated") == 12, "and it leaves the standing figure untouched");
    }

    std::printf("%s\n", g_fail ? "FAILURES" : "all ok");
    return g_fail ? 1 : 0;
}
