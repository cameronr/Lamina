// tests/server/fifo_gate_test.cpp - the ordered hand-off: who goes next is decided by who asked first.
//
// The mechanism's clock is injected (g_clock), so deadlines, aging and wait times are exact and nothing sleeps
// except the re-check slices of a real acquire() and the one 500-waiter case at the end, which measures what the
// notify_all hand-off costs on a real mutex. Join order is known exactly: the test declares every Ticket itself
// (declaring one is what joins the line), and a hand-off only ever follows the test's own release.
//   add_executable(fifo_gate_test tests/server/fifo_gate_test.cpp)
//   add_test(NAME fifo_gate_test COMMAND fifo_gate_test)
#include "fifo.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace lamina;

namespace {

std::atomic<double> g_clock{1000.0};   // the gate's injected clock: nothing here waits for time
int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

void until(const std::function<bool()>& p) {
    while (!p())
        std::this_thread::yield();
}

struct Opts {
    int64_t meta = 100;
    bool ranked = true;
    double deadline = 0;          // the gate clock's instant (0: none)
    double since = 0;             // back-dated arrival stamp (0: now on the gate's clock)
    uint64_t seq = 0;             // arrival stamp (0: the gate's own counter)
    std::function<bool()> tick = nullptr;
    double tick_s = 0.02;
};

struct Fixture {
    explicit Fixture(FifoGate::Tier tier = nullptr)
        : line(mu, cv, std::move(tier), [] { return g_clock.load(); }) {}

    struct Waiter {
        std::optional<Ticket> t;
        std::thread th;
        bool got = false;
        Abort why = Abort::kNone;
        int id = 0;
        ~Waiter() {
            if (th.joinable()) th.join();
        }
    };

    Waiter& join(int id, const Opts& o = {}) {
        Waiter& w = waiters.emplace_back();
        w.id = id;
        w.t.emplace(line, o.deadline == 0.0 ? std::nullopt : std::optional<double>(o.deadline), o.meta, o.ranked,
                    o.seq, o.since);
        w.th = std::thread([this, &w, o] {
            FifoGate::Hooks h;
            h.tick_s = o.tick_s;
            h.tick = o.tick;
            auto [held, why] = line.acquire(*w.t, h);
            w.why = why;
            w.got = static_cast<bool>(held);
            if (w.got) {
                std::lock_guard<std::mutex> lk(mu);
                granted.push_back(w.id);
            }
            held.release();
        });
        return w;
    }

    // the line's own words, read under its lock: how many places are left in it
    size_t depth() {
        std::lock_guard<std::mutex> lk(mu);
        return line.depth();
    }

    std::vector<int> order() {
        for (Waiter& w : waiters)
            if (w.th.joinable()) w.th.join();
        return granted;
    }

    std::vector<int> granted;
    std::mutex mu;
    std::condition_variable cv;
    FifoGate line;
    Ticket taken{line};
    Hold held;
    std::deque<Waiter> waiters;
};

// the queue knob's tier, as the engine builds it: prompts under it join the short class, and long ones age into it
// after the wait window so the knob cannot starve the prompts it itself delayed. A re-admission (ranked false) sits
// behind every ranked place, and the same aging window is its escape into the short class at its own arrival place
FifoGate::Tier short_first_tier() {
    return [](const Ticket& t) {
        const bool aged = g_clock.load() - t.since() >= 30.0;
        if (!t.ranked()) return aged ? 0 : (1 << 28);
        if (t.meta() <= 10 || aged) return 0;
        return 1;
    };
}

}  // namespace

int main() {
    std::printf("fifo gate: who goes next is decided by who asked first\n");

    {   // the defect itself: six waiters, and a stream that arrives while they wait
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        for (int k = 1; k <= 6; ++k) f.join(k);
        for (int k = 7; k <= 12; ++k) f.join(k);
        f.held.release();
        check(f.order() == std::vector<int>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}), "no arrival passes a waiter");
    }

    {   // the head gives up while queued: nobody behind it loses a place
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        Fixture::Waiter& w1 = f.join(1, Opts{.tick = [] { return false; }});   // its client left
        f.join(2);
        f.join(3);
        until([&] { return f.depth() <= 2; });
        check(f.depth() == 2, "a waiter that left gives its place up");
        f.held.release();
        f.order();
        check(!w1.got && w1.why == Abort::kGone, "and it ends as gone, not as a grant");
        check(f.granted == std::vector<int>({2, 3}), "the next in line takes the hand-off");
    }

    {   // the queue_timeout rides with the place: past its deadline it is never granted, whoever leaves after
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        Fixture::Waiter& w1 = f.join(1, Opts{.deadline = 1010.0});
        f.join(2);
        until([&] { g_clock = 1050.0; return f.depth() <= 1; });   // w1's deadline passed while the unit was held
        f.held.release();
        f.order();
        check(!w1.got && w1.why == Abort::kExpired, "a timed-out place is never granted");
        check(f.granted == std::vector<int>({2}), "and the line goes on without it");
    }

    {   // the chosen head gives up during the hand-off: no grant is in flight, the true next takes it
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        auto calls = std::make_shared<std::atomic<int>>(0);   // yes while it waits, no the moment it is chosen
        Fixture::Waiter& w1 = f.join(1, Opts{.tick = [calls] { return calls->fetch_add(1) == 0; }, .tick_s = 60.0});
        until([&] { return calls->load() >= 1; });   // w1 is waiting (its tick was asked once), not chosen yet
        f.join(2);
        f.held.release();   // w1 is picked, and its re-check says gone
        f.order();
        check(!w1.got && w1.why == Abort::kGone, "the head that left at the hand-off got nothing");
        check(f.granted == std::vector<int>({2}), "and it woke the true next, which was granted the line");
    }

    {   // the admin route: never made to wait, never in front of anybody
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        check(!f.line.try_take(), "try_take while the line is held: busy");
        f.join(1);
        check(!f.line.try_take(), "try_take while somebody queues: busy");
        f.held.release();
        f.order();   // waiter 1 takes the hand-off and gives the line straight back
        check(static_cast<bool>(f.line.try_take()), "try_take with nobody queued: it is taken, not waited for");
    }

    {   // the batch slots' shape: a table the caller owns, and a claim no arrival can steal. The predicate form:
        // front() and the claim are one critical section, exactly as the slot wait does it
        std::mutex mu;
        std::condition_variable cv;
        FifoGate slots{mu, cv};
        int free_units = 0;
        std::vector<int> granted;
        std::deque<std::unique_ptr<Fixture::Waiter>> ws;
        auto granted_n = [&] {
            std::lock_guard<std::mutex> lk(mu);
            return (int) granted.size();
        };
        auto join = [&](int id) {
            Fixture::Waiter& w = *ws.emplace_back(std::make_unique<Fixture::Waiter>());
            w.id = id;
            w.t.emplace(slots);
            w.th = std::thread([&slots, &mu, &cv, &free_units, &granted, &w] {
                std::unique_lock<std::mutex> lk(mu);
                for (;;) {
                    if (slots.front(*w.t) && free_units > 0) {   // the claim, under the lock that says the front may take
                        --free_units;
                        break;
                    }
                    cv.wait_for(lk, std::chrono::milliseconds(20));
                }
                granted.push_back(w.id);   // record while the claim's lock is held: leave() wakes the next
                                           // waiter, and its record must never land before this one's
                lk.unlock();
                w.t->leave();   // the wait is over: the place goes, which is what admits the next
            });
        };
        for (int k = 1; k <= 4; ++k) join(k);
        {
            std::lock_guard<std::mutex> lk(mu);
            free_units = 2;
        }
        cv.notify_all();
        until([&] { return granted_n() == 2; });
        {   // the two units went to the two oldest places: nobody of the waiting four passed
            std::lock_guard<std::mutex> lk(mu);
            check(granted == std::vector<int>({1, 2}), "two units go to the two longest waiters, and only them");
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            free_units += 1;
        }
        cv.notify_all();
        until([&] { return granted_n() == 3; });
        {   // a unit never jumps to a later arrival while the line waits: 3 before 4
            std::lock_guard<std::mutex> lk(mu);
            check(granted == std::vector<int>({1, 2, 3}), "a third unit goes to the next in line, never to a later arrival");
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            free_units += 1;
        }
        cv.notify_all();
        for (auto& p : ws)
            if (p->th.joinable()) p->th.join();
        check(granted == std::vector<int>({1, 2, 3, 4}), "and then the last one");
        {
            std::lock_guard<std::mutex> lk(mu);
            check(slots.depth() == 0, "every finished wait leaves its place behind: the line is counted, not leaked");
        }
    }

    {   // LAMINA_ADMIT_SHORT_FIRST, on: the same (class, arrival) key the gate computes today
        Fixture f(short_first_tier());
        f.held = f.line.acquire(f.taken).first;
        f.join(1, Opts{.meta = 4000});
        f.join(2, Opts{.meta = 5});
        f.held.release();
        check(f.order() == std::vector<int>({2, 1}), "short-first orders a short prompt ahead of a long one");
    }

    {   // ... and its aging clause, which now has exactly one job: rescuing the prompt the knob itself delayed
        Fixture f(short_first_tier());
        f.held = f.line.acquire(f.taken).first;
        f.join(1, Opts{.meta = 4000, .since = g_clock.load() - 100.0});
        f.join(2, Opts{.meta = 5});
        f.join(3, Opts{.meta = 5});
        f.held.release();
        check(f.order() == std::vector<int>({1, 2, 3}), "an aged prompt joins the short class and is served oldest first");
    }

    {   // the same window is the re-admission's escape: behind every ranked place only until it ages, never after
        Fixture f(short_first_tier());
        f.held = f.line.acquire(f.taken).first;
        f.join(1, Opts{.meta = 4000, .ranked = false, .since = g_clock.load() - 100.0});
        f.join(2, Opts{.meta = 5});
        f.join(3, Opts{.meta = 5});
        f.held.release();
        check(f.order() == std::vector<int>({1, 2, 3}), "an aged re-admission joins the short class and beats fresh arrivals");
    }

    {   // ... at its own arrival place: it never passes what already waited, aged or not
        Fixture f(short_first_tier());
        f.held = f.line.acquire(f.taken).first;
        f.join(1, Opts{.meta = 5, .since = g_clock.load() - 100.0});
        f.join(2, Opts{.meta = 4000, .ranked = false, .since = g_clock.load() - 40.0});
        f.join(3, Opts{.meta = 5});
        f.held.release();
        check(f.order() == std::vector<int>({1, 2, 3}), "an aged re-admission still waits behind the places that joined first");
    }

    {   // a re-admission place never ranks above a fresh arrival - not even inside the knob's own short class
        Fixture f(short_first_tier());
        f.held = f.line.acquire(f.taken).first;
        f.join(1, Opts{.meta = 5, .ranked = false});
        f.join(2, Opts{.meta = 5});
        f.held.release();
        check(f.order() == std::vector<int>({2, 1}), "a re-admission cannot use the short-first knob to lift itself back");
    }

    {   // ... and with the knob off (no Tier) nobody is lifted: the line is pure arrival order
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        f.join(1, Opts{.ranked = false});
        f.join(2);
        f.join(3);
        f.held.release();
        check(f.order() == std::vector<int>({1, 2, 3}), "with no Tier a re-admission keeps a pure arrival place");
    }

    {   // BYIELD's promise: the request that gave way re-asks behind everyone waiting then, and ahead of those
        // who arrive after that (its re-admission is a new Ticket, so its age is the give-way's moment)
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        f.join(2);
        f.join(3);
        f.join(1, Opts{.ranked = false});   // the yielder's re-admission: behind 2 and 3, who waited at its release
        f.join(4);
        f.held.release();
        check(f.order() == std::vector<int>({2, 3, 1, 4}), "a re-admission passes nobody that waited at its release");
    }

    {   // depth() and front_wait_s() answer for the line as it is: exact stamps under the line's own lock, with
        // the places taken from racing threads
        Fixture f;
        g_clock = 2000.0;
        f.held = f.line.acquire(f.taken).first;
        for (int k = 0; k < 6; ++k)
            f.join(k + 1, Opts{.since = 2000.0 - 50.0 * (k + 1), .seq = 7000 - (uint64_t) k});
        {
            std::lock_guard<std::mutex> lk(f.mu);
            check(f.line.depth() == 6, "depth() is exact after concurrent joins");
            check(f.line.front_wait_s(2000.0) == 300.0, "front_wait_s() is the front of the line's own wait");
            check(f.line.front(*f.waiters[5].t), "front() names that same place");
            check(!f.line.front(*f.waiters[0].t), "front() refuses the rest of the line");
        }
        f.held.release();
        {   // with the knob's Tier on, the ranked front is not the oldest waiter: the front-gated stall log (#1603)
            // reads the oldest wait next to the front's, so the note cannot understate the stall it reports
            std::mutex mu;
            std::condition_variable cv;
            FifoGate line(mu, cv, short_first_tier(), [] { return g_clock.load(); });
            g_clock = 3000.0;
            Ticket long_behind{line, std::nullopt, 4000, true, 8000, 2972.0};   // long, 28 s in: not aged yet, tier 1
            Ticket short_front{line, std::nullopt, 5, true, 9000, 2975.0};      // short, 25 s in: tier 0, the front
            std::lock_guard<std::mutex> lk(mu);
            check(line.front(short_front) && !line.front(long_behind), "the knob's short class fronts the line");
            check(line.front_wait_s(3000.0) == 25.0, "the front's own wait is the short place's");
            check(line.oldest_wait_s(3000.0) == 28.0, "...and oldest_wait_s() names the longer wait behind it");
        }
        f.order();
        std::lock_guard<std::mutex> lk(f.mu);
        check(f.line.depth() == 0, "and the line is empty again after everyone is served");
    }

    {   // a release landing while the waiter's own hooks run must not cost the line a slice: the release
        // happens while the tick sleeps (its window, guaranteed), and the wait that parks after it owes the
        // line nothing - the choice is re-read when it parks, so it wakes at once instead of at the slice end
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        std::atomic<bool> inside{false}, granted{false};
        double elapsed = 0.0;
        std::thread waiter([&] {
            FifoGate::Hooks h;
            h.tick_s = 5.0;   // the turn's own slice: a missed wakeup here is a 5 s stall on this line
            bool first = true;
            h.tick = [&] {
                if (first) {
                    first = false;
                    inside = true;
                    std::this_thread::sleep_for(std::chrono::seconds(1));   // the release lands inside this
                }
                return true;
            };
            Ticket place(f.line, std::nullopt, 1);
            const auto t0 = std::chrono::steady_clock::now();
            const auto [held, why] = f.line.acquire(place, h);
            elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            granted = static_cast<bool>(held) && why == Abort::kNone;
        });
        until([&] { return inside.load(); });
        f.held.release();   // the line frees while the waiter's tick is still asleep
        waiter.join();
        check(granted, "and the waiter is the one that took the released line");
        check(elapsed < 2.5, "a release during the hooks wakes the wait without waiting out the slice");
        std::printf("  %-78s %.2f s\n", "the wait slept for", elapsed);
    }

    {   // the cost the notify_all trades away, reported so the trade is a measured one: 500 waiters on a real
        // mutex, one hand-off chain, grant order == arrival order (the real clock here, and bounded waits)
        Fixture f;
        f.held = f.line.acquire(f.taken).first;
        for (int k = 1; k <= 500; ++k) f.join(k);
        const double t0 = mono();
        f.held.release();
        std::vector<int> want;
        for (int k = 1; k <= 500; ++k) want.push_back(k);
        check(f.order() == want, "500 waiters, one hand-off: linearizable, arrival order exactly");
        const double cost_ms = (mono() - t0) * 1000.0;
        // the ceiling on the notify_all trade, pinned so a slowdown cannot land quietly: the chain is O(n^2)
        // scans and wakes by design (the alternatives cost the simplicity the fairness story rests on), and it
        // lands on slot_mu_ for the batch gates. Measured here at ~160 ms; 1 s catches a 6x regression without
        // flickering on a loaded runner
        check(cost_ms < 1000.0, "and the hand-off chain stays within its pinned ceiling");
        std::printf("  %-78s %.1f ms, 500 waiters\n", "notify_all cost", cost_ms);
    }

    std::printf("%s\n", g_fail ? "FAILURES" : "all ok");
    return g_fail ? 1 : 0;
}
