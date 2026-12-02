// src/server/fifo.hpp - a place in line, and the order the server's admission gates hand themselves out.
//
// The server lets one request at a time onto the engine's solo turn and one at a time onto the engine's control
// lines, and one request per free batch slot. Each of those is a line of waiters, and none of them was a line: all
// three were a timed_mutex any waiter could race for, a waiter sleeping in the kernel re-armed behind everybody, and
// a request that arrived later took the line the moment it freed (.queue-repro/starve.py measured six requests
// waiting from t=1.0 overtaken at the release by six that arrived at t=10).
//
// What a line needs is a place, and the rule that only the front of the line may take. That is the whole mechanism
// here. The four acquirer shapes the server has are four methods, not four modules: acquire() with Hooks (a wait
// with heartbeats), acquire() without them (plain blocking), try_take() (never waits), and front() (a countable
// resource claimed under the caller's lock).
//
// Locking, one rule: waiting on the gate locks itself; asking the gate needs your lock. acquire(), try_take(), a
// Ticket's life and a Hold's release take the gate's mutex themselves and must never be called while the caller
// holds it. front(), depth(), any() and front_wait_s() must be called with it held: they are the half of a decision
// the caller completes with state of its own (a slot that is free is claimed in the same critical section). A gate
// borrows its caller's mutex instead of owning one for the same reason: the batch path's whole admission decision is
// one predicate under the mutex that already owns the slots, and the gate adds no lock order anybody has to prove.
//
// Invariants:
//   1. no barging. A take is granted only to the front of the line (lowest tier, then lowest seq). A thread that
//      never took a place gets the line only through try_take(), and try_take() refuses while anybody waits.
//   2. no lost waiter. The ownership flag and the line change only under the gate's mutex, every change notifies
//      inside it, and acquire() parks on the choice as its predicate: a release cannot land where the wait would
//      miss it, and the wait's own timer stays what it is for - the hook and heartbeat slice, not a recovery.
//      There are no grants in flight: a waiter that abandons cannot strand a token nobody else can pick up.
//   3. no leak. A place is a Ticket and ownership a Hold: not copyable, not movable, their destructors give up
//      what they hold, so every way out of a scope (fall through, return, throw, cancel) leaves the line.
//   4. no deadlock. The gate owns no mutex and calls no code of its own while holding one: Hooks run with the
//      mutex released. A request never holds the control lines while it waits for a slot, so the wait-for graph of
//      the two batch gates is a line.
//   5. progress. While a line is non-empty it has a front, the front is never refused while the line is free, and
//      every take or abandonment removes one place. Who waits longest needs no timeout to enforce it.
//
// The gate throws no exceptions of the server's own (this file takes nothing from engine.hpp, which includes it):
// a caller throws its own reason, from the Abort value acquire() gives back or the Ticket's expired().
#pragma once

#include "sync.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <utility>

namespace lamina {

/// why acquire() stopped without a hold
enum class Abort {
    kNone,      ///< the hold is real
    kGone,      ///< the tick or the beat said so: the client left, or the thing waited for is gone
    kExpired,   ///< the place's deadline passed (the caller's queue_timeout)
};

class FifoGate;

/// one exclusive line, owned for a scope (released by the destructor, including when the scope is left by an
/// exception). Takes the gate's mutex, so it can be released from anywhere - never from a thread that already
/// holds it.
class Hold {
public:
    Hold() = default;
    Hold(Hold&& other) noexcept : gate_(std::exchange(other.gate_, nullptr)) {}
    Hold& operator=(Hold&& other) noexcept {
        if (this != &other) {
            release();
            gate_ = std::exchange(other.gate_, nullptr);
        }
        return *this;
    }
    Hold(const Hold&) = delete;
    Hold& operator=(const Hold&) = delete;
    ~Hold();
    explicit operator bool() const { return gate_ != nullptr; }   // this Hold's own state: no lock involved
    void release();                                               ///< idempotent. A batch leg hands the control lines
                                                                  /// back while its slot decodes.
private:
    friend class FifoGate;
    explicit Hold(FifoGate& gate) : gate_(&gate) {}
    FifoGate* gate_ = nullptr;
};

/// a place in a gate's line, taken by declaring one and given up when it goes out of scope: the fairness window of
/// a piece of code is the scope its Ticket is declared in. Declared as a local by the caller (the line stores this
/// address): never heap-allocated, never a member of something that moves, never declared while holding the gate's
/// mutex.
class Ticket {
public:
    /// joins `gate`'s line now, at the back. `deadline`: the gate's-clock instant after which acquire() gives up
    /// (nullopt: wait as long as it takes, today's default and the default here). `meta`: the caller's own number
    /// (the engine keeps the prompt length there); the gate never reads it, its Tier and the caller's any() do.
    /// `ranked`: false for a re-admission an ordering knob must not lift (a read that gave way, a leg coming back
    /// for the control lines). `seq_override`/`since_override`: sort and age this place by when the caller's work
    /// was submitted rather than by its construction (the solo turn stamps requests at route accept, which closes
    /// the prompt-encode skew); 0 means "use the gate's own stamp" - that counter is a fallback number space for
    /// places nothing else numbered, so a caller whose space starts at 1 must never let 0 through: a fallback-drawn
    /// low seq would sort that place to the line's front.
    Ticket(FifoGate& gate, std::optional<double> deadline = std::nullopt, int64_t meta = 0, bool ranked = true,
           uint64_t seq_override = 0, double since_override = 0);
    Ticket(Ticket&&) = delete;
    Ticket& operator=(Ticket&&) = delete;
    Ticket(const Ticket&) = delete;
    Ticket& operator=(const Ticket&) = delete;
    ~Ticket();                              ///< leaves the line; idempotent with leave()

    void leave();                           ///< give the place up now
    void set_meta(int64_t meta);            ///< the prompt grew between legs (a continued request's read)
    uint64_t seq() const { return seq_; }   ///< the arrival stamp the line is ordered by
    double since() const { return since_; } ///< when the place was stamped: the wait times and the aging
    int64_t meta() const { return meta_; }  ///< see the constructor (read under the gate's lock by any() and Tier)
    bool ranked() const { return ranked_; }
    bool expired(double now) const { return deadline_ && now >= *deadline_; }

private:
    friend class FifoGate;
    FifoGate* gate_ = nullptr;
    uint64_t seq_ = 0;
    double since_ = 0.0;
    int64_t meta_ = 0;
    bool ranked_ = true;
    std::optional<double> deadline_;
};

/// an arrival-ordered handoff over a mutex the caller owns.
class FifoGate {
public:
    /// the optional order: a smaller tier goes first, ties by arrival; nullptr, the default, is one tier (pure
    /// arrival order), which is what every gate uses unless an operator set LAMINA_ADMIT_SHORT_FIRST. The function
    /// owns the whole order, re-admissions (ranked false) included: the engine's knob keeps those behind every
    /// ranked place until their age in LAMINA_ADMIT_MAX_WAIT_S joins them to the long class at their own seq, so
    /// they neither pass what waited when they parked, nor re-barge, nor wait unbounded. Read under the gate's
    /// mutex at the moment of the take, so a place may age into another tier while it waits.
    using Tier = std::function<int(const Ticket&)>;
    /// the clock for the stamps and deadlines, mono() by default. Injectable so the ordering tests are exact and
    /// sleep-free; acquire() still waits in real time.
    using Clock = std::function<double()>;

    /// the rank a Tier sends re-admissions to while they wait: above every tier the knob itself forms. Once the
    /// aging window passes, a Tier returns a real tier for them instead (see admit_tier) - their wait has a bound.
    static constexpr int kUnrankedTier = 1 << 28;

    /// what a wait does while it waits. tick_s: how often to re-check (the solo turn's 10 s, the control lines'
    /// 0.5 s). tick: "still worth waiting?" - false abandons with Abort::kGone; it is the caller's cancel flag and,
    /// for the engine, its liveness. With the default Hooks{} it is never asked: the plain blocking acquirer.
    /// beat: about every 10 s, the stream's keep-alive; false also abandons with kGone (a failed ping is a client
    /// that left); empty sends nothing. Either may throw - the place is left either way - and both run with the
    /// mutex released, so a beat may block on a slow socket without blocking the gate.
    struct Hooks {
        double tick_s = 10.0;
        std::function<bool()> tick;
        std::function<bool()> beat;
    };

    FifoGate(std::mutex& mu, std::condition_variable& cv, Tier tier = nullptr, Clock clock = nullptr);
    FifoGate(const FifoGate&) = delete;
    FifoGate& operator=(const FifoGate&) = delete;

    /// wait for the line to reach `place` and take the line when it does. {hold, kNone} on the take,
    /// {empty, kGone|kExpired} otherwise; the place is out of the line on every return and throw, and whoever is
    /// next has been woken before this returns. After being chosen the tick and the deadline are re-checked with
    /// the mutex released, and a failed re-check leaves the place, wakes the next, and takes nothing; being at the
    /// front is re-checked with the mutex back, so a place an aging knob lifted past this one takes, and this one
    /// keeps its place and waits on.
    std::pair<Hold, Abort> acquire(Ticket& place, const Hooks& hooks);
    std::pair<Hold, Abort> acquire(Ticket& place) { return acquire(place, Hooks{}); }   ///< the plain blocking acquirer

    /// the line if it is free right now and nobody waits for it (admin polls: /v1/load's 409, an unload between
    /// requests). It never takes a place, so a refused poll leaves nothing behind.
    Hold try_take();

    /// may this place take a countable resource now? This consumes nothing: the caller claims it (a batch slot)
    /// under its own lock and the place's scope ends the wait. Requires the gate's mutex held.
    bool front(const Ticket& place) const { return front_locked(place); }

    // ---- all read the line: the gate's mutex must be held (they lock nothing themselves; depth() from a thread
    /// inside acquire() deadlocks, which is why nothing here can take the lock on its own behalf)
    size_t depth() const { return line_.size(); }             ///< the metrics' waiting/admitting, derived not counted
    double front_wait_s(double now) const;                    ///< the front's wait: #1603's stall log, about the one
                                                              /// request the message is about
    double oldest_wait_s(double now) const;                   ///< the longest wait in the line, rank aside: with the
                                                              /// short-first knob on the ranked front can be younger
                                                              /// than a place behind it, so the stall log says both
    bool empty() const { return line_.empty(); }
    /// does any place in the line match? (#656: is a much shorter prompt waiting)
    template <class F>
    bool any(const F& pred) const {
        for (const Ticket* e : line_)
            if (pred(*e)) return true;
        return false;
    }

private:
    friend class Hold;
    friend class Ticket;
    // the ordering rules:
    //   rank(e)   = { tier_ ? tier_(*e) : 0, e->seq_ }   // tier first (the Tier's own call on every place), then arrival
    //   front_(e) = rank(e) is the minimum over the places still in the line (ties: the one that joined first)
    //   may_take  = !owned_ && front_(e)                                          // progress: the front is never refused
    // A rank is computed at the moment of the take and never stored, so an aging place moves up without the line
    // being reordered, and a take can never be overtaken afterwards: the taker has left the line.
    int tier_of(const Ticket& e) const;          ///< the caller holds mu_
    bool front_locked(const Ticket& place) const;
    void take_locked(const Ticket& place);
    void leave_locked(const Ticket& place);
    double now_locked() const { return now_ ? now_() : mono(); }
    inline static constexpr double kBeatS = 10.0;

    std::mutex* mu_;
    std::condition_variable* cv_;
    Tier tier_;
    Clock now_;
    std::deque<Ticket*> line_;   ///< in join order; ranks are recomputed per decision. n is the server's
                                 /// concurrency, and every scan here already existed as admit_next's per-tick one.
    uint64_t next_seq_ = 1;
    bool owned_ = false;         ///< an exclusive line is held (unused by a countable gate: a slot set is not held)
};

inline FifoGate::FifoGate(std::mutex& mu, std::condition_variable& cv, Tier tier, Clock clock)
    : mu_(&mu), cv_(&cv), tier_(std::move(tier)), now_(std::move(clock)) {}

inline int FifoGate::tier_of(const Ticket& e) const {
    return tier_ == nullptr ? 0 : tier_(e);
}

inline bool FifoGate::front_locked(const Ticket& place) const {
    const Ticket* best = nullptr;
    for (const Ticket* e : line_)
        if (best == nullptr || std::make_pair(tier_of(*e), e->seq_) < std::make_pair(tier_of(*best), best->seq_)) best = e;
    return best == &place;
}

inline double FifoGate::front_wait_s(double now) const {
    const Ticket* best = nullptr;
    for (const Ticket* e : line_)
        if (best == nullptr || std::make_pair(tier_of(*e), e->seq_) < std::make_pair(tier_of(*best), best->seq_)) best = e;
    return best == nullptr ? 0.0 : now - best->since_;
}

inline double FifoGate::oldest_wait_s(double now) const {
    const Ticket* oldest = nullptr;   // the plain arrival record, not the ranked front: who is waiting the longest
    for (const Ticket* e : line_)
        if (oldest == nullptr || e->since_ < oldest->since_) oldest = e;
    return oldest == nullptr ? 0.0 : now - oldest->since_;
}

inline void FifoGate::take_locked(const Ticket& place) {
    line_.erase(std::remove(line_.begin(), line_.end(), &place), line_.end());
    owned_ = true;
    cv_->notify_all();
}

inline void FifoGate::leave_locked(const Ticket& place) {
    line_.erase(std::remove(line_.begin(), line_.end(), &place), line_.end());
    cv_->notify_all();   // whoever is the new front may now be able to take
}

inline Ticket::Ticket(FifoGate& gate, std::optional<double> deadline, int64_t meta, bool ranked,
                      uint64_t seq_override, double since_override)
    : gate_(&gate), meta_(meta), ranked_(ranked), deadline_(deadline) {
    std::lock_guard<std::mutex> lk(*gate.mu_);
    seq_ = seq_override != 0 ? seq_override : gate.next_seq_++;
    since_ = since_override != 0.0 ? since_override : gate.now_locked();
    gate.line_.push_back(this);
}

inline Ticket::~Ticket() { leave(); }

inline void Ticket::leave() {
    if (gate_ == nullptr) return;
    std::lock_guard<std::mutex> lk(*gate_->mu_);
    gate_->leave_locked(*this);   // idempotent: erasing an absent place is a no-op
}

inline void Ticket::set_meta(int64_t meta) {
    if (gate_ == nullptr) return;
    std::lock_guard<std::mutex> lk(*gate_->mu_);
    meta_ = meta;
    gate_->cv_->notify_all();   // the Tier or an any() may now answer differently
}

inline void Hold::release() {
    if (gate_ == nullptr) return;
    FifoGate& g = *gate_;
    gate_ = nullptr;
    {
        std::lock_guard<std::mutex> lk(*g.mu_);
        g.owned_ = false;
        g.cv_->notify_all();   // the front of the line may take now: inside the mutex, so a wait that is about
                               // to park cannot miss it (its predicate reads the same lock)
    }
}

inline Hold::~Hold() { release(); }

inline std::pair<Hold, Abort> FifoGate::acquire(Ticket& place, const Hooks& hooks) {
    try {
        std::unique_lock<std::mutex> lk(*mu_);
        double beat_at = now_locked();
        for (;;) {
            if (place.deadline_ && now_locked() >= *place.deadline_) {
                leave_locked(place);
                return {Hold{}, Abort::kExpired};
            }
            if (!owned_ && front_locked(place)) {
                lk.unlock();   // the chosen one is re-checked with the mutex released: no grant is in flight
                const bool keep = hooks.tick == nullptr || hooks.tick();
                lk.lock();
                if (!keep || (place.deadline_ && now_locked() >= *place.deadline_)) {
                    leave_locked(place);   // the next may take: it is woken before this returns
                    return {Hold{}, keep ? Abort::kExpired : Abort::kGone};
                }
                if (!owned_ && front_locked(place)) {   // an aging place took the front while the tick ran: it goes first
                    take_locked(place);
                    return {Hold{*this}, Abort::kNone};
                }
            }
            double slice = hooks.tick_s > 0.0 ? hooks.tick_s : 10.0;
            if (place.deadline_ && *place.deadline_ - now_locked() < slice) slice = std::max(0.0, *place.deadline_ - now_locked());
            const double before = now_locked();   // read with the mutex held: the injected Clock's contract
            lk.unlock();
            bool keep = true;
            if (hooks.tick != nullptr) keep = hooks.tick();
            if (keep && hooks.beat != nullptr && before - beat_at >= kBeatS) {
                beat_at = before;
                keep = hooks.beat();
            }
            lk.lock();
            if (!keep) {
                leave_locked(place);
                return {Hold{}, Abort::kGone};
            }
            // park on the choice itself: a release that landed while the hooks ran, or between taking the lock
            // back and parking, is seen here at once - without the predicate it would be missed, and since only
            // the front may take, the whole line would stall until the slice ended
            cv_->wait_for(lk, std::chrono::duration<double>(slice), [&] {
                return (place.deadline_ && now_locked() >= *place.deadline_) || (!owned_ && front_locked(place));
            });
        }
    } catch (...) {
        place.leave();   // a hook that threw: the place is left, the next woken, the exception the caller's own
        throw;
    }
}

inline Hold FifoGate::try_take() {
    std::lock_guard<std::mutex> lk(*mu_);
    if (!line_.empty() || owned_) return Hold{};   // never in front of anybody who waits
    owned_ = true;
    return Hold{*this};
}

}  // namespace lamina
