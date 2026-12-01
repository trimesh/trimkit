---------------------------- MODULE Scheduler ----------------------------
(***************************************************************************)
(* The pool in src/parallel.hpp as a state machine, which TLC checks in    *)
(* every interleaving (`uv run scripts model`). Each action is one atomic  *)
(* step of the C++, named for the case of run_job's or worker_main's       *)
(* switch it belongs to (CallerStep, WorkerStep): `uv run scripts lint`    *)
(* fails if a step is in one and not the other. The slot word's arithmetic *)
(* is the C++'s own, generated from SlotWord into SlotWordTable.tla.       *)
(*                                                                         *)
(* What the C++ decides by measuring (how many helpers, how big a claim,   *)
(* whether to publish early) is a free choice here, so every promise is    *)
(* checked for every policy. Sleeps have no timeouts but the idle exit, so *)
(* a lost wake is a hang here, where the C++ would stall for a timeout.    *)
(*                                                                         *)
(* Checked in every state:                                                 *)
(*   S1  no thread touches a job after its call returned (it is on the     *)
(*       caller's stack)                                                   *)
(*   S2  no item runs twice                                                *)
(*   S3  no two workers hold one thread index                              *)
(*   P1  a worker counted as spinning by a waking caller never sleeps      *)
(*       through that caller's wake                                        *)
(*   P2  a job published, wanting help, with items left, has a live worker *)
(*       or one leaving that will look at the wake again; but in a forked  *)
(*       child, whose caller runs alone                                    *)
(*   R   a call that returned ran every item, or failed, or was stopped    *)
(*       by its caller's poll                                              *)
(*   D   a call returns failed or stopped only for a cause its caller can  *)
(*       see: an item that threw, a fork, the interpreter's exit, or its   *)
(*       own poll.                                                         *)
(*       Never for how the threads fell (a thread that couldn't start, a   *)
(*       worker late or yielding), so with R its answer is every item's,   *)
(*       whatever the load                                                 *)
(*   X   no range is claimed once the interpreter's exit closed the gate   *)
(*       (here a claim is one step; in the C++ its look at the gate comes  *)
(*       just before its fetch-add, so one that read the gate open may     *)
(*       still take its range)                                             *)
(*   E   an epoch names one job, so a worker skips only a job it drained   *)
(*   B   `busy` counts each caller's thread inside a call, and each worker *)
(*       holding a core in a job, and nothing else                         *)
(*   P5  a caller that has closed its job waits only for workers each      *)
(*       holding no more than one first claim of it                        *)
(* And of every step:                                                      *)
(*   P3  a worker thread starts only at a call's wake that finds fewer     *)
(*       live than it wants, or in the chain such a wake started: never    *)
(*       for nothing, as an exit's replacement once did for a wake served  *)
(*       long before (a thread is the cost, so this one is checked)        *)
(*   P4  no thread is set running but onto a free core: a call's wake      *)
(*       asks for no more helpers than there are cores free as it begins,  *)
(*       starts a thread or wakes a sleeper only having asked for one, and *)
(*       a worker takes a core as it joins only with fewer threads busy    *)
(*       than there are cores (a pool that sized its help by the cores,    *)
(*       not the cores free, once ran seven threads on four cores for four *)
(*       callers, each slower than its own serial loop)                    *)
(* A step outside a SlotWord transition's precondition (which the C++'s    *)
(* checked() asserts) is outside its table's domain, and stops TLC too.    *)
(* And over every behaviour, each thread taking its steps fairly:          *)
(*   L1  every call returns; and, with Stall, a caller that claims nothing *)
(*       after its wake until a helper is inside still returns: the wake   *)
(*       alone brings a helper in, with no help from the caller            *)
(* How many workers a call wants, and when, is speed, not safety: that is  *)
(* measured (`uv run scripts bench`, the fuzzer's counters), and a free    *)
(* choice here. That it sets none running without a free core is P4, and   *)
(* that a worker with no core gives its job up is a step here (Yield).     *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets, Sequences, SlotWordTable

CONSTANTS
    Callers,     \* threads calling the pool
    Calls,       \* calls each makes, one after another
    Cap,         \* the most workers (worker_cap)
    Cpus,        \* the cores threads run items on: Cap + 1 in the C++; more is a machine that is never full
    FirstClaim,  \* the most items a first claim takes (policy::claim_items, of a thread that has run none)
    NSlots,      \* slots jobs are shared from (SLOTS)
    Items,       \* items in each call a caller makes
    ThrowAt,     \* the item that fails, in every call, or 0 for none
    NestAt,      \* the item that calls the pool itself (two items), or 0
    Interrupt,   \* Ctrl-C arrives, once
    SpawnFails,  \* starting a thread may fail
    IdleExit,    \* idle workers may exit
    Fork,        \* the process may fork, twice, from any thread in a body or a caller's poll
    AtExit,      \* the interpreter may exit, once
    Stall,       \* a caller that asked for helpers claims nothing more until one has joined (L1 then says
                 \* its wake alone brought one in)
    Mutation     \* one guard of the C++ broken, or "none"

Workers == Callers + 1 .. Callers + Cap + 1  \* one more than the cap: a leaving worker holds its own
Threads == 1 .. Callers + Cap + 1
SlotIds == 1 .. NSlots
MaxJobs == Callers * Calls * (IF NestAt > 0 THEN 2 ELSE 1)

Broken(m) == Mutation = m

VARIABLES
    slot,       \* each slot: its word (epoch, open, active) and job, and `left`
    job,        \* each call's items and how it ended
    jobs,       \* jobs made so far
    stack,      \* each thread's frames, its innermost call last
    calls,      \* calls each caller thread has still to make
    wake,       \* bumped to tell idle workers to look
    spinning,   \* workers counted as spinning
    live,       \* workers counted live
    wanted,     \* how far the spawn chain goes
    indexes,    \* thread indexes held, and by which thread
    promised,   \* per worker, the wake a caller counted it to see while it spun (0: none)
    gate,       \* the exit gate has closed
    interrupt,  \* Ctrl-C pending
    forked,     \* how many times the process has forked: after one, this is a child
    busy        \* threads inside calls: callers, and workers holding a core

vars == <<slot, job, jobs, stack, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

NoDrain == [s \in SlotIds |-> 0]

CallerFrame(j, pc) ==
    [kind |-> "caller", pc |-> pc, j |-> j, k |-> 0, b |-> 0, e |-> 0, helpers |-> 0, want |-> 0,
     epoch |-> 0, seen |-> 0, observed |-> 0, joined |-> FALSE, drained |-> NoDrain, drained_job |-> NoDrain,
     closed |-> FALSE,
     \* gone: a fork wiped the slot this frame published or joined. counted: a
     \* worker holding a core, in `busy`; yielded: one that gave its job up for want of one
     \* more: the helpers a wake asks for
     spun |-> 0, bumped |-> 0, top |-> TRUE, gone |-> FALSE, counted |-> FALSE, yielded |-> FALSE, more |-> 0]
WorkerFrame ==
    [kind |-> "worker", pc |-> "Start", j |-> 0, k |-> 1, b |-> 0, e |-> 0, helpers |-> 0, want |-> 0,
     epoch |-> 0, seen |-> 0, observed |-> 0, joined |-> FALSE, drained |-> NoDrain, drained_job |-> NoDrain,
     closed |-> FALSE,
     spun |-> 0, bumped |-> 0, top |-> FALSE, gone |-> FALSE, counted |-> FALSE, yielded |-> FALSE, more |-> 0]

\* helpers: the helpers a job has, as its caller counts them (RangeJob's sharing, less the caller)
NewJob(count, nest, throw) ==
    [count |-> count, next |-> 1, stopped |-> FALSE, done |-> {}, twice |-> FALSE, returned |-> FALSE,
     failed |-> FALSE, interrupted |-> FALSE, forked |-> FALSE, touched_after |-> FALSE,
     claimed_after_exit |-> FALSE, refused |-> FALSE, nest |-> nest, throw |-> throw, helpers |-> 0,
     helped |-> FALSE]

Init ==
    /\ slot = [s \in SlotIds |-> [epoch |-> 0, open |-> FALSE, active |-> 0, job |-> 0, left |-> 0]]
    /\ jobs = Callers
    /\ job = [j \in 1 .. MaxJobs |-> NewJob(Items, NestAt, ThrowAt)]
    /\ stack = [t \in Threads |-> IF t <= Callers THEN <<CallerFrame(t, "Enter")>> ELSE <<>>]
    /\ calls = [t \in Threads |-> IF t <= Callers THEN Calls - 1 ELSE 0]
    /\ wake = 0 /\ spinning = 0 /\ live = 0 /\ wanted = 0
    /\ indexes = [w \in Workers |-> 0]
    /\ promised = [w \in Workers |-> 0]
    /\ gate = FALSE /\ interrupt = Interrupt /\ forked = 0 /\ busy = 0

----------------------------------------------------------------------------
\* small updates

Top(t) == stack[t][Len(stack[t])]
SetTop(t, f) == [stack EXCEPT ![t] = [@ EXCEPT ![Len(@)] = f]]
Go(t, f) == stack' = SetTop(t, f)
Push(st, t, f) == [st EXCEPT ![t] = Append(@, f)]
Pop(st, t) == [st EXCEPT ![t] = SubSeq(@, 1, Len(@) - 1)]

Word(s) == [epoch |-> slot[s].epoch, open |-> slot[s].open, active |-> slot[s].active]
SetWord(sl, s, w) == [sl EXCEPT ![s].epoch = w.epoch, ![s].open = w.open, ![s].active = w.active]

\* a thread touching job j: once its call has returned, S1 is broken
Touch(j) == IF job[j].returned THEN [job EXCEPT ![j].touched_after = TRUE] ELSE job

\* one more worker, unless as many as the cap are live; starting it may fail
SpawnWorker(st, lv) ==
    LET idle == {w \in Workers : st[w] = <<>> /\ indexes[w] = 0}
    IN IF lv >= Cap \/ idle = {} THEN {<<st, lv>>}
       ELSE LET w == CHOOSE x \in idle : \A y \in idle : x <= y
                started == <<Push(st, w, WorkerFrame), lv + 1>>
            IN IF SpawnFails THEN {started, <<st, lv>>} ELSE {started}

----------------------------------------------------------------------------
\* claim_range and run_range, shared by callers and workers

\* the next range, of any size: the policy's claim_items, as a free choice,
\* but a worker's, which is never more than a first claim (worker_claims_grow:
\* or is). None once every item is handed out; none, and the call marked
\* refused, once the exit closed the gate; none once the job stopped. One
\* fetch-add (claim_load_then_store: a load, then a store)
Claim(t, f, none) ==
    IF job[f.j].next > job[f.j].count
    THEN job' = Touch(f.j) /\ Go(t, [f EXCEPT !.pc = none])
    ELSE IF gate /\ ~Broken("claims_ignore_exit")
    THEN job' = [Touch(f.j) EXCEPT ![f.j].refused = TRUE] /\ Go(t, [f EXCEPT !.pc = none])
    ELSE IF job[f.j].stopped
    THEN job' = Touch(f.j) /\ Go(t, [f EXCEPT !.pc = none])
    ELSE \E take \in 1 .. (job[f.j].count - job[f.j].next + 1):
             /\ f.kind = "worker" /\ ~Broken("worker_claims_grow") => take <= FirstClaim
             /\ IF Broken("claim_load_then_store")
                THEN /\ job' = Touch(f.j)
                     /\ Go(t, [f EXCEPT !.pc = "ClaimStore", !.b = job[f.j].next, !.e = job[f.j].next + take])
                ELSE /\ job' = [Touch(f.j) EXCEPT ![f.j].next = job[f.j].next + take, ![f.j].claimed_after_exit = @ \/ gate]
                     /\ Go(t, [f EXCEPT !.pc = "Run", !.b = job[f.j].next, !.e = job[f.j].next + take])

ClaimStore(t, f) ==
    /\ job' = [Touch(f.j) EXCEPT ![f.j].next = f.e]
    /\ Go(t, [f EXCEPT !.pc = "Run"])

\* one item of the range [b, e): a failure stops the job, the nested item calls the pool
RunItem(t, f, after) ==
    LET j == f.j
        i == f.b
        ran == [Touch(j) EXCEPT ![j].done = @ \cup {i}, ![j].twice = @ \/ i \in job[j].done,
                                ![j].stopped = @ \/ i = job[j].throw, ![j].failed = @ \/ i = job[j].throw]
        next == IF i + 1 = f.e THEN [f EXCEPT !.pc = after, !.b = i + 1] ELSE [f EXCEPT !.b = i + 1]
    IN IF i = job[j].nest /\ jobs < MaxJobs
       THEN /\ job' = [Touch(j) EXCEPT ![jobs + 1] = NewJob(2, 0, 0)]
            /\ jobs' = jobs + 1
            /\ stack' = Push(SetTop(t, [f EXCEPT !.pc = "RunNested"]), t,
                             [CallerFrame(jobs + 1, "Enter") EXCEPT !.top = FALSE])
       ELSE /\ job' = ran
            /\ UNCHANGED jobs
            /\ Go(t, next)

----------------------------------------------------------------------------
\* the caller: run_job's CallerStep

\* a call begins: its thread counted busy, unless it is already (a call from
\* inside a body). Then it claims, or publishes at once (Coarse, wanting any
\* number of helpers, or with workers spinning, wanting none)
CallerEnter(t, f) ==
    /\ busy' = IF f.top THEN busy + 1 ELSE busy
    /\ \/ Go(t, [f EXCEPT !.pc = "Claim"])
       \/ Cap > 0 /\ \E want \in 0 .. Cap : Go(t, [f EXCEPT !.pc = "Publish", !.want = want, !.more = want])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked>>

\* none left: a call that never published has nothing to close
\* Stall: a caller whose job has helpers counted and none yet inside claims
\* nothing, so only the workers its wake brought in can let it go on
Stalled(f) == Stall /\ job[f.j].helpers > 0 /\ ~job[f.j].helped
CallerClaim(t, f) == ~Stalled(f) /\ Claim(t, f, IF f.k = 0 THEN "Return" ELSE "Close") /\ UNCHANGED <<slot, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>
CallerClaimStore(t, f) == ClaimStore(t, f) /\ UNCHANGED <<slot, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

CallerRun(t, f) ==
    /\ RunItem(t, f, "Decide")
    /\ UNCHANGED <<slot, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

\* the nested call returned: the item it ran in is done
CallerRunNested(t, f) ==
    LET next == IF f.b + 1 = f.e THEN [f EXCEPT !.pc = "Decide", !.b = f.b + 1] ELSE [f EXCEPT !.pc = "Run", !.b = f.b + 1]
    IN /\ job' = [Touch(f.j) EXCEPT ![f.j].done = @ \cup {f.b}, ![f.j].twice = @ \/ f.b \in job[f.j].done]
       /\ Go(t, next)
       /\ UNCHANGED <<slot, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

\* wake_helpers' first step: the bump (wake_counts_live_first: the live count;
\* wake_reads_spinning_first: the spinning count)
FirstWakeStep == IF Broken("wake_counts_live_first") THEN "WakeSpawn"
                 ELSE IF Broken("wake_reads_spinning_first") THEN "WakeSpinning" ELSE "Wake"

\* poll_stop, then helpers_wanted, as a free choice: any number up to the
\* cap, against the helpers the job has now, fewer than it woke if any yielded
CallerDecide(t, f) ==
    LET polled == f.top /\ interrupt
        helpers == job[f.j].helpers
    IN /\ job' = IF polled THEN [job EXCEPT ![f.j].stopped = TRUE, ![f.j].interrupted = TRUE] ELSE job
       /\ interrupt' = (interrupt /\ ~polled)
       /\ \E want \in 0 .. Cap:
              Go(t, IF want > helpers
                    THEN [f EXCEPT !.pc = IF f.k # 0 THEN FirstWakeStep ELSE "Publish", !.want = want,
                                   !.helpers = helpers, !.more = want - helpers]
                    ELSE [f EXCEPT !.pc = "Claim"])
       /\ UNCHANGED <<slot, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, forked, busy>>

\* try_publish: reserve a free slot under the next epoch, the caller counted
CallerPublish(t, f) ==
    LET free == {s \in SlotIds : IsFree(Word(s))}
    IN /\ IF free = {}
          THEN Go(t, [f EXCEPT !.pc = "Claim"])
          ELSE \E s \in free:
                   \* publish_keeps_epoch: the epoch moves on to 1, then no further
                   LET w == IF Broken("publish_keeps_epoch") /\ Word(s).epoch > 0
                            THEN [Reserved(Word(s)) EXCEPT !.epoch = Word(s).epoch]
                            ELSE Reserved(Word(s))
                   IN /\ slot' = SetWord(slot, s, w)
                      /\ Go(t, [f EXCEPT !.pc = "PublishStore", !.k = s, !.epoch = w.epoch])
       /\ (free = {} => UNCHANGED slot)
       /\ UNCHANGED <<job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

CallerPublishStore(t, f) ==
    /\ slot' = [slot EXCEPT ![f.k].job = f.j]
    /\ Go(t, [f EXCEPT !.pc = "PublishOpen"])
    /\ UNCHANGED <<job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

CallerPublishOpen(t, f) ==
    /\ slot' = SetWord(slot, f.k, Opened(Word(f.k)))
    /\ Go(t, [f EXCEPT !.pc = FirstWakeStep])
    /\ UNCHANGED <<job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

\* wake_helpers: ask for no more helpers than there are cores free
\* (wake_ignores_busy: for all it wants), count them and bump the wake, read
\* the spinning count, start a worker if too few are live, then wake as many
\* sleepers as the spinning ones won't cover
FreeCores == IF busy < Cpus THEN Cpus - busy ELSE 0
CallerWake(t, f) ==
    LET more == IF f.more < FreeCores \/ Broken("wake_ignores_busy") THEN f.more ELSE FreeCores
    IN /\ wake' = wake + 1
       /\ job' = [job EXCEPT ![f.j].helpers = @ + more]
       /\ Go(t, [f EXCEPT !.bumped = wake + 1, !.more = more, !.want = f.helpers + more,
                          !.pc = IF Broken("wake_reads_spinning_first") THEN "WakeSpawn"
                                 ELSE IF Broken("wake_counts_live_first") THEN "WakeSome" ELSE "WakeSpinning"])
       /\ UNCHANGED <<slot, jobs, calls, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

\* every worker counted as spinning now is counted on to see this caller's
\* bump: the one it made, or (wake_reads_spinning_first) the one it will
Spinning(w) == stack[w] # <<>> /\ Top(w).pc \in {"ParkSpin", "ParkSpinSaw", "ParkSpinDone"}
CallerWakeSpinning(t, f) ==
    /\ promised' = [w \in Workers |-> IF Spinning(w) THEN (IF f.bumped # 0 THEN f.bumped ELSE wake + 1)
                                       ELSE promised[w]]
    /\ Go(t, [f EXCEPT !.pc = IF Broken("wake_reads_spinning_first") THEN "Wake"
                              ELSE IF Broken("wake_counts_live_first") THEN "Wake" ELSE "WakeSpawn", !.spun = spinning])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, gate, interrupt, forked, busy>>

CallerWakeSpawn(t, f) ==
    LET after == IF Broken("wake_counts_live_first") THEN "Wake" ELSE "WakeSome"
        g == [f EXCEPT !.pc = after]
    IN /\ IF f.more > 0 /\ live < f.want
          THEN /\ wanted' = f.want
               /\ \E r \in SpawnWorker(SetTop(t, g), live):
                      /\ stack' = r[1] /\ live' = r[2]
                      \* spawn_failure_fails_job: a thread that couldn't start fails the call
                      /\ job' = IF Broken("spawn_failure_fails_job") /\ r[2] = live
                                THEN [job EXCEPT ![f.j].failed = TRUE, ![f.j].stopped = TRUE] ELSE job
          ELSE /\ Go(t, g) /\ UNCHANGED <<wanted, live, job>>
       /\ UNCHANGED <<slot, jobs, calls, wake, spinning, indexes, promised, gate, interrupt, forked, busy>>

CallerWakeSome(t, f) ==
    LET n == f.more - f.spun
        asleep == {w \in Workers : stack[w] # <<>> /\ Top(w).pc = "ParkSleep"}
        woken(st, ws) == [w \in Threads |-> IF w \in ws THEN [st[w] EXCEPT ![Len(st[w])].pc = "ParkCompare"]
                                             ELSE st[w]]
        \* FUTEX_WAKE wakes n of the threads asleep on the word, or all if fewer
        \* (wake_wakes_none: none). A thread here that the C++ hadn't yet queued
        \* in the kernel comes back from the kernel's own compare instead, to
        \* the same next step, so the system may say it woke fewer (SchedulerTrace)
        exactly == IF Broken("wake_wakes_none") \/ n <= 0 THEN 0
                   ELSE IF n < Cardinality(asleep) THEN n ELSE Cardinality(asleep)
    IN /\ \E ws \in SUBSET asleep:
              /\ Cardinality(ws) = exactly
              /\ stack' = woken(SetTop(t, [f EXCEPT !.pc = "Claim", !.helpers = f.want, !.bumped = 0]), ws)
       /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

\* close_job: no more joins, and the caller out; wait if workers are inside.
\* In a forked child the slot is no longer this job's, and no worker exists
\* (fork_closes_wiped_slot: it closes the slot anyway)
CallerClose(t, f) ==
    LET before == Word(f.k)
        waits == before.active # 1 /\ ~Broken("close_without_waiting")
    IN /\ IF f.gone /\ ~Broken("fork_closes_wiped_slot")
          THEN Go(t, [f EXCEPT !.pc = "Return"]) /\ UNCHANGED slot
          ELSE /\ slot' = SetWord(slot, f.k, Closed(before))
               /\ Go(t, [f EXCEPT !.pc = IF waits THEN "CloseCheck" ELSE "Return", !.epoch = before.epoch,
                                  !.closed = TRUE])
       /\ UNCHANGED <<job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

WorkersGone(f) == slot[f.k].active = 0 \/ (slot[f.k].epoch # f.epoch /\ ~Broken("wait_ignores_epoch"))

\* wait_for_workers: the loop's check, `left` read, the check again, then a
\* sleep that compares `left` first
CallerCloseCheck(t, f) ==
    /\ Go(t, [f EXCEPT !.pc = IF WorkersGone(f) THEN "Return" ELSE "CloseLoadLeft"])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

CallerCloseLoadLeft(t, f) ==
    /\ Go(t, [f EXCEPT !.pc = IF Broken("wait_checks_count_first") THEN "ClosePark" ELSE "CloseRecheck",
                       !.seen = slot[f.k].left])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

CallerCloseRecheck(t, f) ==
    /\ Go(t, [f EXCEPT !.pc = IF WorkersGone(f) THEN "Return" ELSE "ClosePark"])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

CallerClosePark(t, f) ==
    /\ Go(t, [f EXCEPT !.pc = IF slot[f.k].left # f.seen THEN "CloseCheck" ELSE "CloseSleep"])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

\* the call returns what it ran into: the fork (T5), or the exit before every
\* item was claimed; then its caller thread makes its next call
CallerCloseReturn(t, f) ==
    LET j == f.j
        ended == [job EXCEPT ![j].returned = TRUE, ![j].failed = @ \/ job[j].forked \/ job[j].refused]
        popped == Pop(stack, t)
        again == popped[t] = <<>> /\ t <= Callers /\ calls[t] > 0
    IN /\ IF again
          THEN /\ job' = [ended EXCEPT ![jobs + 1] = NewJob(Items, NestAt, ThrowAt)]
               /\ jobs' = jobs + 1
               /\ calls' = [calls EXCEPT ![t] = @ - 1]
               /\ stack' = Push(popped, t, CallerFrame(jobs + 1, "Enter"))
          ELSE /\ job' = ended /\ stack' = popped /\ UNCHANGED <<jobs, calls>>
       /\ busy' = IF f.top THEN busy - 1 ELSE busy
       /\ UNCHANGED <<slot, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked>>

----------------------------------------------------------------------------
\* the worker: worker_main's WorkerStep

\* take the lowest free thread index, then the next of the spawn chain
WorkerStart(t, f) ==
    LET held == {indexes[w] : w \in Workers} \ {0}
        free == {i \in 1 .. Cap : i \notin held}
        index == CHOOSE i \in free : \A x \in free : i <= x
        g == [f EXCEPT !.pc = "Scan"]
    IN /\ free # {}
       /\ indexes' = [indexes EXCEPT ![t] = index]
       /\ IF live < wanted
          THEN \E r \in SpawnWorker(SetTop(t, g), live): stack' = r[1] /\ live' = r[2]
          ELSE Go(t, g) /\ UNCHANGED live
       /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, wanted, promised, gate, interrupt, forked, busy>>

\* the wake read before looking, then each slot's word
WorkerScan(t, f) ==
    /\ Go(t, [f EXCEPT !.pc = "ScanSlot", !.k = 1, !.observed = wake, !.joined = FALSE])
    /\ promised' = [promised EXCEPT ![t] = 0]
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, gate, interrupt, forked, busy>>

WorkerScanSlot(t, f) ==
    /\ IF f.k > NSlots
       THEN Go(t, [f EXCEPT !.pc = IF f.joined THEN "Scan" ELSE "Park"])
       ELSE IF slot[f.k].open /\ slot[f.k].epoch # f.drained[f.k]
            THEN Go(t, [f EXCEPT !.pc = "Join", !.epoch = slot[f.k].epoch])
            ELSE Go(t, [f EXCEPT !.k = f.k + 1])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

\* join_job: one more inside the job published as the epoch seen, if still open
WorkerJoin(t, f) ==
    /\ IF slot[f.k].epoch = f.epoch /\ (slot[f.k].open \/ Broken("join_ignores_open"))
       THEN /\ slot' = SetWord(slot, f.k, Joined(Word(f.k)))
            /\ Go(t, [f EXCEPT !.pc = "JoinLoad"])
       ELSE /\ Go(t, [f EXCEPT !.pc = "ScanSlot", !.k = f.k + 1]) /\ UNCHANGED slot
    /\ UNCHANGED <<job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

\* counted, so the slot holds this epoch's job; and busy, if a core is free
\* (join_ignores_busy: or if none is)
WorkerJoinLoad(t, f) ==
    LET free == busy < Cpus \/ Broken("join_ignores_busy")
    IN /\ busy' = IF free THEN busy + 1 ELSE busy
       /\ job' = IF free THEN [job EXCEPT ![slot[f.k].job].helped = TRUE] ELSE job
       /\ Go(t, [f EXCEPT !.pc = "Claim", !.j = slot[f.k].job, !.joined = TRUE, !.counted = free])
       /\ UNCHANGED <<slot, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked>>

\* a worker with no core gives its job up: it took none as it joined, or more
\* threads are busy than there are cores, and it takes itself out of their
\* count. One fewer shares the job, as its caller counts them. A worker that
\* holds a core may claim all the same: `busy` is a hint
WorkerYield(t, f) ==
    /\ ~f.counted \/ busy > Cpus
    /\ busy' = IF f.counted THEN busy - 1 ELSE busy
    /\ job' = [Touch(f.j) EXCEPT ![f.j].helpers = IF @ > 0 THEN @ - 1 ELSE 0]
    /\ Go(t, [f EXCEPT !.pc = "Leave", !.counted = FALSE, !.yielded = TRUE])
    /\ UNCHANGED <<slot, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked>>

WorkerClaim(t, f) == f.counted /\ Claim(t, f, "Leave") /\ UNCHANGED <<slot, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>
WorkerClaimStore(t, f) == ClaimStore(t, f) /\ UNCHANGED <<slot, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

WorkerRun(t, f) ==
    /\ RunItem(t, f, "Claim")
    /\ UNCHANGED <<slot, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

WorkerRunNested(t, f) ==
    LET next == IF f.b + 1 = f.e THEN [f EXCEPT !.pc = "Claim", !.b = f.b + 1] ELSE [f EXCEPT !.pc = "Run", !.b = f.b + 1]
    IN /\ job' = [Touch(f.j) EXCEPT ![f.j].done = @ \cup {f.b}, ![f.j].twice = @ \/ f.b \in job[f.j].done]
       /\ Go(t, next)
       /\ UNCHANGED <<slot, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

\* leave_job: never touching the job again, and out of the busy count; the
\* last out of a closed job bumps `left` and wakes its caller. In a forked
\* child the slot is no longer that job's, and is left alone. A worker that
\* found nothing left looks at the next slot, and not at this job again; one
\* that yielded goes to sleep, and may join this job again when woken
AfterLeave(f) == IF f.yielded THEN [f EXCEPT !.pc = "Park", !.yielded = FALSE]
                 ELSE [f EXCEPT !.pc = "ScanSlot", !.k = f.k + 1]
WorkerLeave(t, f) ==
    LET before == Word(f.k)
        last == ~f.gone /\ ~before.open /\ before.active = 1
        out == [f EXCEPT !.j = 0, !.gone = FALSE, !.counted = FALSE,
                         !.drained[f.k] = IF f.yielded THEN @ ELSE f.epoch,
                         !.drained_job[f.k] = IF f.yielded THEN @ ELSE f.j]
    IN /\ slot' = IF f.gone THEN slot ELSE SetWord(slot, f.k, Left(before))
       /\ busy' = IF f.counted THEN busy - 1 ELSE busy
       /\ Go(t, IF last THEN [out EXCEPT !.pc = "LeaveBump"] ELSE AfterLeave(out))
       /\ UNCHANGED <<job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked>>

LeaveWakes(st, k) ==
    [c \in Threads |-> IF st[c] # <<>> /\ st[c][Len(st[c])].pc = "CloseSleep" /\ st[c][Len(st[c])].k = k
                       THEN [st[c] EXCEPT ![Len(st[c])].pc = "CloseCheck"] ELSE st[c]]

WorkerLeaveBump(t, f) ==
    /\ slot' = [slot EXCEPT ![f.k].left = @ + 1]
    /\ stack' = LeaveWakes(SetTop(t, AfterLeave(f)), f.k)
    /\ UNCHANGED <<job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

\* park_worker: counted spinning, it looks at the wake while it spins (or
\* not at all, out of budget), then out of the count, then a sleep that
\* compares the wake first
WorkerPark(t, f) ==
    /\ spinning' = spinning + 1
    /\ Go(t, [f EXCEPT !.pc = "ParkSpin"])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

WorkerParkSpin(t, f) ==
    /\ \/ /\ wake # f.observed
          /\ Go(t, [f EXCEPT !.pc = "ParkSpinSaw"])
       \/ Go(t, [f EXCEPT !.pc = "ParkSpinDone"])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

WorkerParkSpinSaw(t, f) ==
    /\ spinning' = spinning - 1
    /\ Go(t, [f EXCEPT !.pc = "Scan"])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

WorkerParkSpinDone(t, f) ==
    /\ spinning' = spinning - 1
    /\ Go(t, [f EXCEPT !.pc = "ParkCompare"])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

\* the sleep's compare, which the kernel makes with it
WorkerParkCompare(t, f) ==
    /\ \/ /\ wake = f.observed \/ Broken("park_ignores_wake")
          /\ Go(t, [f EXCEPT !.pc = "ParkSleep"])
       \/ /\ wake # f.observed
          /\ Go(t, [f EXCEPT !.pc = "Scan"])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

\* idle long enough: its index given back, then out of the live count, then
\* a last look at the wake, which a caller may have bumped after counting it
\* live: then it counts itself again and looks, rather than go
WorkerExit(t, f) ==
    /\ indexes' = [indexes EXCEPT ![t] = 0]
    /\ live' = live - 1
    /\ Go(t, [f EXCEPT !.pc = "ExitRecheck"])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, wanted, promised, gate, interrupt, forked, busy>>

WorkerExitRecheck(t, f) ==
    LET held == {indexes[w] : w \in Workers} \ {0}
        free == {i \in 1 .. Cap : i \notin held}
    IN /\ IF Broken("exit_starts_replacement")
          \* what the C++ did: start another thread in its place
          THEN /\ IF wake # f.observed
                  THEN \E r \in SpawnWorker(Pop(stack, t), live): stack' = r[1] /\ live' = r[2]
                  ELSE stack' = Pop(stack, t) /\ UNCHANGED live
               /\ UNCHANGED indexes
          ELSE IF wake # f.observed /\ ~Broken("exit_without_recheck") /\ live < Cap
               THEN /\ live' = live + 1
                    /\ indexes' = [indexes EXCEPT ![t] = CHOOSE i \in free : \A x \in free : i <= x]
                    /\ Go(t, [f EXCEPT !.pc = "Scan"])
               ELSE stack' = Pop(stack, t) /\ UNCHANGED <<live, indexes>>
       /\ promised' = [promised EXCEPT ![t] = 0]
       /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, wanted, gate, interrupt, forked, busy>>

\* an idle worker may exit once asleep
MayExit(f) == IdleExit /\ f.pc = "ParkSleep"

\* a thread counted in `busy`: a caller's from its call's first step to its
\* return, a worker's while it holds a core
Busy(t) == stack[t] # <<>> /\ IF stack[t][1].kind = "caller" THEN stack[t][1].pc # "Enter" ELSE stack[t][1].counted

----------------------------------------------------------------------------
\* the environment: fork, the interpreter's exit

\* child_after_fork, in the child of a fork by thread t: only t is left. Every
\* slot is freed under a new epoch; every job t had shared fails; the job t
\* is inside as a worker stops; no thread but t is busy; and t's frames that
\* published or joined see the fork (fork_generation) and leave the slots alone
ChildAfterFork(t) ==
    LET Shared(f) == f.kind = "caller" /\ f.k # 0
        Inside(f) == f.kind = "worker" /\ f.j # 0
        frames == {stack[t][i] : i \in 1 .. Len(stack[t])}
        shared == {f.j : f \in {x \in frames : Shared(x)}}
        inside == {f.j : f \in {x \in frames : Inside(x)}}
        freed(s) == LET w == FreedByFork(Word(s))
                    IN [epoch |-> w.epoch, open |-> w.open, active |-> w.active, job |-> 0, left |-> slot[s].left]
    IN /\ slot' = IF Broken("fork_keeps_slots") THEN slot ELSE [s \in SlotIds |-> freed(s)]
       /\ job' = [j \in 1 .. MaxJobs |->
                    IF j \in shared /\ ~Broken("fork_fails_nothing")
                    THEN [job[j] EXCEPT !.forked = TRUE, !.stopped = TRUE]
                    ELSE IF j \in inside THEN [job[j] EXCEPT !.stopped = TRUE] ELSE job[j]]
       /\ stack' = [x \in Threads |->
                     IF x # t THEN <<>>
                     ELSE [i \in 1 .. Len(stack[t]) |->
                             IF Shared(stack[t][i]) \/ Inside(stack[t][i])
                             THEN [stack[t][i] EXCEPT !.gone = TRUE] ELSE stack[t][i]]]
       /\ calls' = [x \in Threads |-> IF x = t THEN calls[t] ELSE 0]
       /\ live' = IF t \in Workers THEN 1 ELSE 0
       /\ indexes' = [w \in Workers |-> IF w = t THEN indexes[w] ELSE 0]
       /\ promised' = [w \in Workers |-> 0]
       /\ spinning' = 0 /\ wanted' = 0 /\ gate' = FALSE /\ forked' = forked + 1
       /\ busy' = IF Busy(t) THEN 1 ELSE 0
       /\ UNCHANGED <<jobs, wake, interrupt>>

\* inside a body (Run), or in a caller's poll: between ranges (Decide), or
\* while it waits for its workers (CloseCheck, after each sleep)
Forking(t) == Fork /\ forked < 2 /\ stack[t] # <<>> /\ Top(t).pc \in {"Run", "Decide", "CloseCheck"}

\* a sleep that ends with no wake: its timeout (POLL_MS, IDLE_EXIT_MS), or the
\* kernel's compare finding the word moved since the thread's own. Neither is
\* fair, so neither can stand in for a wake that never comes (L1)
ParkTimeout(t) ==
    /\ stack[t] # <<>> /\ Top(t).pc = "ParkSleep"
    /\ Go(t, [Top(t) EXCEPT !.pc = "ParkCompare"])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>
CloseTimeout(t) ==
    /\ stack[t] # <<>> /\ Top(t).pc = "CloseSleep"
    /\ Go(t, [Top(t) EXCEPT !.pc = "CloseCheck"])
    /\ UNCHANGED <<slot, job, jobs, calls, wake, spinning, live, wanted, indexes, promised, gate, interrupt, forked, busy>>

ExitGateClose == AtExit /\ ~gate /\ gate' = TRUE /\ UNCHANGED <<slot, job, jobs, stack, calls, wake, spinning, live, wanted, indexes, promised, interrupt, forked, busy>>

----------------------------------------------------------------------------

Step(t) ==
    /\ stack[t] # <<>>
    /\ LET f == Top(t) IN
       IF f.kind = "caller" THEN
           CASE f.pc = "Enter" -> CallerEnter(t, f)
             [] f.pc = "Claim" -> CallerClaim(t, f)
             [] f.pc = "ClaimStore" -> CallerClaimStore(t, f)
             [] f.pc = "Run" -> CallerRun(t, f)
             [] f.pc = "RunNested" -> CallerRunNested(t, f)
             [] f.pc = "Decide" -> CallerDecide(t, f)
             [] f.pc = "Publish" -> CallerPublish(t, f)
             [] f.pc = "PublishStore" -> CallerPublishStore(t, f)
             [] f.pc = "PublishOpen" -> CallerPublishOpen(t, f)
             [] f.pc = "Wake" -> CallerWake(t, f)
             [] f.pc = "WakeSpinning" -> CallerWakeSpinning(t, f)
             [] f.pc = "WakeSpawn" -> CallerWakeSpawn(t, f)
             [] f.pc = "WakeSome" -> CallerWakeSome(t, f)
             [] f.pc = "Close" -> CallerClose(t, f)
             [] f.pc = "CloseCheck" -> CallerCloseCheck(t, f)
             [] f.pc = "CloseLoadLeft" -> CallerCloseLoadLeft(t, f)
             [] f.pc = "CloseRecheck" -> CallerCloseRecheck(t, f)
             [] f.pc = "ClosePark" -> CallerClosePark(t, f)
             [] f.pc = "CloseSleep" -> FALSE  \* until the last worker out wakes it
             [] f.pc = "Return" -> CallerCloseReturn(t, f)
       ELSE
           CASE f.pc = "Start" -> WorkerStart(t, f)
             [] f.pc = "Scan" -> WorkerScan(t, f)
             [] f.pc = "ScanSlot" -> WorkerScanSlot(t, f)
             [] f.pc = "Join" -> WorkerJoin(t, f)
             [] f.pc = "JoinLoad" -> WorkerJoinLoad(t, f)
             [] f.pc = "Claim" -> WorkerClaim(t, f) \/ WorkerYield(t, f)
             [] f.pc = "ClaimStore" -> WorkerClaimStore(t, f)
             [] f.pc = "Run" -> WorkerRun(t, f)
             [] f.pc = "RunNested" -> WorkerRunNested(t, f)
             [] f.pc = "Leave" -> WorkerLeave(t, f)
             [] f.pc = "LeaveBump" -> WorkerLeaveBump(t, f)
             [] f.pc = "Park" -> WorkerPark(t, f)
             [] f.pc = "ParkSpin" -> WorkerParkSpin(t, f)
             [] f.pc = "ParkSpinSaw" -> WorkerParkSpinSaw(t, f)
             [] f.pc = "ParkSpinDone" -> WorkerParkSpinDone(t, f)
             [] f.pc = "ParkCompare" -> WorkerParkCompare(t, f)
             [] f.pc = "ParkSleep" -> FALSE  \* until a caller wakes it
             [] f.pc = "ExitRecheck" -> WorkerExitRecheck(t, f)

Idle(t) == stack[t] # <<>> /\ MayExit(Top(t)) /\ WorkerExit(t, Top(t))

Next ==
    \/ \E t \in Threads : Step(t) \/ Idle(t)
    \/ \E t \in Threads : Forking(t) /\ ChildAfterFork(t)
    \/ \E t \in Threads : ParkTimeout(t) \/ CloseTimeout(t)
    \/ ExitGateClose

\* each thread's own steps are taken fairly; forks, exits and failures to
\* start a thread are the environment's, and need not happen
Spec == Init /\ [][Next]_vars /\ \A t \in Threads : WF_vars(Step(t))

----------------------------------------------------------------------------
\* the properties

S1 == \A j \in 1 .. MaxJobs : ~job[j].touched_after
S2 == \A j \in 1 .. MaxJobs : ~job[j].twice
S3 == /\ \A v, w \in Workers : v # w /\ indexes[v] # 0 => indexes[v] # indexes[w]
      /\ \A w \in Workers : stack[w] # <<>> /\ Top(w).pc = "Start" =>
             \E i \in 1 .. Cap : \A v \in Workers : indexes[v] # i

P1 == \A w \in Workers :
        stack[w] # <<>> /\ Top(w).pc = "ParkSleep" /\ promised[w] # 0 => Top(w).observed >= promised[w]

Waking == {"PublishStore", "PublishOpen", "Wake", "WakeSpinning", "WakeSpawn", "WakeSome"}
Leaving == \E w \in Workers : stack[w] # <<>> /\ Top(w).pc = "ExitRecheck"
\* (with more callers and workers than cores a job may be left to its caller,
\* every core busy: that is P4's, and no wake is lost by it)
P2 == SpawnFails \/ forked > 0 \/ Callers + Cap > Cpus \/
      \A t \in Threads : \A i \in 1 .. Len(stack[t]) :
        LET f == stack[t][i] IN
        (f.kind = "caller" /\ f.k # 0 /\ ~f.closed /\ job[f.j].helpers > 0 /\ f.pc \notin Waking
         /\ job[f.j].next <= job[f.j].count /\ ~job[f.j].stopped)
        => live > 0 \/ Leaving

\* an epoch names one job: a worker skips an open slot whose epoch it found
\* drained only while that slot still holds the job it drained
E == \A w \in Workers : \A k \in SlotIds :
       stack[w] # <<>> /\ stack[w][1].drained[k] # 0 /\ slot[k].open /\ slot[k].epoch = stack[w][1].drained[k]
       => slot[k].job = stack[w][1].drained_job[k]

\* once the interpreter's exit closes the gate, no range is claimed
X == \A j \in 1 .. MaxJobs : ~job[j].claimed_after_exit

\* of a call that returned: a forked child's worker stops a job whose caller
\* the child doesn't have, and which no one there will return
D == \A j \in 1 .. MaxJobs :
       job[j].returned /\ (job[j].failed \/ job[j].stopped)
       => job[j].throw \in job[j].done \/ job[j].forked \/ job[j].refused \/ job[j].interrupted

R == \A j \in 1 .. MaxJobs :
       job[j].returned => job[j].done = 1 .. job[j].count \/ job[j].failed \/ job[j].interrupted

B == busy = Cardinality({t \in Threads : Busy(t)})

\* a caller that has closed its job waits for the workers inside it, each of
\* which holds no more of it than one first claim: the wait is that long,
\* however far the caller's own claims grew
P5 == \A t \in Threads : \A i \in 1 .. Len(stack[t]) :
        LET f == stack[t][i] IN
        f.kind = "caller" /\ f.closed /\ ~f.gone =>
            \A w \in Workers : stack[w] # <<>> /\ stack[w][1].j = f.j => stack[w][1].e - stack[w][1].b <= FirstClaim

Calling == \E t \in Threads : \E i \in 1 .. Len(stack[t]) : stack[t][i].kind = "caller"
L1 == <>(~Calling /\ \A t \in 1 .. Callers : calls[t] = 0)

\* a worker newly at its first step was started by a caller at its wake's
\* spawn, finding fewer live than it wants, or by a worker at its first step
\* continuing that wake's chain
Starting == {w \in Workers : stack[w] # <<>> /\ Top(w).kind = "worker" /\ Top(w).pc = "Start"}
P3 == [][ \/ Starting' \subseteq Starting
          \/ \E t \in Threads : stack[t] # <<>> /\ Top(t).kind = "caller" /\ Top(t).pc = "WakeSpawn"
                              /\ live < Top(t).want
          \/ Starting # {} /\ live < wanted ]_vars

\* no thread is set running but onto a free core. A call's wake asks, as it
\* begins, for no more helpers than there are cores free; it starts a thread,
\* or wakes a sleeper, only having asked for one; and a worker takes a core as
\* it joins only with fewer threads busy than there are cores
Stepping(t, pc) == /\ stack[t] # <<>> /\ Top(t).kind = "caller" /\ Top(t).pc = pc
                   /\ stack'[t] # <<>> /\ stack'[t] # stack[t]
Woken == \E w \in Workers : /\ stack[w] # <<>> /\ Top(w).pc = "ParkSleep"
                            /\ stack'[w] # <<>> /\ stack'[w][Len(stack'[w])].pc = "ParkCompare"
P4 == [][ /\ \A t \in Threads : Stepping(t, "Wake") => stack'[t][Len(stack'[t])].more <= FreeCores
          /\ \A t \in Threads : Stepping(t, "WakeSpawn") /\ live' > live => Top(t).more > 0
          /\ \A t \in Threads : Stepping(t, "WakeSome") /\ Woken => Top(t).more > 0
          /\ (\E w \in Workers : ~Busy(w) /\ Busy(w)') => busy < Cpus ]_vars

=============================================================================
