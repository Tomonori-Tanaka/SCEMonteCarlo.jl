# Decision record — constrained Monte Carlo (CMC) for finite-temperature anisotropy

Status: landed (spec `261121-constrained-mc`, 2026-11-21). This record is the
standing contract for the CMC sampler. Owner: `src/cmc/` — `constraint.jl` (the
constraint, its resolution, the constrained start), `pair_move.jl` (pair move,
sweep, checks), `driver.jl` (observables, result, mover, single-chain
`run_cmc`), `lanes.jl` (direction lanes) — `src/observables.jl`
(`total_torque`, the analytic Zeeman torque, `torque_observable`),
`src/run.jl` (the mover layer), and `src/checkpoint.jl` (kind `"cmc"`). Every
gate symbol used below resolves in the "Gates" section; the statistical
validations outside CI in "Manual validation".

Primary source: P. Asselin et al., PRB 82, 054415 (2010), arXiv:1006.3507
(acceptance rule p. 7 step 7 and Eq. (A11); torque identity App. C, Eq. (C15)).
The weighted compensation follows Y. Toga et al., arXiv:1606.00333; the hybrid
(partly constrained) variant follows the VAMPIRE implementation used by
M. O. A. Ellis et al., arXiv:1706.05188.

## D1 — the constrained ensemble

Constrained sites `𝒞 = { s : site_active(s) and w_{a(s)} ≠ 0 }` with signed
per-cell-atom weights `w_a`; `M = Σ_{s∈𝒞} w_{a(s)} e_s`, `M_∥ = M·n̂`,
`M_⊥ = M − M_∥ n̂`. The sampled measure, exact at finite N, is

```
π(dξ) ∝ Π_s dΩ_s · exp(−βE(ξ)) · δ_{S²}(M̂(ξ), n̂),   δ_{S²}(M̂, n̂) = |M|² δ²(M_⊥) Θ(M_∥)
```

so that `F(n̂) = −kT ln P(n̂) + const`, `P` being the canonical density of `M̂`
per solid angle (Asselin's F). Inactive sites are excluded from `M`, from the
move set, and from every observable, and stay bitwise frozen. Signed weights
need no special case: the gauge map `ẽ_s = sign(w_s) e_s` sends the signed
problem exactly onto the `|w|` problem (compensation, sign preservation,
Jacobian, and proposal symmetry all commute with it).

**Theorem (I)** (the oracle of the geometry gate G5): when `E` is rotation
invariant (a constant, or isotropic couplings), `exp(−βE) Π dΩ_s` is invariant
under global rotations, so the constrained measure at `n̂` is the rotated image
of the one at any other direction; since `∫ dΩ_n̂ δ_{S²}(M̂, n̂) = 1`, averaging
over `n̂` recovers the unconstrained measure, and so the distribution of every
rotation-invariant quantity (`|M|`, `e_s·M̂`, `e_s·e_t`) under the constrained
measure equals its unconstrained distribution — derived without the Jacobian of
the pair move, which is what makes it an independent oracle for it.

Weights: `:auto` resolves to `H.magmoms` when present, else all ones;
`:magmoms` requires moments; an explicit vector is indexed by the cell atoms of
`H` (the reduced cell after `reduce_cell`). `magmoms ≥ 0` is enforced
(`zeeman-field.md` Z1), so signed weights only come from an explicit vector.

**Constraint, resolution, and initialization (`src/cmc/constraint.jl`).**
`MagnetizationConstraint(direction; weights)` / `(θ, φ; weights)` normalizes the
direction (`n̂ = (sinθ cosφ, sinθ sinφ, cosθ)`; zero, non-finite, or non-finite
angles are refused) and validates the weights (`:auto | :uniform | :magmoms` or
a vector of finite reals, copied); signed zeros are folded to `+0.0` so that
`==`, `isequal`, `hash` (field-wise) agree. Resolution re-checks finiteness.
Resolution against `H` (`_resolve_constraint`) refuses `:magmoms` without
moments, a weight vector of the wrong length, and `|𝒞| < 2`; it stores the
per-site weights with `site_weights[s] = 0` off `𝒞` (inactive sites included),
the ascending `constrained_sites`, and `weight_norm = Σ_{s∈𝒞}|w_s|`.
The start of a constrained chain is deterministic and consumes no RNG:
the default pattern is `e_s = sign(w_s) n̂` on `𝒞` and `n̂` on every other site;
a given `init` is rotated rigidly (every site) by the minimal rotation taking its
`M̂` to `n̂`, refused when `|M| < 1e-8 Σ_{s∈𝒞}|w_s|` (`_CMC_INIT_MIN_M`). When
`M̂` is within 1e-8 of `−n̂` (`_CMC_ANTIPARALLEL_TOL`) the minimal rotation is ill-conditioned (its plane is rounding noise), so
the rotation is the half turn about `normalize(n̂ × x̂)` (`ŷ` when `n̂ ∥ x̂`)
followed by the residual minimal rotation — the half turn alone (to rounding)
when `M̂ = −n̂`. Rotated spins are re-normalized and clamped into `[-1, 1]`.

## D2 — the pair move

For a source `i ∈ 𝒞` and partner `j`: rotate `e_i` by the symmetric Rodrigues
proposal (no flips in CMC); compensate
`e_j⊥′ = e_j⊥ − (w_i/w_j)(e_i⊥′ − e_i⊥)`; null move unless `|e_j⊥′|² < 1`;
`e_j∥′ = σ_j √(1 − |e_j⊥′|²)` with `σ_j = (e_j∥ ≥ 0 ? +1 : −1)`; null move
unless `M_∥′ > 0`; accept with

```
ℓ = −βΔE + 2 ln(M_∥′/M_∥) + ln|e_j∥| − ln|e_j∥′|
```

`ΔE` is the exact joint difference by sequential leave-one-out (the single-site
contract of `hamiltonian-tiling.md` applied twice; any body order).

The proposal is the pure function `_cmc_pair_proposal`: it returns
`(e_j′, ΔE, ℓ, M′)`, or `(e_j, NaN, −Inf, M)` for a null move, without touching
the state. `M′ = M + w_i(e_i′ − e_i) + w_j(e_j′ − e_j)` is formed once, as a
vector: the same value decides `M_∥′ > 0`, enters the Jacobian, and is what
an accepted attempt stores, so the three agree bitwise. Both null tests are
written NaN-safe (`!(s2 < 1)`, `!(M_∥′ > 0)`), so a NaN anywhere in the inputs
is a null move. A current state with `M_∥ ≤ 0` (or
NaN) is a caller error and throws, rather than producing a `log` of a negative
ratio. A partner with `e_j·n̂ = 0` exactly gives `ℓ = −Inf` with a finite `ΔE`
(always rejected; the reverse move has zero density).

`e_j′` is re-normalized and clamped into `[-1, 1]`. The constructed
`e_j⊥′ + e_j∥′ n̂` is unit only to rounding, and its components overshoot 1 in a
measurable fraction of near-axis proposals (≈ 13 % of the UN-normalized
constructions in the G4 test that aims at `e_j′ = x̂`). The division by the
computed norm alone already brings every component into `[-1, 1]` (with
correctly rounded arithmetic the computed norm is ≥ every |component| and the
rounded quotient is monotone); the clamp is kept as a free guard. The bound
matters twice: the tesseral harmonics throw a `DomainError` for `|e·ẑ| > 1`
(the Legendre recursion `dnPl` reads only `u[3]`), and a checkpoint restore
refuses any component outside `[-1, 1]` (`_validate_unit_column`). The change is
deterministic and rounding-sized, so it cannot bias the measure at any
statistical resolution; `M_∥′` and the Jacobian use `e_j′·n̂` of the
re-normalized vector, so `ℓ` is the log ratio of the move actually made. A sign
flip of `e_j′·n̂` against `σ_j` is a null move (a guard: not reachable while
`s2 < 1`, since `|e_j∥′| ≥ ~1e-8` dwarfs any rounding).

**Null moves count as attempts.** Re-drawing after a geometric failure samples
`π(x)(1 − r(x))` instead of `π` (a measured 8–13σ bias at N = 3; in the sweep,
gate G5 resolves it at 16–22σ — see the mutation record).

## D3 — partner rule, sweep, RNG (`src/cmc/pair_move.jl`)

Partner uniform over `𝒞 \ {i}` (state-independent; a same-weight-class rule is
rejected because it conserves each class's transverse sum and breaks
ergodicity). Unlike U1 of `updates-stationarity.md`, the CMC sweep consumes RNG
for partner selection and is serial only — the global `M_∥` couples every pair,
so color classes do not commute.

**One pair attempt** (`_attempt_cmc_pair!`, source `i ∈ 𝒞`), all randomness from
`site_rngs[i]` in this fixed order:

1. partner: one call `k = rand(rng, 1:|𝒞|-1)`, incremented when `k ≥ pos(i)`
   (the position of `i` in the ascending `constrained_sites`, `𝒞` below),
   `j = 𝒞[k]` — no rejection loop of our own (Random's range sampler may redraw
   internally, which is a deterministic function of the stream state);
2. rotation axis (`_random_unit`), then angle `step · randn` — the rotation of
   `_attempt_metro!` without its antipodal flip;
3. the proposal of D2; a null move (`ΔE` NaN) ends the attempt as a rejected
   attempt and draws nothing more;
4. accept when `ℓ ≥ 0`; otherwise draw `u` and accept when `ln u < ℓ` (a
   zero-density partner, `ℓ = −Inf` with finite `ΔE`, draws `u` and is
   rejected).

On accept: `config[i]`, `config[j]`, the `zrows` columns `i` and `j` (copied from
the rows `_pair_delta_energy!` left in the scratch), `dE[i] = ΔE` (the joint
change; each source is visited once per sweep), and `M ← M′`.

**One CMC sweep** (`_cmc_sweep!(st, H, β, sc, rc, scratch) -> (nacc, M)`;
internal, STYLE_GUIDE §1.6):
`M` is recomputed from scratch in `𝒞` order (nothing is carried across
sweeps, so `ChainState` is unchanged); `dE` is zeroed; the active sites are
visited in site order — a pair attempt for `s ∈ 𝒞` (the running position counter
is `pos(s)`, since `𝒞` is ascending), one `_attempt_metro!` (flip included) for
an active `w = 0` site; inactive sites are skipped and stay bitwise frozen. Then
`st.energy += _reduce_dE(H, dE)` (the fixed-order sum of the other sweeps),
`acc_metro += nacc`, `att_metro += n_active` — null moves are rejected attempts,
so `_adapt_step!` applies unchanged and `acceptance_metropolis` is the
acceptance over all attempts. The sweep returns the incrementally maintained `M`
(tests compare it with a from-scratch sum). Allocation-free (G16). The
`_CMCScratch` sizes are asserted at every sweep entry (O(1)); the constrained set
and its order live in `_ResolvedConstraint.constrained_sites`, so the scratch
needs no index array of its own.

**Checks.** At every sweep start, `|M_⊥| > 1e-10 · Σ_{s∈𝒞}|w_s|` (absolute; a
relative bound misfires on starts near the `|M_init|` door) warns once — the
compensation never reads `M_⊥`, so rounding leaves it as a random walk and a
value above the bound means the state was modified outside the sweep (this one
keeps `maxlog = 1`). Two end-of-thermalization checks are separate functions that
`run_cmc` calls once per temperature, after the final renormalization of the
thermalization phase: `_cmc_check_step_floor(st, kT, n̂)` warns when the
adapted step sits at the clamp `_STEP_MIN = 1e-3` (a high null fraction from large
weight ratios), and `_cmc_check_weak_constraint(rc, config, kT)` warns when
`M_∥ / Σ|w| < 0.05` (above the ordering temperature, or nearly cancelling
weights). Both carry `kT` and `n̂` in the message and as log keys and are NOT
rate-limited: `maxlog` counts per call site and per logger, so a rate limit would
report only the first affected temperature of a ladder, or of a series of runs
(direction scans). Gates: W0 (the sweep-level conditions) and G0d (through
`run_cmc`).

## D4 — the driver and determinism

**Mover.** `run_cmc(H, con; …)` runs the single-chain temperature loop of
`run_mc` (`_mc_loop!` → `_run_temperature!`, `run.jl`) through a *mover*
argument. The mover owns what differs: one sweep (`_mover_sweep!`), the
configuration of the `carryover = false` restart (`_mover_reinit!`; the shared
`_restart_chain!` then resets the step to `step` for every mover, in that
order), and the result type (`_mover_result`); plus a hook at the end of every
temperature's thermalization (after the final renormalization; read-only,
`_mover_after_thermalization`). `_SweepMover` is the unconstrained behavior: its
sweep is the 5-argument `_compound_sweep!(st, H, β, scs, plan)` that the PT
lanes also call (Metropolis + `or_per_metropolis` overrelaxation sweeps); its
restart is a uniform-random configuration drawn from the chain stream `st.rng`;
its result an `MCResult`; no hook. `run_mc` and an `"mc"` `resume` pass
`_SweepMover()`, so their arithmetic and RNG consumption are those of the loop
before the mover layer existed. Gate: the G15 regression pins
(`test/unit/test_regression_pins.jl`, a change detector — `run_mc` with and
without overrelaxation, `carryover` true and false over three temperatures,
`run_pt`, on a frozen copy of the F3a fixture), captured at `6cc6771` and
reproduced bitwise by every later driver change on the capture machine.
`run_cmc` refuses `or_per_metropolis` and `sweep_tasks` with an explanatory
`ArgumentError`.

`_CMCMover` holds the resolved constraint, the lane's `_CMCScratch` (its size and
the constraint's site count are asserted against `H` at construction), and a
private copy of the constrained start (copied in the constructor, so no chain can
alias it — an aliased start makes the restart a silent no-op; gate D4d). Its
sweep is `_cmc_sweep!` on `scs[1]`; the `M` the sweep returns is dropped (every
sweep recomputes `M` from the configuration, so the chain is a function of the
configuration and the RNG streams alone — the precondition of resume ≡
uninterrupted, D6). Its hook runs the two
end-of-thermalization checks of D3. Its result is a `CMCResult` whose
`constraint` carries the run's direction **bitwise** (an internal constructor
skips the normalization, which is not idempotent: about a third of normalized
vectors move by an ulp when normalized again) and the resolved per-cell-atom
weights, signed zeros folded to `+0.0`. Both movers subtype the internal
`_Mover`.

**Single chain.** Serial only (no `sweep_tasks`, no `or_per_metropolis`). The
chain stream is `Xoshiro(seed)`; it is consumed only to seed the per-site streams
when the `ChainState` is built, and every sweep draws from the per-site streams in
the order of D3. The run is bitwise reproducible for a given seed within the scope
of `pt-threads-determinism.md` P6 (same package and Julia versions, any thread
count). The start is deterministic and RNG-free (D1: the default pattern or the
rotated `init`); with `carryover = false` every temperature after the first
returns to that same start, with the step reset to `step`, and **no RNG is
consumed** — unlike `run_mc`, whose restart draws from `st.rng`. Gates: the D4
testset of `test/unit/test_cmc_driver.jl` (the restored configuration against the
default pattern written from the weights, every stream compared with a copy) and
D4d (through `run_cmc`: the first measured configuration of the second temperature
lies within one sweep of the default pattern). The G15 pins are compared only on
their capture platform class (macOS / aarch64 / Julia 1.12 or 1.13): a trajectory is not
portable — one rounding-level ΔE difference flips an accept decision and changes
the RNG consumption. The single-chain driver and the lane method share their
doors through `_cmc_setup(H, constraint, init) -> (rc, start)` (resolution, then
the constrained start). Checkpointing (D6): the file stores the constrained
start, which a `carryover = false` resume needs and which for a user `init` is
not derivable from the file's other contents.

**Direction lanes** (`src/cmc/lanes.jl`). `run_cmc(H,
constraints::AbstractVector{MagnetizationConstraint}; <the single-chain keywords>,
observables = c -> cmc_observables(H, c), ntasks = nothing, seed,
checkpoint = nothing)::Vector{CMCResult}` runs one independent single-chain
`run_cmc` per constraint (a *lane*). The single-chain keywords are listed
explicitly (as in `run_pt`), so a typo is a `MethodError` at the call; each
means the same for every lane (the same `init` is rotated onto each lane's
direction).

- **Seeds.** `master = Xoshiro(UInt64(seed))` (as `run_pt`); the lane seeds are
  `rand(master, UInt64)` drawn in lane order `k = 1, 2, …`, **all before any
  lane runs** (`_cmc_lane_seeds`). Lane `k` is the single-chain driver with its
  lane seed, so `CMCResult.seed` (and the lane's checkpoint) holds the lane seed
  and one lane is reproducible alone: `rs[k]` is bitwise `run_cmc(H,
  constraints[k]; seed = rs[k].seed, observables = observables(constraints[k]),
  …)`.
- **Temperatures.** `resolve_kt(temperature, kT)` runs once and every lane gets
  `kT = kts` — the same Float64 ladder bitwise (a kelvin ladder is converted
  once), and a one-shot iterator is consumed once.
- **Scheduling** (`_run_lane_blocks(run_lane!, lane_name, nlanes, nt)`, which
  knows nothing about CMC). `ntasks` defaults to `min(K, Threads.nthreads())` (as
  `run_pt`) and bounds the number of tasks: the lanes are split into contiguous
  blocks of `cld(K, ntasks)` lanes (`Iterators.partition`), one
  `Threads.@spawn` per block, each running its lanes in order; `ntasks = 1`
  runs them serially on the calling task. Lane `k` writes only slot `k` of the
  result vector, so the results come back in input order and are bitwise
  independent of `ntasks` and of thread scheduling: lanes share no mutable state
  (each builds its own `ChainState`, `_CMCScratch`, mover, binners,
  checkpointer), and `H` is only read. Contiguous blocks (rather than a shared
  work counter) also make a scheduling-dependent seed derivation
  deterministically visible to the gate (the lazy-seed mutant below).
- **Observables are a function of the constraint.** `observables` is
  `constraint -> Vector{Observable}`, called once per lane, in lane order, on
  the calling task, before any lane runs. A `Vector{Observable}` is refused
  with an `ArgumentError` that says why: `:M_par` and `:constraint_residual`
  (and any user observable built for a direction) measure along the constraint
  they were built for, so one vector shared by every lane would silently
  measure every lane along one direction. A non-callable value (a tuple) gets
  its own `ArgumentError`. This door cannot see inside the function, but the
  start-time observable door of D5 can: each lane's set is checked against the
  lane's constraint up front, so `c -> obs` returning one fixed vector from
  `cmc_observables` is refused before any lane runs, naming the first lane it
  does not fit (a user observable that depends on the direction is not
  inspected). Lanes with `ntasks ≥ 2` measure and finalize concurrently, so user
  observables and evaluables must not share mutable state across lanes (the
  defaults hold none: the per-measurement torque state of D5 lives with each
  chain). The
  single-chain method keeps `observables::Vector{Observable}` (agreed API; its
  docstring states the same-constraint requirement). **No `extra_observables`
  keyword in v1**: `c -> [cmc_observables(H, c); extra]` covers it with one
  mechanism.
- **Evaluables are one shared vector.** They read only the binned statistics,
  never the constraint, and `Evaluable` holds no mutable state.
- **Duplicate constraints are allowed**: each is an independent replica with
  its own lane seed (a cheap way to replicate a direction).
- **Every door before any lane runs**, the errors unwrapped: an empty vector,
  `ntasks < 1`, `resolve_kt`, one `UpdatePlan` built up front (the plan-level
  doors: sweep counts, step, nbins, seed, …), `or_per_metropolis` /
  `sweep_tasks`, a negative `checkpoint_interval` and the checkpoint path (see
  below), and per lane — whatever the observables function does — the
  constraint's resolution against `H` and its constrained start from `init`
  (the `|M_init|` door depends on each lane's weights), then the observables
  function's result type and the observable / evaluable checks. No lane is
  wasted on an argument error and none fails `K` times over.
- **Failures.** A lane that throws does not stop the others: the failure is
  logged at once (`@error "run_cmc: lane k (n̂ = …) failed; the other lanes go
  on"`, with the exception and backtrace), every lane runs (a finished lane's
  checkpoint file is complete), and then the failures are thrown together as a
  `CompositeException` of `CapturedException`s in **lane order** — the same
  shape for every `ntasks`. No public exception type is added. Recovery: pass
  `checkpoint` for long scans — the completed lanes' files return their stored
  results through `resume(file, H)`.
- **Interrupts.** A `Threads.Atomic{Bool}` stop flag is checked by each block
  before it starts a lane. An `InterruptException` raised in a lane sets it; one
  delivered to the caller while it waits for the tasks (Ctrl-C) sets it too; the
  first interrupt of a call then logs one `@warn` (no further lane starts, the
  running lanes finish first — `_cmc_lane_interrupt!`, after the flag is up),
  and the caller keeps waiting until **every** task has finished
  (`_cmc_lane_wait`), so no task outlives the call and no lane goes on writing
  its checkpoint file after `run_cmc` has thrown (two writers on one path).
  Lanes already running are **not** stopped mid-run: they finish and write
  their files. `run_cmc` then throws a bare `InterruptException()` (it takes
  precedence over lane failures, which were already logged). The shape is the
  same for `ntasks = 1`, where the interrupt arrives inside the running lane.
- **Checkpoints.** With `checkpoint = path`, lane `k` writes
  `"<stem>.lane<k>.jld2"`, `stem` = `path` without a trailing `".jld2"` in any
  letter case (stripped once), else `path` itself (`_cmc_lane_checkpoint_stem`). A
  path that names a directory (empty, ending in `/`, or an existing directory)
  or leaves an empty stem (`".jld2"`) is refused up front. Each lane file is an
  ordinary `"cmc"` file (D6) with the lane's constraint and lane seed,
  resumable alone with `resume(file, H)`. There is no resume of the whole set
  (D7): resume the unfinished lanes one by one. Files of an earlier call with
  the same stem are not removed — a lane that fails before its first write, or
  a re-run with fewer lanes, leaves stale files — so check a file's constraint
  and seed (or use a fresh stem) before reusing it.

Gates (`test/unit/test_cmc_lanes.jl`, G14), on Fmix dims (2,1,1) with six
lanes (four directions with the Fmix weights, a duplicate of lane 2, and a
`:uniform` lane), two temperatures. **G14**: the result vector at `ntasks` 2,
4, and 20 (blocks 3+3, 2+2+2, one lane per task) is bitwise the `ntasks = 1`
vector (every result-shaped field, final configurations, constraints, seeds);
lane `k` is bitwise the single-chain run with lane seed `k`, the seeds derived
**in the test** from the rule above; every lane's `:constraint_residual` is
below 1e-13 and its `:M_par` positive at every temperature, and its final
configuration's weighted magnetization — summed in the test with that lane's
weights — is parallel to that lane's `n̂` (and not to any other lane's); the
duplicate lane differs from its original. **CK**: the file names (with and
without the `.jld2` suffix, `.JLD2`, a doubled suffix; no stray names), kind
`"cmc"`, the stored direction and weights per lane, `resume(file_k, H)` of
every completed lane ≡ the lane's result; a lane interrupted mid-measure
(`_poison_pair` in lane 3 only, file at temperature 2, measure sweep 40)
resumes ≡ its uninterrupted lane, at `ntasks` 1 and 4, while every other lane —
including lane 4, which shares lane 3's task at `ntasks = 4` — completes.
**AGG**: lane 1 failing at its last measurement and lane 6 at its first, at
`ntasks` 1, 4, 20 (at 4 and 20 lane 1 is held until lane 6 has failed, so the
failures complete in reverse lane order): one `CompositeException`, all
entries `CapturedException`s, messages in lane order, one `@error` record per
failure naming the lane. **INT**: an `InterruptException` raised in lane 2 at
`ntasks = 1` and in lane 1 at `ntasks = 4`, and one delivered to the waiting
caller task at `ntasks = 4` (`schedule(caller, InterruptException(); error =
true)` from lane 3): a bare `InterruptException`; the running lanes are held
until the interrupt has fired and then sleep, so a block that went on would
visibly start its next lane — none does (exactly the running lanes' files
exist), and those files are complete at the moment `run_cmc` throws. **Doors**:
as listed above, plus a one-shot `Iterators.Stateful` ladder giving every lane
the full ladder; no checkpoint file appears.

## D5 — torque conventions

`total_torque(H, config) = Σ_{s active} G_s × e_s = −Σ e_s × ∂E/∂e_s` (full
system; `G` from `energy_gradient!`, Zeeman included; never weighted). Identity,
exact at finite N: `⟨T⟩ = −n̂ × ∂F/∂n̂`, i.e. `⟨T⟩·ê_φ = −∂F/∂θ`,
`⟨T⟩·ê_θ = (1/sinθ) ∂F/∂φ`, `⟨T⟩·n̂ = 0`, with
`ê_φ = (−sinφ, cosφ, 0)`, `ê_θ = (cosθ cosφ, cosθ sinφ, −sinθ)`. Every CMC
observable is per cell of `H` (`÷ n_cells`, `n_cells = n_sites ÷ n_cell_atoms =
prod(dims)`, as `:M`): the cell of `H` itself — the reduced cell after
`reduce_cell` — not the training cell, so `⟨T⟩/n_cells` is the gradient of
`f = F/n_cells`. Partial torques of
term-subset Hamiltonians sum to the total (plus the analytic Zeeman part);
an individual partial torque is a free-energy gradient only to O(K).

The analytic Zeeman torque is `T_Z = +MU_B_EV_T (M_μ × B)`, `M_μ = Σ_{s active}
m_{a(s)} e_s` (from `E_Z = −MU_B_EV_T Σ m (e·B)` and `T·w = −dE/dα`: a moment is
turned toward `+B`). `torque_observable(name, Hpart, H)` admits a partial
Hamiltonian only if it matches `H` in `n_cell_atoms`, `dims`, and `n_sites`, carries
no field, and every template equals (atoms, shifts, ls, folded, scaled coef) a
fitted template of `H`; the observable is bound to that `H` object and refuses a
run on any other.

**Observables.** `cmc_observables(H, con)` = `:energy`, `:energy2`,
`:torque` (`total_torque / n_cells`, Cartesian), `:M_par` (`M·n̂ / n_cells`, weight
units per cell), `:constraint_residual` (`|M_⊥|/M_∥`, relative, radians),
`:torque_frame` (`(ê_φ·T, ê_θ·T, n̂·T) / n_cells` from the same gradient
evaluation as `:torque`; averaged `(−∂f/∂θ, (1/sinθ) ∂f/∂φ, 0)`), and with a field
`:torque_zeeman` (`MU_B_EV_T (M_μ × B) / n_cells`); `cmc_evaluables()` = the
specific heat only. Definitions, units, and why χ and U are left out:
`binning-observables.md` B5 (the one place the observable conventions live).
Like `torque_observable`, the measuring functions are bound to their `H`
(`_bound_to`) and hold no mutable state. `:M`, `:M_B`, and
`:torque_zeeman` share one moment sum (`_moment_total`, summed in site order), so
the moment of `:M` and the one in the Zeeman torque agree bitwise.

*The torque frame* (`_cmc_torque_frame`, built once per `cmc_observables` call
from the resolved direction): `ê_φ = normalize(ẑ × n̂)`, `ê_θ = ê_φ × n̂`. By hand,
`ẑ × n̂ = (−n_y, n_x, 0) = sinθ (−sinφ, cosφ, 0)` and `ê_φ × n̂ = (cosθ cosφ,
cosθ sinφ, −sinθ)` — the standard spherical vectors; `(ê_θ, ê_φ, n̂)` is
right-handed (the component order `(ê_φ, ê_θ, n̂)` is chosen so that component 1
is `−∂f/∂θ`). Poles: when `|ẑ × n̂| < 1e-12` (where the azimuth of `n̂` is rounding
noise — a Float64 `θ = π` leaves `sin θ ≈ 1.2e-16`) `ê_φ = ŷ`, Gram–Schmidt
against `n̂`, and `ê_θ = ê_φ × n̂`: `(ŷ, x̂)` at the north pole, `(ŷ, −x̂)` at the
south pole — the `φ = 0` limit of the frame at both poles, whatever `φ` the
direction was built from. *One gradient per measurement* (the chain-state
torque path, below): `:torque` and `:torque_frame` share one gradient pass per
measurement, so `:torque` is bitwise what it was before `:torque_frame` existed
(the default set grew by one entry; measurements consume no RNG, so every other
statistic is unchanged — a digest of seven runs, single-chain, field, signed
weights, `carryover = false`, and lanes, was bitwise identical before and
after). *Error bars*: the error of a
projection cannot be built from the per-component errors of `:torque` — the
covariance of the Cartesian components is not kept — which is why the projection
is binned as its own observable.

*The chain-state torque path* (`_TorqueObservable`, `_MeasureScratch`,
`_chain_torque!`, `_observe` in `src/observables.jl`; `_measure_chain!` in
`src/run.jl`). The torque observables (`:torque`, `:torque_frame`,
`torque_observable`) have two bitwise-equal evaluations. Called as functions
`(config, E, H)` — the public `Observable` contract, used by `run_pt`,
`gpu_run_pt`, a wrapper of the user's, or a direct call — each evaluates
`total_torque` of its own Hamiltonian from scratch (fresh tesseral rows and the
`energy_gradient!` vector). The single-chain measurement of `run_mc` / `run_cmc`
(every lane and every `resume` included) evaluates them from the chain state
instead: `_torque_from_rows` sums `_site_grad × e_s` over the active sites in site
order — the arithmetic of `total_torque` — on the chain's own rows `st.zrows`,
which every update, renormalization, and reset keeps bitwise equal to a fresh
`_zrows` of the configuration (a row value does not depend on the `lmax` it was
tabulated with, so a term subset reads its rows as a prefix of `H`'s). The pass
runs once per measurement and Hamiltonian — a slot per Hamiltonian in the
chain's `_MeasureScratch`, valid for the measurement `stamp` it was computed at —
with per-chain scratch, so it allocates nothing and shares nothing between
chains; the default observables hold no mutable state, so one set may be shared
by concurrent lanes. The public call does not share a gradient between `:torque`
and `:torque_frame` (two passes when both are called directly or in `run_pt`).
Rejected alternative (tried during development, never released): a memo of the
last torque shared by the observables of one `cmc_observables` call, keyed on the
bitwise configuration and lock-guarded — it serialized lanes sharing one set and
recomputed when their measurements interleaved (a measured +20 % run time on two
duplicate lanes of the l02 model). Every run statistic is bitwise that of the
public call (G20; `.claude/bench_log.md` #8: digests of 12 runs — field, signed /
weight-0 / inactive sites, `carryover = false`, lanes and a shared set,
checkpoint + resume, `run_mc` and `run_pt` with the CMC set — identical between
the two evaluations).

*Measurement cost* (`.claude/bench_log.md` #8; Nd₂Fe₁₄B production models,
4×4×4, 4352 sites): one gradient pass costs 0.45–0.52 of a constrained sweep
(the sweep builds two leave-one-out coefficient vectors per attempt, the
gradient one per site), so the default set takes about a third of the wall time
at `measure_interval = 1`, 9–10 % at 5, 5 % at 10, and two partial torques that
cover the model raise this to about a half, 17 %, 9 %. The chain-state path
removed the row rebuild and 0.3–1.3 MiB of allocation per measurement — 21–25 %
of the measurement on the light pair model (l02), 3–5 % on the three-body model
(l044_c4.4); the rest is the gradient itself, which no caching removes. The
default `measure_interval` stays 1; the docstrings and the guide give the ratios.

*Start-time consistency* (`_check_cmc_observables`): the functions of `:M_par`,
`:constraint_residual`, and `:torque_frame` are tagged with the `H` and the
resolved constraint they were built for (`_ConstraintBound`); every torque
observable (`:torque`, `:torque_frame`, `torque_observable` — a
`_TorqueObservable`) carries the full `H` it was bound to. `run_cmc` (after the
constraint is resolved, before the checkpointer or the chain exist), every lane of
the lane method (in the up-front validation, so a `c -> obs` returning one fixed
set is refused before any lane runs), and `resume` of a `"cmc"` file (after the
file's own consistency door) refuse with an `ArgumentError` a torque observable
bound to another `H` object (for a term subset, the `H` of
`torque_observable(name, Hpart, H)`, not `Hpart` — without the door it would
fail only at the first measurement, after the thermalization and a checkpoint),
a set built for another `H` object, or for a direction whose chord to the run's
exceeds `1e-6`, or for per-site weights that differ by more than `1e-6 max|w|` (a
weight on an atom with no active site is not compared — it enters no
measurement), or a `:torque_frame` whose frame axes `ê_φ`, `ê_θ` differ from the
run's by more than `1e-6` (chord, each axis). Rounding-level differences (a
direction normalized twice, `:auto` vs the equal `:magmoms`, the angle and the
vector forms of the same direction, poles included) pass.
Why `1e-6`: on a configuration that satisfies the run's constraint, observables
built for a direction `δ` away report `:constraint_residual ≈ δ`, while a matched
chain keeps `|M_⊥| ≤ 1e-10 Σ|w|` (the D3 drift bound), i.e. a residual `≤ 2e-9`
whenever `M_∥/Σ|w| ≥ 0.05` (the weak-constraint bound) — `1e-6` sits ~500× above
anything a matched chain shows; and a direction mismatch below it moves `:M_par`
by `O(δ²) ≤ 1e-12` relative. The weights side is first order: within the
tolerance, `Δw ≤ 1e-6 max|w|` moves the measured `M` by up to
`1e-6 max|w| n_active` (≈ `1e-6 Σ|w|` for weights of similar size), so a matched
chain can read a residual up to ~`1e-6 Σ|w|/M_∥` and a relative `:M_par` shift
`O(1e-6 Σ|w|/M_∥)` — ~`2e-5` at the weak-constraint bound `M_∥/Σ|w| = 0.05`,
not `O(δ²)`, but still far below the statistical error of a run. *Why the frame
is compared separately*: near a pole the frame azimuth turns by `δ/sinθ` and the
frame switches to the pole convention at `|ẑ × n̂| < 1e-12`, so a direction chord
within `1e-6` can map to an O(1) frame swap — a run at `n̂ = ẑ`
(`MagnetizationConstraint(0.0, 0.0)`, pole frame `(ŷ, x̂)`) with observables from
`MagnetizationConstraint(5e-7, π/2)` (chord `5e-7`, frame `(−x̂, ŷ)` to `5e-7`)
would report its tangent components exchanged, one sign-flipped; comparing the
axes themselves makes the admitted frame within `1e-6` of the run's, axis by
axis. It costs two frame
constructions per tagged observable, no RNG. The door compares the stored parameters directly rather than
evaluating `:constraint_residual` on the start configuration: the default start
has `M ∥ n̂` under ANY positive weights (so a weight mismatch would be invisible),
a set built for `−n̂` gives a residual `≤ 0` (its `M_∥ < 0`), and a restored
chain may legitimately sit at `|M_⊥|` up to the D6 restore bound. Observables of the user's
own are not inspected; no RNG is consumed and no configuration is read.

`CMCResult.points[k].acceptance_metropolis` is the accepted fraction of all
attempts of the measurement phase (pair attempts with null moves counted as
rejections, and the hybrid single-spin attempts, pooled); `acceptance_or` is
`NaN`.

## D6 — checkpoint (`src/checkpoint.jl`)

Kind `"cmc"`, additive under schema v3 (the `gpu_pt` precedent; layout and the
older-version failure mode: `checkpoint-schema.md` C6). `run_cmc(…;
checkpoint, checkpoint_interval)` writes with the cadence of `run_mc`
(periodic every `checkpoint_interval` sweeps, the clock reset by every write,
plus the unconditional end-of-temperature boundary write of the shared
`_mc_loop!`); writing consumes no RNG.

- **What is stored beyond `"mc"`.** `_Checkpointer` carries the constraint
  record (`_constraint_record(rc)`: the direction bitwise, the resolved
  per-cell-atom weights with signed zeros folded — the same record as
  `CMCResult.constraint`) and the constrained start. `_write_header` — and
  nothing else — writes `constraint/{direction, weights, partner_rule =
  "uniform"}` and `start/config` on every write; `plan/or_per_metropolis = 0`
  and `plan/sweep_tasks = 1` are the plan's fixed values for a constrained run
  (asserted when the checkpointer is built, refused on read otherwise).
- **Why the start is stored.** The `carryover = false` restart is
  deterministic and RNG-free (D4): it returns to the start rather than drawing
  from a restored stream (`checkpoint-schema.md` C4, per-kind statement). For a user
  `init` the start is the rotated `init`, derivable from nothing else in the
  file. It is stored for every `"cmc"` file (the default pattern too), so the
  reader has one path.
- **The fingerprint is unchanged**: the constraint is run configuration, not
  model identity, and `model_fingerprint` is pinned by dependent packages'
  checkpoint formats.
- **`resume(path, H; observables = nothing, evaluables = nothing, …)`.** The
  kind and, for `"cmc"`, the constraint (refusing a `partner_rule` other than
  `"uniform"`) are read before the defaults are resolved — `cmc_observables(H,
  constraint)` / `cmc_evaluables()` for `"cmc"`, the standard lists otherwise —
  and the existing checks then run unchanged. `"mc"` and `"cmc"` share one
  code path that differs only in the mover (`_SweepMover()`, or `_CMCMover`
  rebuilt from the stored constraint and start) and the checkpointer's
  constraint record; the chain is restored verbatim (the mover holds no chain
  state). The completed-file early return is the mover's result — a
  `CMCResult` for `"cmc"`, an `MCResult` for `"mc"`; the return type gains
  `CMCResult`.
  Explicitly passed lists behave as before: the standard observables on a
  `"cmc"` file are a name mismatch. A `"gpu_pt"` or unknown kind is refused by
  name right after the kind is read, before any default is resolved.
- **Consistency door (read side, non-projecting).** With the stored `n̂` and
  weights, `M = Σ_{s∈𝒞} w_s e_s` of both `start/config` and `chain/config` must
  have `M·n̂ > 0` and `|M⊥| ≤ 1e-8 Σ|w|` (`_CMC_RESTORE_TOL`), or the file is
  refused as corrupted
  (also on the completed-file path). A rewritten direction or start that is
  still a set of unit vectors passes every other door and would resume into
  another ensemble with at most a drift warning.

Gates (`test/unit/test_cmc_checkpoint.jl`): G13 resume ≡ uninterrupted,
bitwise — results, final configuration, the result's constraint, and the chain
block of the final checkpoint file (energy, step, counters, chain and per-site
RNG words) — each interrupting the writer mid-run (`_poison_pair`, or a
poisoned evaluable for the default-argument case) with the file position
asserted: Fmix dims (2,1,1) over three temperatures with `measure_interval = 3`
and `renorm_interval = 70`, `carryover = true` (file at temperature 2, measure
sweep 160) and `carryover = false` with a user `init` (same position; the
resumed tail crosses the restart of temperature 3), the boundary-only cadence
with `carryover = false` (file at the temperature-2/3 boundary), FZ with
weights (1, −2) and a field (`measure_interval = 2`, `renorm_interval = 30`;
file at temperature 2, measure sweep 130), and `resume(path, H)` with default
arguments (file at temperature 1, measure sweep 290) and on completed files.
A mid-thermalization gate (`carryover = false` + `init`, file at
temperature 2, therm sweep 70 — inside an adaptation window) and a double
resume (that resumed run interrupted again, file at temperature 2, measure
sweep 110, written by the resumed writer; the second resume crosses the
temperature-3 restart). The final-file comparison includes `start/config` and
`constraint/{direction, weights}` as rewritten by the resumed writer. The
default-argument gate also runs on a constraint whose stored direction is not
idempotent under normalization.
RT: the stored constraint round-trips in `==`, `isequal`, `hash`, a `−0.0`
moment stored folded, the direction bitwise over 12 random directions (at
least one of which moves under a second normalization). Doors: fingerprint,
the GPU method, `partner_rule`, explicit standard observables / evaluables,
corrupted direction / weights / plan / start, a relabelled kind (`"foo"`,
`"gpu_pt"`), and the consistency door (direction rewritten to another unit
vector, start or chain rewritten to all `+x̂`; on a completed and a mid-run
file). Kinds: an `"mc"` file resumed
with default arguments still resolves the standard lists (equal to the
uninterrupted default run).

## D7 — out of scope for v1

Constrained PT, block constraints, per-site weights, |M| constraints,
overrelaxation in CMC, colour-parallel CMC sweeps, GPU, constrained
`minimize_energy`, post-processing fits (K(T), κ_lm), a resume of a whole
lane set (one file per lane, each resumed alone; D4), an `extra_observables`
keyword (D4).

## Gates

The index of every gate symbol used in this record, the tests, and the mutation
record. Files are under `test/unit/` (fixtures and test-side oracles in
`fixtures_cmc.jl`); a testset name is given by its prefix when one file holds
several. Statistical gates state their tolerance as measured σ with headroom
(the rows and the seeds are in the test files). G8, G9, G11, G12, and G21 are
manual (not CI): "Manual validation" below. G10 is not assigned.

| Gate | Test file | Testset | Oracle | Mutations it kills |
|---|---|---|---|---|
| G0 | `test_cmc_geometry.jl` | `G0: MagnetizationConstraint`, `G0: weight resolution`, `G0: constrained initialization` | every documented refusal of the constraint, resolution, and `init` doors; the default pattern and a rotated `init` give `M̂ = n̂` with `M` summed in the test | `sign(w)` dropped; unweighted `M`; inactive site in `𝒞`; `\|M_init\|` door removed or mis-scaled; non-minimal half turn; near-antiparallel branch removed; signed-zero folds removed; resolve-time finiteness check removed |
| W0 | `test_cmc_sweep.jl` | `W0: warnings fire exactly when their conditions hold` | the drift (absolute `1e-10 Σ\|w\|`), step-floor, and weak-constraint warnings against conditions constructed in the test | relative drift threshold |
| G0d | `test_cmc_driver.jl` | `G0d: end-of-thermalization warnings, through run_cmc` | the step-floor and weak-constraint warnings through `run_cmc`: once per temperature and per run, naming `kT` and `n̂`, exactly when the condition holds | hook empty or moved after the measurement; a check not called; `maxlog = 1` restored; unconstrained mover |
| G1 | `test_cmc_geometry.jl`, `test_cmc_sweep.jl` | `G1: compensation keeps M⊥ fixed`, `G1: invariants over ≥ 10⁴ moves` (and their per-fixture `G1: …`) | `\|M⊥\|` recomputed from scratch stays ≤ `1e-12 Σ\|w\|`; the incremental energy against `total_energy`; cached rows against a rebuild | `\|w_i/w_j\|` ratio; lab-frame compensation; `j = i`; `M` not updated after an accept; stale `zrows` column `j`; naive pair ΔE; `pos = s` |
| G1b | `test_cmc_sweep.jl` | `G1b: inactive site frozen and outside M; zero-weight site hybrid` | the inactive site is bitwise frozen and outside `M`; the weight-0 site moves | hybrid sites skipped |
| G2 | `test_cmc_energy.jl` | `G2: …` | the joint ΔE against the difference of two from-scratch `total_energy` contractions | naive ΔE; column `i` not restored; both columns written tentatively; partner row tabulated inside the window; an allocation inside the window |
| G3 | `test_cmc_torque.jl` | `G3: …` | `T·w` against the central difference of `total_energy` under a rigid rotation (no gradient code); closed-form single-ion signs; `ΣT = 0` for isotropic models; a hand-written Zeeman sum | torque sign; wrong axis; Zeeman double-counted; analytic Zeeman torque zero or sign-flipped |
| G4 | `test_cmc_geometry.jl` | `G4: log acceptance ratio` (and its per-fixture `G4: …`), `G4: invalid states and edge cases` | `ℓ` from an independent formula (ΔE from `total_energy`, `M` from scratch, the partner from a frame-based compensation); reversibility; null moves | Jacobian exponent; `\|z\|` ratio; `σ_j` forced to +1; unweighted `M∥′`; `M∥′ > 0` test removed; NaN-unsafe tests (both); `e_j′` not re-normalized |
| G5 | `test_cmc_sweep.jl` | `G5: theorem (I) closed forms (constant energy)` | theorem (I) (D1): rotation-invariant quantities of the constrained ensemble have their unconstrained, closed-form distributions | null move re-drawn (owner); Jacobian exponent; `\|z\|` factor; `σ_j` forced to +1 |
| G5h | `test_cmc_sweep.jl` | `G5h: hybrid w = 0 site, Langevin law` | a weight-0 spin coupled isotropically to one constrained spin follows the Langevin law against it, exactly | hybrid site attempted at `0.5β` |
| G6 | `test_cmc_sweep.jl` | `G6: N = 2 dimer torque vs quadrature` | `⟨T⟩` against `−n̂ × ∂F/∂n̂` from a deterministic quadrature of the constrained two-spin partition function `Z₂(n̂)` | Jacobian exponent; `\|z\|` factor; `σ_j` forced to +1; stale `zrows` column `j`; naive pair ΔE |
| G6d | `test_cmc_driver.jl` | `G6d: N = 2 dimer torque vs quadrature, through run_cmc` | the G6 oracle through `run_cmc` with the default step adaptation | `run_cmc` on the unconstrained mover; `n_sites` in place of `n_cells` |
| G7 | `test_cmc_sweep.jl` | `G7: N = 3 linear response K_eff = K⟨P₂(e·M̂)⟩_iso` | the O(K) identity `K_eff = K ⟨P₂(e·M̂)⟩_iso`, the average by quadrature | null move re-drawn; Jacobian exponent; `\|z\|` factor; `σ_j` forced to +1 |
| G13 | `test_cmc_checkpoint.jl` | `G13: …` | resume ≡ uninterrupted, bitwise, the writer interrupted mid-run and the file position asserted | stored direction ignored; weights or start not stored; default pattern stored for an `init`; defaults resolved before the kind; completed-file return as `MCResult`; constraint group on the first write only; `"cmc"` through the `"mc"` path; therm resume restarting the sweep count; the resumed writer storing the chain as the start; default observables through the normalizing constructor |
| RT | `test_cmc_checkpoint.jl` | `RT: the stored constraint round-trips` | `==`, `isequal`, `hash`; the direction bitwise over 12 random directions, at least one not idempotent under normalization | the reader normalizes again; weights stored unfolded |
| G14 | `test_cmc_lanes.jl` | `G14: …` | the lane vector bitwise independent of `ntasks`; lane `k` ≡ the single chain with the lane seed derived in the test from the documented rule; every lane along its own constraint | lane seeds drawn lazily; one observable vector for every lane; results in completion order; master stream advanced |
| CK | `test_cmc_lanes.jl` | `CK: …` | file names written in the test from the stem rule; per-lane resume ≡ the lane's result, also for an interrupted lane | file index off by one; stem ignoring `.jld2`; case-sensitive stem; a failing lane aborting its block |
| AGG | `test_cmc_lanes.jl` | `AGG: two failing lanes, in lane order` | one `CompositeException` of `CapturedException`s in lane order for every `ntasks`, one `@error` per failure | failures in completion order or reversed; stored bare; no `@error` |
| INT | `test_cmc_lanes.jl` | `INT: interrupts` | a bare `InterruptException`; no lane starts after it; the running lanes finish before the throw | stop flag unchecked; delivered interrupt rethrown at once; a lane's interrupt treated as a failure; no final rethrow |
| G15 | `test_regression_pins.jl` | `G15: regression pins of run_mc / run_pt (change detector)` | a change detector, not correctness: `run_mc` / `run_pt` trajectories on a frozen fixture, compared on the capture platform class only | restart from a copy of `st.rng`; overrelaxation before Metropolis in the 5-argument `_compound_sweep!` |
| G16 | `test_cmc_sweep.jl` | `G16: allocation-free sweeps` | `@allocated _cmc_sweep!(…) == 0` after warm-up | an allocation in the sweep |
| G17 | `test_cmc_torque.jl` | `G17: …` | partial torques plus the analytic Zeeman torque ≡ the total; each part against its own rotated-energy difference; the doors of `torque_observable` | partial torque on a shifted configuration; door without the template match or without `shifts`; no field door; observable not bound to its `H`; not divided by `n_cells` |
| G18 | `test_cmc_torque.jl`, `test_cmc_driver.jl` | `G18: …` | the frame against the closed-form spherical vectors at 50 random directions and the documented pole convention (orthonormal, `ê_θ × ê_φ = n̂`); each `:torque_frame` component against the central difference of `total_energy` under a rigid rotation about the closed-form axis (component 1 = `−∂E/∂θ`); a uniaxial closed form `ê_φ·T = −N K sin 2θ / n_cells`; on the chain-state path one gradient pass per measurement (the slot's evaluation count), triggered by `:torque_frame` alone and recomputed at the next measurement, both values bitwise the public calls; through `run_cmc` (public calls, via recorders), every sample the projection of the same measurement's `:torque`, which is `total_torque / n_cells` of the recorded configuration | `ê_θ = n̂ × ê_φ`; `ẑ × n̂` sign-flipped; pole branch removed; a stale slot; no sharing; the frame off the chain-state path |
| G20 | `test_cmc_torque.jl`, `test_cmc_driver.jl` | `G20: …` | property gate between two code paths: `_chain_torque!` (the chain's rows, per-chain scratch) `===` `total_torque` (fresh rows, `energy_gradient!`) for the full `H` and term subsets (per body order, and every other template) on F2g, FZ (field), F3a, F4, Fmix (inactive and weight-0 sites), for 20 random configurations and over 30 constrained sweeps with a renormalization; one evaluation per slot per measurement; `@allocated == 0` after warm-up; through `run_cmc`, the statistics of the default set plus three partial torques bitwise those of the same observables behind plain closures (the public call), also over a two-temperature `carryover = false` ladder with a renormalization every 7 sweeps and across a mid-measurement interruption resumed on the other path (both crossings); `_measure_chain!` itself takes the chain-state path: one slot per Hamiltonian (`:torque` and `:torque_frame` share `H`'s), each evaluated once per measurement | a stale slot; slot key ignored (a subset served the full torque); the run's `H` used for a subset; the last site skipped; the measurement stamp not advanced; the measurement through the public call |
| G19 | `test_cmc_driver.jl`, `test_cmc_lanes.jl`, `test_cmc_checkpoint.jl` | `G19: …` (driver), `Doors: …` (lanes, checkpoint) | a set from `cmc_observables` built for another direction, other active weights, scaled weights, or another `H` is refused before the run starts (no checkpoint file written); the same constraint, one rebuilt an ulp away, `:auto` vs `:magmoms`, and a changed weight on the inactive atom run; lanes: `c -> fixed` refused naming lane 2, admitted on duplicate lanes with results bitwise those of per-lane sets; `resume` with explicit observables for another constraint refused on mid-run and completed files. Torque observables bound to another `H` object — `:torque` of a set for an equal but distinct `H`, a term-subset torque built against it — refused by the door itself (its message, no checkpoint file) in `run_cmc`, naming lane 1 in the lane method, and at `resume` (mid-run and completed files); a subset bound to the run's `H` runs. Near a pole: a run at `n̂ = ẑ` with observables from `(θ, φ) = (5e-7, π/2)` (chord `5e-7`, inside the direction tolerance, frame exchanged) refused naming `:torque_frame`, both ways round; the angle and the vector forms of one direction (`θ = 0`, Float64 `π`, Irrational `π`, `π/2`, two generic directions, one vector scaled by 3) run both ways round | the start-time door removed; the torque-observable `H` clause removed; the frame-axis comparison removed |
| D3 | `test_cmc_sweep.jl` | `D3: RNG contract of the pair attempt`, `D3: sweep-level RNG replay (Fmix on dims (2,1,1))` | the documented draw order replayed on copies of the streams (a determinism check, not a correctness oracle) | partner by a rejection loop or from all of `𝒞`; uniform drawn when `ℓ ≥ 0`; `pos = s`; hybrid site drawing from `st.rng` |
| D4 | `test_cmc_driver.jl` | `D4: carryover = false restart is deterministic and RNG-free`, `D4: annealing ladder, carryover, and the result` | the restart against the default pattern written from the weights, every stream against a copy, the step reset; the ladder's residual and `M∥ > 0`; the result's constraint | restart drawing from `st.rng`; adapted step kept; signed-zero fold of the result weights removed; result through the normalizing constructor |
| D4d | `test_cmc_driver.jl` | `D4d: carryover = false restarts the second temperature` | the first measured configuration of the second temperature lies within one sweep of the default pattern | the chain aliasing the stored start |
| OBS | `test_cmc_driver.jl` | `OBS: definitions and normalization (n_cells = 2)` | the default observables against sums written in the test on a supercell with `n_cells ≠ n_sites`; the Zeeman torque against `μ_B Σ m e × B` | `n_sites` in place of `n_cells`; `:torque_zeeman` from the constraint weights |
| Doors | `test_cmc_driver.jl`, `test_cmc_checkpoint.jl`, `test_cmc_lanes.jl` | `Doors: …` | the documented argument and file errors, raised before any work | `or_per_metropolis` accepted; consistency door removed (either side); `"gpu_pt"` / unknown kind refused late; directory door removed; vector `observables` accepted; plan, temperature, or per-lane resolution not checked up front |
| Kinds | `test_cmc_checkpoint.jl` | `Kinds: an "mc" file resumes with the standard defaults` | an `"mc"` file resumed with default arguments ≡ the uninterrupted default run | defaults resolved by the constrained path |

## Mutation record

| Gate | Mutation | Observed shift | σ | Result |
|---|---|---|---|---|
| G2 | naive ΔE (`c_j` from the unmodified rows) | per sharing case, max \|naive − exact\| > 1e-5 (asserted lower bound); smallest measured 0.059 (F4 end pair (1,4)) | — (deterministic) | killed: `ΔE ≈ exact` and `worst < 1e-13` on all sharing cases; invisible on non-sharing pairs, as designed |
| G2 | column `i` not restored | — | — | killed: bitwise `zrows` restore on every case |
| G2 | both columns written tentatively before `ΔE_i` | O(ΔE) | — | killed: `ΔE ≈ exact` on every sharing case |
| G3 | torque sign (`e × G`) | O(T) | — | killed: rotated-energy difference, Zeeman share, G17 sum |
| G3 | wrong axis (cyclic components) | O(T) | — | killed: same assertions |
| G3 | Zeeman double-counted in `total_torque` | O(T_Z) ≈ 1e-3 eV | — | killed: rotated-energy difference on FZ, Zeeman share |
| G3/G17 | analytic Zeeman torque zero / sign flipped | O(T_Z) | — | killed: hand-written `μ_B Σ m e × B`, G17 sum on FZ |
| G17 | partial torque on a site-shifted configuration | O(T_part) | — | killed: G17 sum and per-part rotated-energy differences |
| G17 | door without the template match | — | — | killed: relabelled-atom, perturbed-coefficient, and foreign-term `Hpart` rejections |
| G17 | partial torque not divided by `n_cells` | factor 2 (dims = (2,1,1)) | — | killed: G17 sum and per-part differences |
| G2 | partner row tabulated inside the tentative-write window | — | — | killed: `zrows` bitwise intact after a harmonics `DomainError` (only that assertion; values unchanged) |
| G2 | an allocation inside the window | — | — | killed: `@allocated == 0` on F3a, F4, FZ |
| G3 | torque sign / wrong axis (closed forms) | O(T) | — | also killed by the uniaxial `T·ŷ = −N K sin 2θ` and in-plane `T·ê_θ = N K sin 2φ` checks |
| G17 | template key without `shifts` | — | — | killed: shifts-only `Hpart` rejection |
| G17 | no field door | — | — | killed: field-on-`Hpart` rejection with the field-door message |
| G17 | observable not bound to its `H` | — | — | killed: measuring on an equal but distinct `H` throws |
| G1 | compensation ratio `\|w_i/w_j\|` | O(1) partner error on mixed-sign pairs | — (deterministic) | killed: G1 `\|M⊥\| ≤ 1e-12 Σ\|w\|` on Fmix and F2w− (F2w+ is blind, as designed); G4 tallies `ref`, `null_s2`, `finite` |
| G1 | lab-frame compensation (`ẑ` in place of `n̂`) | O(1) | — | killed: G1 `\|M⊥\|` on all three fixtures; G4 tallies `ref`, `sign`, `rev_*`, null classification; the aimed-at-`x̂`/`ẑ` targets |
| G1/G4 | `j == i` admitted | — | — | killed: `AssertionError` for `i = j` on null-geometry inputs (the non-null case is caught by `_pair_delta_energy!` regardless) |
| G1/G4 | zero-weight partner assert removed | — | — | killed: the Fmix zero-weight partner must raise `AssertionError` |
| G4 | Jacobian exponent 2 → 1 | `ln(M_∥′/M_∥)` per move (> 1e-3 on ≥ 500 triples) | — | killed: tally `ℓ` (independent formula) on all five fixtures; reversibility passes, as expected |
| G4 | `\|z\|` ratio missing / inverted | `ln\|e_j∥/e_j∥′\|` per move | — | killed: tally `ℓ` on all five fixtures, and the `e_j∥ = 0 ⇒ ℓ = −Inf` case |
| G4 | `σ_j` forced to +1 | O(1) partner error when `e_j∥ < 0` | — | killed: tallies `ref`, `sign`, `rev_e`, `rev_ℓ`, `rev_ΔE`, `finite`, `null_M` |
| G4 | unweighted `M_∥′` update in the proposal | O(1) on weighted fixtures | — | killed: tallies `ℓ`, `null_M`, `rev_*` on F2w± and Fmix; invisible on uniform weights, as designed |
| G4 | `M_∥′ > 0` null test removed | — | — | killed: `DomainError` (`log` of a negative ratio) and the null-move counts |
| G4 | NaN-unsafe `s2 ≥ 1` alone / `M_∥′ ≤ 0` alone | none | — | **survives — equivalent mutants**: a NaN that reaches one test reaches the other (`s2` NaN ⇒ `e_j′` NaN ⇒ `M_∥′` NaN; `M_∥′` NaN only via a NaN `s2`), so each guard alone already makes every NaN input a null move. Both kept as defense in depth |
| G4 | NaN-unsafe, both tests | — | — | killed: a NaN proposal must return `(e_j, NaN, −Inf)` |
| G4 | sign guard `(e_j′·n̂ ≥ 0) == (σ_j > 0)` removed | none | — | **survives — guard on an unreachable region**: with `s2 < 1`, `\|e_j∥′\| ≥ ~1e-8` dwarfs any rounding, so no input flips the sign |
| G4 | `e_j′` not re-normalized | `e_j′·ẑ` one ulp above 1 | — | killed: the proposal aimed at `e_j′ = ẑ` throws `DomainError` in the harmonics; tally `domain` on the aimed-at-`x̂` proposals |
| G4 | the clamp in `_unit_clamped` removed (division only) | none | — | **survives — equivalent**: with correctly rounded arithmetic the division by the computed norm already keeps every component in `[-1, 1]`; the clamp is a guard |
| G0 | `sign(w)` dropped from the default pattern | `M̂` unchanged (Σw n̂ still ∥ n̂) | — | killed: the per-site default pattern and `M_∥ = Σ\|w\|` on Fmix |
| G0 | unweighted `M` in `_cmc_magnetization` | O(1) misrotation | — | killed: tallies `Mhat`, `axis_fixed`, `plane`; the weighted `\|M_init\|` door |
| G0 | inactive site admitted to `𝒞` | — | — | killed: Fmix `constrained_sites` / `site_weights`, the `\|𝒞\| < 2` door with the only partner inactive, the antiparallel starts, tally `Mhat` |
| G0 | `\|M_init\|` door removed | — | — | killed: `[v, −v]`, the 1e-9-tilted pair, and the F3 (2, 1, 1) case at `\|M\| = 3.5e-8` are refused |
| G0 | door scaled by `\|𝒞\|` instead of `Σ\|w\|` | threshold 3e-8 instead of 4e-8 | — | killed: F3 weights (2, 1, 1) with `\|M\| = 3.5e-8` must throw |
| G0 | door scaled by `Σ w²` | threshold 6e-8 instead of 4e-8 | — | killed: the same fixture with `\|M\| = 4.5e-8` must pass |
| G0 | half turn for every obtuse start (non-minimal) | O(1) | — | killed: tallies `axis_fixed`, `plane` (the axis `M̂₀ × n̂` is fixed) |
| G0 | near-antiparallel branch removed | `M̂ = −n̂` exactly is left unrotated | — | killed: the exact antiparallel starts (`n̂ = ẑ`, `n̂ = x̂`); tilts ≥ 1e-12 rad are handled by the plane formula alone |
| G0 | signed-zero fold of the direction / of the weights removed (inner constructor; file-based mutation, restored and `cmp`-checked) | — | — | killed: `MagnetizationConstraint(0.0, 2.0; weights = [-0.0, 1])` vs `([0, 0, 1]; weights = [0.0, 1])` must agree in `==`, `isequal`, `hash` |
| G0 | resolve-time finiteness re-check removed | — | — | killed: a weight vector mutated to NaN after construction must be refused |
| G5 | null move re-drawn instead of counted | G5: +0.022 on N=2 `⟨M_∥⟩`, +0.17 on weighted `⟨M_∥²⟩`; seen also by G6 (+5.5e-4, F2u θ=0.3) and G7 (−0.035 on `T·ê_φ/K`) | 1.3e-3 / 8.9e-3; 7.2e-5; 3.2e-3 | killed by G5, which owns it: 15.8–21.8σ across seeds (3.8× atol at the pinned seed). G6 sees it at 7.6σ with seed 5601 but only 4.3σ with another seed — not a reliable owner; G7 11σ; D3 (1227 offenders) |
| G5/G6/G7 | Jacobian exponent 2 → 1 (in the sweep) | G5 −0.33 (N=2 `⟨M_∥⟩`); G6 −8.3e-3; G7 +0.145 | 1.5e-3; 8.6e-5; 3.4e-3 | killed: 220σ / 97σ / 42σ |
| G5/G6/G7 | `\|z\|` factor missing | G5 +0.17 (N=2); G6 +4.5e-3; G7 −0.29 | 1.3e-3; 5.9e-5; 3.0e-3 | killed: 126σ / 77σ / 96σ |
| G5 | exponent 1 **and** `\|z\|` missing | N=2 equal weights: none (as designed); N=3 `P(e·n̂ < 0)` +0.061 | 8.8e-4 | killed: N=3 70σ, weighted N=2 37σ; G6 (F2w−) 18σ, G7 49σ |
| G5/G6/G7 | `σ_j` forced to +1 | G5 −0.076 (N=3 `P`); G6 +4.6e-3 (F2w−); G7 −0.050 | 3.2e-4; 5.0e-4; 3.4e-3 | killed: 240σ / 9.3σ / 15σ |
| D3 | partner by a rejection loop over `𝒞` (variable RNG consumption) | statistics unchanged (G5–G7 all < 3σ) | — | **statistically invisible, as expected** (the partner law is still uniform on `𝒞 \ {i}`); killed by the D3 RNG-contract replay (843 offenders) |
| D3 | partner drawn from all of `𝒞`, `j = i` a no-op | statistics unchanged (< 2σ) — a mixture with the identity kernel keeps `π` | — | **statistically invisible, as expected**; killed by D3 (948 offenders) |
| G1/D3 | partner drawn from all of `𝒞`, `j = i` passed to the proposal | — | — | killed: `AssertionError` in `_cmc_pair_proposal` (every sweep gate errors) |
| D3 | accept uniform drawn also when `ℓ ≥ 0` | statistics unchanged (< 2.2σ) | — | **statistically invisible, as expected** (an RNG-contract change only); killed by D3 (352 offenders) |
| G1 | `M` not updated after an accept | stale `M_∥` within the sweep | — | killed: `ArgumentError` (the stale `M_∥` turns non-positive), G1b `\|M_inc − M\| = 2.2` |
| G1/G6 | stale `zrows` column `j` after an accept | G6 +8.9e-4 (F2u θ=0.3) | 7.4e-5 | killed: G1 `rows_ok`, `worst_E` on all three fixtures; G6 12σ |
| G1b | hybrid `w = 0` sites skipped | site 7 never moves | — | killed: G1b (0 of 2000 sweeps); the measure gates are blind (no `w = 0` site there) |
| G5h | hybrid `w = 0` site attempted at `0.5β` (call-site slip in `_cmc_sweep!`) | −0.146 on `⟨e₁·e₃⟩` (exact `L(1.2) = 0.36620`) | 1.6e-3 | killed: G5h −92σ (18× atol); D3 sweep replay (48 offending sweeps). Survived all 85 tests of the first draft (before `6cc6771`) — G5h was added for it |
| G1/D3 | source position `pos = s` instead of the running count | wrong partner exclusion once `𝒞` is not a prefix of the sites | — | killed: G1 Fmix on dims (2,1,1) (`j = i`, AssertionError) and the D3 sweep replay; invisible on Fmix (1,1,1), where `constrained_sites = 1:6` |
| D3 | hybrid site drawing from the chain stream `st.rng` | statistics unchanged | — | **statistically invisible, as expected**; killed by the D3 sweep replay (300 offending sweeps, `st.rng` consumed) |
| G1/G6 | naive pair ΔE (`c_j` from the unmodified rows) | G6 −6.7e-3 (F2u θ=0.6 `T·ê_φ`) | 1.1e-4 | killed: G1 `worst_E` (incremental vs `total_energy`) on all three fixtures; G6 62σ |
| G0 | drift threshold relative (`1e-10·M_∥`) instead of absolute | — | — | killed: the no-warning case `M_∥ = 2e-3`, `\|M_⊥\| = 1e-10` (relative 5e-8) |
| G6d/D4-driver/G0d | `run_cmc` sweeping with the unconstrained `_SweepMover` | G6d (through `run_cmc`) T_x +9.83e-3, T_y −2.70e-2 — the free dimer's mean torque vanishes | 1.18e-4 / 1.15e-4 (the mutant run's own σ, which the gate divides by; the correct run has 6.0e-5 / 1.21e-4) | killed: G6d 83σ / 235σ in the gate's σ (164σ / 222σ in the correct run's σ); the ladder testset (residual, `M_∥ > 0`; 3 failures); G0d (4 failures — the unconstrained chains end with `M_∥ < 0`) |
| D4 | CMC restart draws `rand(st.rng)` | none in any result — the chain stream is never read again after the site streams are seeded | — | killed: D4 `st.rng` against its copy (the only gate that can see it, by construction) |
| D4 | CMC restart keeps the adapted step | — | — | killed: D4 `st.step == step` |
| OBS/G6d | `n_sites` in place of `n_cells` in `cmc_observables` | factor `n_cell_atoms` | — | killed: 13 OBS assertions on Fmix dims (2,1,1) (`n_cells = 2`, `n_sites = 16`); G6d T_x +4.98e-3 (166σ) |
| G0d | end-of-thermalization hook empty | — | — | killed: 5 failures + 1 error (warning counts, kT / n̂ keys) |
| G0d | weak-constraint check not called / step-floor check not called | — | — | killed: 3 / 2 failures |
| G0d | `maxlog = 1` put back on the weak-constraint warning | only the first temperature of a ladder, and the first run, report | — | killed: 2 failures (two records per two-temperature ladder; a second run reports again) |
| G15 | `_SweepMover` restart drawn from a COPY of `st.rng` (stream not advanced) | the second and third restarts repeat the first | — | killed: G15 `mc_or` (14 assertions). **Survived the first version of the pin** (two temperatures — one restart — make it an equivalent mutant); `mc_or` was extended to three temperatures and recaptured from a `git archive` of `6cc6771` |
| G15 | overrelaxation sweeps before the Metropolis sweep in the 5-argument `_compound_sweep!` | O(1) | — | killed: G15 `mc_or` 40 and `pt` 40 assertions (`mc_plain`, without overrelaxation, is blind, as designed) |
| D4d | the chain aliasing the stored start (both copies removed — `_CMCMover` and `run_cmc`), so the `carryover = false` restart is a no-op (review) | first measured configuration of the 2nd temperature 7.5e-3 from the default pattern instead of 1.0e-4 (the 2nd-temperature `⟨E⟩` of the reviewer's case −0.8594 → −0.7286) | — | killed: D4d (bound 1e-3; constant energy, step 1e-4, one sweep). Survived every test of the first draft (before `ea4f40a`). Removing only the `run_cmc` copy is now an equivalent mutant: the mover copies its start in its constructor |
| G0d | end-of-thermalization hook moved after the measurement phase (review) | the hook sees the measured end state (nearly cancelling `M`) | — | killed: the `sweeps_therm = 0` no-warning case (the start has `M_∥/Σ\|w\| = 1`) |
| OBS | `:torque_zeeman` from the constraint weights instead of the moments (review) | invisible under `:auto` (weights = moments) | — | killed: 2 assertions with explicit weights (1, −3) and `:uniform` on FZ |
| result | signed-zero fold of the resolved weights removed in `_mover_result` (review) | a `−0.0` moment reported as `−0.0` | — | killed: 3 assertions (`isequal`, `hash`, `signbit` against a constraint built from `[2, 0, 1]`) |
| doors | `or_per_metropolis` accepted silently (review) | — | — | killed: 2 assertions (the explained `ArgumentError` for any value, 0 included) |
| result | `CMCResult.constraint` built with the public, normalizing constructor | the direction moves by an ulp for about a third of directions | — | killed: 4 assertions over 12 random directions. **Survived the first version** (only n̂(0.6, 0.35), where the normalization happens to be idempotent); the random-direction loop asserts that at least one direction moves |
| G13 | reader ignores the stored direction (`ẑ`) | O(1) — another constraint | — | killed: every G13 gate (251 failures) and RT |
| RT | reader normalizes the stored direction again (public constructor) | an ulp on about a third of directions | — | killed: RT (12 failures — bitwise direction, `isequal`, `hash`, the resumed result's direction). Every G13 gate passes: n̂(0.6, 0.35) is idempotent under normalization, as the `CMCResult` row above found |
| G13 | weights not stored (the reader resolves `:auto`) | O(1) on Fmix and FZ (1, −2) | — | killed: every G13 gate (197 failures + 1 error: the boundary resume starts from a state that violates the `:auto` constraint) and RT |
| RT | weights stored unfolded (`−0.0` written) | `isequal` / `hash` only — the resumed result folds again | — | killed: RT (4 failures: `isequal`, `hash`, the stored `signbit`) |
| G13 | start not stored — the reader rebuilds the default pattern | the restart of temperature 3 goes elsewhere | — | killed: the `carryover = false` + `init` gate (22) and the boundary-only gate (20), plus the start-size door (never read); the `carryover = true` gates are blind, as designed |
| G13 | the writer stores the default pattern instead of the rotated `init` | same | — | killed: the stored-start assertion and the same two gates (43) |
| G13 | defaults resolved before reading the kind (standard observables) | — | — | killed: the default-argument gate and RT `resume(p, H)` (name-mismatch errors), and two doors that now hit the name check first |
| G13 | default evaluables resolved before reading the kind | — | — | killed: every G13 gate errors at the `_check_evaluables` door (`:susceptibility` needs `:m2`) |
| G13 | completed-file early return always builds an `MCResult` | — | — | killed: the completed-file gate (`isa CMCResult`, `.constraint`) and RT |
| G13 | `_write_header` writes the constraint group on a checkpointer's first write only | — | — | killed: every mid-run gate (the later file has no `constraint/`) and 6 doors |
| G13 | `"cmc"` resumed through the plain `"mc"` path (`_SweepMover`) | — | — | killed: every G13 gate and RT (the early return builds an `MCResult`; the unconstrained mid-run resume errors) |
| G13 | therm-phase resume restarts the sweep count at 0 (review) | the adaptation window and the phase length shift | — | killed: the mid-thermalization gate (80 failures). Survived the first draft (before `b1de3bc`) (no file stopped in thermalization) |
| G13 | the resumed writer stores the chain configuration as `start/config` (review) | the next resume's restart goes elsewhere | — | killed: the `start/config` comparison of the final file (every mid-run gate) and the double resume (25 failures). Survived the first draft (before `b1de3bc`) (the resumed writer's groups were never compared) |
| doors | consistency door removed / chain side only removed / start side only removed (review) | a rewritten direction or start resumes into another ensemble | — | killed: 4 / 1 / 2 door assertions |
| G13 | default observables rebuilt through the normalizing public constructor (review) | an ulp in `n̂` for `:M_par` / `:constraint_residual` | — | killed: the default-argument gate on the non-idempotent constraint (5 failures). Survived the first draft (before `b1de3bc`) (n̂(0.6, 0.35) is idempotent); the first fix also survived — its helper rebuilt the constraint from the direction, normalizing it again into an idempotent one — so the gate now asserts that the run's own stored direction moves under normalization |
| doors | `"gpu_pt"` / unknown kind refused only after the defaults are resolved (review) | a relabelled `"cmc"` file fails as an observable-name mismatch | — | killed: the two relabelled-kind doors |
| G13 | `chain/frozen` not restored (always `false`) (review) | none | — | **survives — equivalent mutant**: a thermalization-phase entry sets `frozen = false` itself, and nothing in the single-chain loop reads it during the measurement phase (also passes `test_checkpoint.jl`). Kept in the file for the schema's completeness |
| G14 | lane seeds drawn lazily inside each lane task from the shared master stream (order follows the scheduling) | lanes run on other seeds | — | killed: the ntasks gate, lane k ≡ single chain, the checkpoint and interrupted-lane gates (1056 failures). With contiguous blocks the draw order can never be the lane order at `ntasks ≥ 2`, so the kill does not depend on a lucky schedule |
| G14 | one observable vector (`observables(constraints[1])`) shared by every lane | `:constraint_residual` O(1) on every other lane | — | killed: the own-constraint gate (residual, `M_par`), lane k ≡ single chain, the interrupted-lane gate (73 failures). The ntasks gate is blind, as designed (the mutant is deterministic) |
| G14 | results collected in completion order (`push!` under a lock) | lanes permuted at `ntasks ≥ 2` | — | killed: the ntasks gate, lane k ≡ single chain, the checkpoint gates (921 failures) |
| G14 | lane seeds from a master stream advanced by one draw | every lane on the next seed | — | killed: lane k ≡ single chain, the interrupted-lane gate's `seed == seeds[3]` (199). The ntasks gate is blind, as designed |
| CK | lane file index off by one (`k - 1`) | `scan.lane0.jld2 … scan.lane5.jld2` | — | killed: the file-name gate and every per-lane resume (351 failures, 9 errors) |
| CK | stem rule ignoring `.jld2` (`stem = path`) | `scan.jld2.lane1.jld2` | — | killed: the file-name gates, and every resume by the documented name errors |
| CK | stem rule case-sensitive (review) | `up.JLD2.lane1.jld2` | — | killed: the suffix-case file-name gate and the `.JLD2` empty-stem door (3) |
| doors | directory door removed (review) | an existing directory `d` writes `d.lane<k>.jld2` beside it | — | killed: the directory-path door (1; the `/`-terminated and `.jld2` paths still meet the empty-stem door) |
| CK/AGG | a failing lane aborts its block (no per-lane capture) | lane 4 (same task as lane 3 at `ntasks = 4`) never runs | — | killed: the interrupted-lane gate (missing lane-4 file, a bare `ErrorException` at `ntasks = 1`) and AGG (13) |
| doors | vector `observables` accepted (door removed, the vector used for every lane) | — | — | killed: the vector-observables door (3) |
| AGG | failures collected in completion order (review) | `["fail lane 6", "fail lane 1"]` at `ntasks` 4 and 20 | — | killed: AGG (2). **Survived the first draft (before `c44f764`)** (no test with two failing lanes); the first AGG version also let it survive — six tasks on four threads started lane 6 only after lane 1 had ended, so lane 1 is now held until lane 6 has failed |
| AGG | failures reversed (review) | — | — | killed: AGG (3; every `ntasks`). Survived the first draft (before `c44f764`) |
| AGG | failures stored bare (no `CapturedException`) (review) | — | — | killed: the `all(isa CapturedException)` assertions of AGG and the interrupted-lane gate (5). Survived the first draft (before `c44f764`) |
| AGG | no `@error` record per failure (review) | — | — | killed: the log assertions of AGG and the interrupted-lane gate (5) |
| INT | stop flag not checked by the blocks (review) | lanes 2, 4, 6 start after the interrupt | — | killed: INT (b) and (c) file lists (3) |
| INT | the caller rethrows a delivered interrupt at once (stops waiting) (review) | the running lanes outlive the call | — | killed: INT (c) (1 failure, 3 errors — the lane files are incomplete or still being written when `run_cmc` throws) |
| INT | a lane's `InterruptException` treated as a failure (review) | a `CompositeException`, the blocks go on | — | killed: INT (a), (b) (6) |
| INT | the bare `InterruptException` not thrown after the lanes (review) | the call returns or throws the failures instead | — | killed: INT (a)–(c) (3). The removed rethrow of the first draft (before `c44f764`) survived every test then |
| doors | `temperature` / `kT` passed through to every lane instead of resolved once (review) | a one-shot iterator is consumed by lane 1; lanes 2, 3 get an empty ladder | — | killed: the `Iterators.Stateful` door (1 error) |
| doors | the per-lane resolution and `init` check skipped (left to the observables function / the lanes) (review) | the errors arrive from the lanes as a `CompositeException` | — | killed: the custom-observables resolution door and the one-lane `init` door (4) |
| doors | the up-front `UpdatePlan` removed (review) | plan errors arrive from the lanes, `K` times | — | killed: the `sweeps_measure = 0`, `nbins = 1`, and negative-seed doors (3) |
| G18 | `ê_θ = n̂ × ê_φ` (cross product order swapped) | `ê_θ` sign-flipped | — | killed: 165 failures — G18 frame (110), finite differences (12), uniaxial (2), the `run_cmc` sample identity (41) |
| G18 | `ẑ × n̂` sign-flipped (`ê_φ = (sinφ, −cosφ, 0)`) | both tangent components sign-flipped | — | killed: 174 failures (frame 104, finite differences 24, uniaxial 5, sample identity 41) |
| G18 | pole branch removed (threshold `0` instead of `1e-12`) | the azimuth of a Float64 `θ = π` honored | — | killed: 2 pole assertions (`MagnetizationConstraint(Float64(π), 1.3)`). **Survived the first version**, which used the Irrational `π` — `sin(π)` is exactly `0.0` for it, so that direction is the pole exactly |
| G18 | stale memo (a hit whenever the lengths agree) — the memo of the first implementation, replaced by the chain-state path | every measurement repeats the first torque | — | killed: 95 failures (OBS 4, finite differences 24, uniaxial/memo 2, the sample identity 40, G6d 1, lane resume 12) |
| G18 | `:torque_frame` evaluating its own `total_torque` (no sharing) — same first implementation | none in any value — a second gradient per measurement | — | killed: only the allocation assertion, by construction |
| G18/G20 | stale slot (computed once, never at a later stamp) | every measurement repeats the first torque | — | killed: 29 failures (G18 sharing 3, G20 paths and run statistics, G6d 1) |
| G18 | no sharing (every lookup recomputes) | none in any value — one pass per torque observable | — | killed: 3 failures, all on the evaluation count (by construction) |
| G18 | `:torque_frame` off the chain-state path (`_ConstraintBound` not forwarded to `_observe`) | none in any value — the public call, one extra gradient | — | killed: 1 failure, the evaluation count after `:torque_frame` alone |
| G20 | slot key ignored (the first slot serves every Hamiltonian) | a partial torque reads the full torque | — | killed: 23 failures (G20 subsets, G20 run statistics) |
| G20 | the run's `H` in place of the subset in `_torque_from_rows` | a partial torque reads the full torque | — | killed: 30 failures and 1 error (G20 subsets, G20 run) |
| G20 | the last site skipped in `_torque_from_rows` | the torque of one site | — | killed: 22 failures (G18, G20, G6d) |
| G20 | measurement stamp not advanced in `_measure_chain!` | every measurement of a run repeats the first torque | — | killed: 10 failures (G20 run statistics, G6d) |
| G19 | the start-time door removed | a mismatched set measures along the wrong direction | — | killed: 12 failures — `run_cmc` (6), lanes (4: `c -> fixed` refusals and no lane ran), `resume` (2) |
| G19 | the torque-observable `H` clause removed (`_TorqueObservable` bound to another `H` not inspected) | the run starts and throws at its first measurement (after the thermalization and a checkpoint write); a completed file resumes | — | killed: 9 failures — `run_cmc` (4: the door's message, a checkpoint file written), lanes (3: the message naming lane 1, lane files written), `resume` (2: mid-run and completed) |
| G19 | the frame-axis comparison removed | near a pole `:torque_frame` measures in an exchanged frame | — | killed: 2 failures (the `ẑ` vs `(5e-7, π/2)` run, both ways round) |
| G20 | the measurement through the public call (`acc.obs.f(config, energy, H)` in `_measure_chain!`) | none in any value — a row rebuild and a gradient per torque observable | — | killed: 2 failures, the slot count of `_measure_chain!` (every bitwise run gate passes, by construction) |

How the mutants were applied. Each mutant was applied in memory — the function
definitions re-evaluated into the loaded module (for the checkpoint and lane
mutants: the owning source file read, one site replaced, and the text
re-evaluated with `include_string`) — with the sources untouched and `shasum` of
`src/` identical before and after; one Julia process per mutant (`-t 4` for the
lane mutants), each running the test file that owns the gate (the driver
mutants also `test_regression_pins.jl`; the `frozen` mutant also
`test_checkpoint.jl`). An unmodified re-evaluation passes every assertion. For
the statistical gates the shift is the worst row of the gate, σ the binning error
of that row, and atol = 5σ. The mutants were run against the source layout of
their commit (`91e1448` … `c44f764`, a single `src/cmc.jl`); the later split into
`src/cmc/` moved code without changing it (results bitwise identical, the G15
pins and every bitwise gate unchanged). The G18 / G19 rows were applied
differently: `src/cmc/driver.jl` edited in place from a saved copy, one mutant
per Julia process (`-t 4`) running the owning test files, and the copy restored
(checked with `cmp`) after each. The chain-state rows (2026-11-21) the same way:
one site of `src/observables.jl`, `src/cmc/driver.jl`, or `src/run.jl` replaced
from a saved copy, `test_cmc_torque.jl` + `test_cmc_driver.jl` run in one Julia
process (`-t 4`) per mutant, the file restored and checked, and the checksum of
`src/` identical before and after the campaign. The rows for the torque-observable `H` clause, the
frame-axis comparison, and the measurement through the public call (2026-11-21,
landing fixes) the same way, each mutant running the test files that own it
(`test_cmc_driver.jl`, plus `test_cmc_checkpoint.jl` and `test_cmc_lanes.jl` for
the `H` clause).

## Manual validation (`bench/validate_cmc_*.jl`)

Statistical validation runs outside CI, each against an oracle that never calls
the constrained-MC code (the scripts' headers state the oracle, the fixture,
and the tolerance rule, fixed before the run; `bench/README.md` lists how to
run them). All runs: 2026-11-21, package HEAD `c44f764` (the scripts were
uncommitted at run time; `src/` untouched), SCEFitting `4d2f86e`, Julia
1.12.7, macOS 15.7 arm64 (Apple M4), `julia -t 4`. σ is the binning error,
pooled over independent replicas (duplicate lanes or threaded `run_mc`
replicas, `σ = √Σσ_r² / R`); σ_comb = √(σ_cmc² + σ_ref²).

| Gate / script | Oracle | Settings | Result |
|---|---|---|---|
| G8 `validate_cmc_manybody.jl` | rotated-iid reference: iid uniform spins rotated rigidly by the minimal rotation taking `M̂_w` to `n̂` are an exact sample of the `E = 0` constrained ensemble at `n̂` (that measure is invariant under rotations about its axis; the `\|M\|²` factor included), reweighted by `e^{−βE}` (`total_energy`); `ê_φ·T`, `ê_θ·T` by central differences of `total_energy` under rigid rotations (no gradient code); 64 batches for σ | F3 (3-body, time-reversal odd), F3 with weights (1, −0.6, 1.4), F4 (4-body, even), F4o (4-body ls = [1,1,1,2], odd; defined in the script), each at n̂(0.6, 0.35) and −n̂ (F3w: +n̂ only); β = 1.5/std_iid(E) (15.1, 35.0, 20.0); reference 2×10⁷ samples (Kish ESS 6–34 %), CMC 4 duplicate lanes × 2×10⁶ sweeps | **PASS**: 28 rows (ê_φ·T, ê_θ·T, M∥, n̂·T = 0 on 7 cases), worst \|dev\| 1.86σ; resolution max σ_comb / \|⟨T⊥⟩\| 0.06–0.66 % (rule ≤ 3 %). The odd models' ⟨T⟩(n̂) − ⟨T⟩(−n̂) is 1085σ (F3) and 377σ (F4o), so a chain leaking through `M∥′ ≤ 0` into the −n̂ hemisphere would be seen; the even control F4 gives 1.0σ. Runtime ≈ 4 min |
| G9 `validate_cmc_linear_response.jl` | O(K) identity K_eff/K = ⟨P₂(e·M̂)⟩_iso: the isotropic constrained measure is axially symmetric about `n̂`, so by the addition theorem a weak single-ion `−K(e·ẑ)²` gives `F(θ) = const − N K ⟨P₂(e·M̂)⟩_iso cos²θ + O(βK²N)`, and `⟨P₂(e·M̂)⟩` is a rotation invariant (theorem (I)); the right side from plain `run_mc` on the isotropic model, 4 threaded replicas, same uniform weights and active set | FL: sc 4×4×4 (N = 64), J = −1 and K = 1e-3 read back from energies (closed form of E_K checked to 2e-14); θ = π/4, φ = 0.35; kT/\|J\| = 1.4, 1.2, 0.7 (≈ 0.97, 0.83, 0.49 T_c); 4 lanes × 5×10⁵ sweeps per T; `run_mc` 4 × 5×10⁵ (OR 1) | **PASS**: K_eff/K vs ⟨P₂⟩ = 0.20602(39) vs 0.20592(20) (+0.24σ, +0.05 %), 0.31563(31) vs 0.31604(21) (−1.09σ, −0.13 %), 0.59577(15) vs 0.59594(13) (−0.89σ, −0.03 %); σ_comb/⟨P₂⟩ ≤ 0.21 % (rule ≤ 1 %); ⟨ê_θ·T⟩, ⟨n̂·T⟩ = 0 within 1.8σ. Runtime ≈ 2.7 min |
| G11 `validate_cmc_histogram.jl` | unconstrained `run_mc` histogram of \|cos θ_M\| (folded, bins of half-width 0.02, jackknifed `Evaluable` ΔF = −kT ln ρ ratio), 4 threaded replicas | sc 3×3×3 (N = 27), J = −1, kT = 1.15, K = 0.3235 from the pilot rule (O(K) βΔF = 3); θ ∈ [acos 0.95, π/2], 17 `run_cmc` lanes × 4×10⁵ sweeps, cumulative Simpson; histogram 4 × 4×10⁶ sweeps (OR 1) | **PASS**: βΔF at the 8 even nodes within 4σ_comb (worst −2.52σ at the endpoint: βΔF(θ_a → π/2) = 2.7511(41) histogram vs 2.7402(15) CMC); σ_comb = 0.004 kT (rule ≤ 0.1 kT); ⟨ê_θ·T⟩, ⟨n̂·T⟩ = 0 within 2.7σ at all 17 nodes. The histogram sits above the integral at 7 of 8 nodes by 0.0005–0.011 kT, the size of its second-order bin-width bias (≈ +0.003 kT from the reference bin) plus correlated noise. Runtime ≈ 2.4 min |
| G12 `validate_cmc_smoke.jl` | symmetry and identity preconditions (below) | l02 exchange refit from `~/jijs/magesty/2-14-1/nd2fe14b/1x1x1/magesty/l02` (fit_mfa recipe; reproduces the July fit, R²(E) = 0.977563, rmse(T) = 0.0123 eV) plus a synthetic P4₂/mnm-adapted anisotropy (Nd body-1 l = 2, +30 meV/cell, easy c; Fe–Fe l = 1 ⊗ 1 pairs < 2.6 Å, 10 meV/cell); dims (2,2,2) (544 sites, 512 active, 3810 templates); θ = 0, π/8, …, π in the a–c plane, weights `:auto` (moments Nd 0.0705, Fe 1.554 μ_B) and Fe-only (Nd hybrid); ferrimagnetic start; 600 K → 300 K, 3000 + 30000 sweeps per T, `measure_interval` 5; seeds 1204 and 2204 | **PASS** (both seeds): tiled H invariant under C4z, C2x, C2y (axial action of m_y) to 3e-14 (controls without the spin rotation change E by 0.7–3 %); ⟨n̂·T⟩ and ⟨ê_θ·T⟩ = 0 within 2.7σ on all 72 lanes; τ(0), τ(π/2), τ(π) within 2.3σ; τ(θ) + τ(π − θ) within 3.1σ; ∫₀^π τ dθ = 0 within 2.2σ; body-1 + body-2 partial torques = total to ≤ 1e-14 relative; mean residual ≤ 7e-14; acceptance 0.49–0.53; step 0.56–0.93; M∥/Σ\|w\| 0.62–0.65 (600 K), 0.84–0.86 (300 K); no SCEMonteCarlo warnings (SCEFitting reports its 10 tied alias groups, expected). ≈ 1.2–1.3 ms per lane-sweep (512 active sites, incl. three torques per 5 sweeps); 18 lanes × 2 T × 33000 sweeps in 357 s / 387 s on 4 threads |

G12 τ(θ) = ⟨ê_φ·T⟩ per cell [meV], mean of the two seeds (θ = 0, π/8, …, π;
the uniform-state T = 0 torque is −40 sin 2θ):

| weights, T | τ(0) | π/8 | π/4 | 3π/8 | π/2 | 5π/8 | 3π/4 | 7π/8 | π |
|---|---|---|---|---|---|---|---|---|---|
| `:auto`, 600 K | +0.05(5) | −2.87(7) | −4.07(9) | −2.94(7) | +0.02(6) | +2.93(7) | +4.13(7) | +2.95(7) | −0.04(5) |
| `:auto`, 300 K | −0.05(7) | −8.22(7) | −11.84(7) | −8.47(6) | −0.07(7) | +8.61(7) | +12.00(8) | +8.36(7) | +0.05(8) |
| Fe-only, 600 K | +0.01(6) | −3.03(6) | −4.04(8) | −2.97(6) | +0.05(6) | +2.82(8) | +4.07(8) | +2.77(7) | −0.00(5) |
| Fe-only, 300 K | +0.02(7) | −8.33(6) | −11.88(8) | −8.36(8) | +0.10(7) | +8.65(7) | +11.92(8) | +8.25(9) | +0.07(7) |

So K_eff/K₀ ≈ 0.10 at 600 K and 0.30 at 300 K for this synthetic model, and the
two weight choices agree within the errors (the Nd weight is 4.5 % of the Fe
weight). Notes:

- The l02 production model is isotropic (`isotropy = true`): its torque
  vanishes configuration by configuration, so G12 on it alone would be blind.
  The synthetic anisotropy is built by SCEFitting from the same crystal, so it
  carries the real space group; its magnitudes are illustrative, not
  Nd₂Fe₁₄B physics.
- Error honesty at G12 length: the seed-to-seed differences of the 24 lanes
  with nonzero τ give χ²/dof = 1.57 (rms 1.25σ; p ≈ 0.04 for 24 degrees of
  freedom), the 12 zero-τ lanes 1.24 — a ~2σ hint that the binning errors of
  6000 measurements may be somewhat optimistic there, not a measured 20 %
  under-dispersion (rms 1.25σ would correspond to ≈ 20 %, but one χ² of 24 terms
  cannot pin it). The first seed's
  four closed-path integrals were all near 2σ (+2.12, +2.00, −1.97, +2.02); the
  second seed's were −1.22, +0.95, −1.54, +0.46, with no persistent sign.
  Production error bars should come from replicate lanes (duplicate constraints,
  pooled, with the replica χ² checked).
- The `M∥′ ≤ 0` leak is loud in this implementation independently of G8: the
  next proposal throws on `M·n̂ ≤ 0` and the Jacobian takes `log` of the ratio.
  G8 adds that a silent variant would be visible statistically.

### G21 — literature reproduction: the temperature scaling of K (`validate_cmc_scaling.jl`)

Run 2026-11-22, package HEAD `3215c73` (the script uncommitted at run time;
`src/` untouched), SCEFitting `4d2f86e`, Julia 1.12.7, macOS 15.7 arm64 (Apple
M4), `julia -t 4`, 133 min wall; log
`docs/specs/261121-constrained-mc/research/validation-logs/g21.log`.

*Question.* Does `run_cmc` reproduce the known low-temperature exponents of
`K_eff(T) ∝ mⁿ` — the Callen–Callen `m³` (uniaxial) and `m¹⁰` (cubic) single-ion
laws that Asselin et al. reproduced with the same method, and Mryasov et al.'s
two-ion / single-ion decomposition of FePt (`references/mryasov2005-fept.md`)?

*Models* (sc nearest-neighbour Heisenberg ferromagnet `J Σ_bonds e·e′`, `J = −1`,
plus `K0 = 1e-3 |J|` of anisotropy): B1 `−K Σ (e^z)²`; B2 `−(K_c/2) Σ (x⁴ + y⁴ +
z⁴)` (an `l = 4` body-1 term); B3 `−d₂ Σ_{i≠j NN} e_i^z e_j^z` (`l = 1 ⊗ 1` pairs,
`6d₂ = K0`; its isotropic part shifts `J` by `d₂/3`, left in); B4 = 0.9 K0 of B3's
two-ion term + 0.1 K0 of B1's single-ion term (Mryasov's 9:1), with the two
partial torques (`torque_observable`). Every Hamiltonian was checked before any
MC against a hand-written Cartesian energy (energy differences on 120
configurations ≤ 2.1e-14 relative; `total_torque` against rigid-rotation central
differences ≤ 6.3e-9 relative; uniform-state torque = the bare constant to
1.9e-12).

*Oracle / references* (fixed before the campaign, in the script header). To
first order in the anisotropy `K_eff/K` is the average of the bare term's
harmonic over the isotropic constrained measure: `⟨P_l(e·n̂)⟩` for single-ion
terms and the bond average `⟨(3(e_i·n̂)(e_j·n̂) − e_i·e_j)/2⟩` for the two-ion term.
At leading order in `T` the first gives `n = l(l+1)/2` (3, 10) for any exchange;
the second gives `n₂ = 2 + ⟨u_i·u_j⟩/⟨u_i²⟩`, which depends on the exchange: for
nearest-neighbour exchange on the `L³` sc lattice (q ≠ 0 spin waves),
`n₂ = 2 + C_L/W_L` with `W_L = N⁻¹Σ_{q≠0} 1/(1−γ_q)`, `C_L = N⁻¹Σ_{q≠0}
γ_q/(1−γ_q)`: 2.2880 at `L = 12` (2.3405 for `L → ∞`, Watson's integral). The
literature `m²` of the two-ion part is the mean-field value (`f₂ ~ M²`), exact
only for infinite-range exchange (Mryasov's FePt exchange is long-ranged). So
B3, the B4 two-ion part, and the B4 total (`0.9 n₂ + 0.3 = 2.3592`) are gated
against the spin-wave values, and the literature values are reported with that
deviation predicted in advance.

*Protocol.* sc 12³ (N = 1728), weights `:uniform`; constraint θ = π/4, φ = 0 (B1,
B3, B4) and θ = π/8 in the xz plane (B2), as Asselin; `K_eff = −⟨ê_φ·T⟩` per spin
(uniaxial, two-ion) and `K_c,eff = −2⟨ê_φ·T⟩` (cubic), both reducing to the bare
constant at `T = 0`; `m = :M_par`. kT/|J| = 0.05 … 1.20 (19 points, m = 0.988 …
0.583, from a pilot that printed m(T) only), one carried-over ladder per lane,
2000 + 20000 sweeps per temperature, `measure_interval` 5, 8 duplicate lanes;
error bars from the lane spread (`std/√8`), never from binning. Fit: per lane, a
weighted line `log(K_eff/K) = a + n log m` over the window (pooled m ≥ 0.85; ≥
0.90 for B2 — where the local slope of the Callen–Callen `Î_{l+1/2}(L⁻¹(m))`
model stays within 4 % / 6 % of its asymptote); `n`, `a` = lane means, σ = lane
spread/√8. Pass: `|n − n_ref| ≤ 3σ + Δ_n` and `|e^a − 1| ≤ 3σ_a + Δ_a`, with the
curvature allowance of the `Î` model in the same window, doubled (`Δ_n = 0.072`,
`Δ_a = 0.004` for `l = 2`, also used for the two-ion and mixed fits; `Δ_n = 0.43`,
`Δ_a = 0.015` for `l = 4`). O(K²) check: B1 at kT = 0.42 repeated with K0/2.

| Benchmark | n (window fit) | n_ref (gate) | literature | e^a = K_eff(m→1)/K | Verdict |
|---|---|---|---|---|---|
| B1 uniaxial | 2.9950 ± 0.0005 | 3 | 3 (Callen–Callen) | 0.99994(1) | **PASS** |
| B2 cubic | 9.9593 ± 0.0035 | 10 | 10 (Callen–Callen) | 0.99948(9) | **PASS** |
| B3 two-ion | 2.2990 ± 0.0002 | 2.2880 (spin wave) | 2 (mean field) | 1.00014(1) | **PASS** (literature value off by 0.30, as predicted) |
| B4 total | 2.3650 ± 0.0004 | 2.3592 | 2.1 (Mryasov Eq. 9) | 1.00009(1) | **PASS** (literature off by 0.27, as predicted) |
| B4 two-ion part | 2.2976 ± 0.0004 | 2.2880 | 2 | 1.00014(1) | **PASS** |
| B4 single-ion part | 2.9945 ± 0.0004 | 3 | 3 | 0.99990(1) | **PASS** |

Other results: the O(K²) check gives K_eff/K = 0.71366(26) (K0) vs 0.71364(27)
(K0/2), +0.07σ; the B4 partial torques plus the exchange torque equal the total
to ≤ 1.1e-13 relative on 28 configurations (every lane's final state and 20
near-ordered ones) and the binned means to ≤ 7e-13; `K_eff/K` agrees with the
in-run O(K) average (`⟨P₂⟩`, `⟨P₄⟩`, the bond average, or B4's 0.9/0.1 mix) to
≤ 5e-4 relative everywhere except the three hottest B2 points (≤ 9e-3, where
`K_c,eff/K_c ≤ 0.035`); health: mean residual ≤ 6e-13, acceptance 0.50 ± 0.01,
adapted step 0.17–0.83, drift ≤ 1.5e-10, no warnings. Local slopes `d log K /
d log m` (lane mean of adjacent-temperature pairs): B1 3.00 at m ≈ 0.98, 2.95 at
0.85, 2.80 at 0.76, 2.61 at 0.61; B2 10.00, 9.44, 8.52, 6.76 at the same m; B3
2.29 at 0.98 rising to 2.32 at 0.80 and 2.27 at 0.61; B4 2.36 throughout
0.98–0.75, 2.30 at 0.61. The single-ion slopes follow the `Î` model's curvature
(model: 2.89 / 8.74 at m = 0.85), so the window fits sit just below the
asymptote (B1 −0.005, B2 −0.041) and the quadratic-in-log m fits on the pooled
means give 3.011 and 10.041.

Caveats:

- The exponents are tested, not T_c or absolute K; the two-ion references are
  for this exchange and this size (n₂ moves from 2.277 at L = 10 to 2.341 for
  L → ∞; one size was run). The measured 2.299 sits 0.011 above the leading-order
  value at L = 12, within the curvature allowance; nothing here separates that
  offset from higher-order spin-wave terms.
- The statistical errors are far below the curvature allowances, so the gates
  are set by the stated systematic model (the `Î` curvature, doubled, and the
  same allowance as a heuristic for the two-ion fits); a fit against the bare
  literature value fails by 9σ (B1), 12σ (B2), and 12σ (B4 single-ion) on
  statistics alone, which is that curvature, not a defect.
- `max |⟨n̂·T⟩|/σ` over the 152 lane-temperature points of a benchmark reached
  3.7 (B1) and 3.3 (B4) against an exact zero: within what 152 draws give (p ≈
  0.03 for 3.7), and consistent with the G12 note that per-lane binning errors
  can be somewhat optimistic — which is why this campaign takes every error from
  the lane spread.
- Cost: 0.59 µs per site-sweep per lane on the l ≤ 2 models; the `l = 4` cubic
  term is about 2.9× slower (B2 alone 61 min).

### G21b — the range of the two-ion term (`validate_cmc_scaling.jl --bench=B5,B6,B7`)

Run 2026-11-22, package HEAD `83f1741` (the script edits uncommitted at run
time; `src/` untouched), SCEFitting `4d2f86e`, Julia 1.12.7, macOS 15.7 arm64
(Apple M4), `julia -t 4`, 65 min wall; log
`docs/specs/261121-constrained-mc/research/validation-logs/g21b.log` (the timing
run that fixed the grid, then the campaign).

*Question.* G21 attributed B3's exponent 2.299 (not Mryasov's `m²`) to the
transverse spin-wave correlation across the anisotropic bond. That explanation
predicts more than it was used for: with the exchange kept nearest-neighbour, a
two-ion term spread over more distant pairs (whose spins are less correlated)
must bring the exponent toward 2 by a computable amount. G21b tests that
prediction.

*Models.* G21's exchange plus `E_a = −d Σ_i Σ_{δ∈D} e_i^z e_{i+δ}^z` over the
full offset set `D = {δ ≠ 0 : |δ|² ≤ r²}` (ordered pairs, uniform `d`, `|D| d =
K0`, so the `T = 0` constant is `K0` as in B3): B5 `r² = 3`, `|D| = 26` (the first
three shells); B6 `r² = 9`, `|D| = 122`; B7 = 0.9 K0 of B6's term + 0.1 K0 of B1's
single-ion term with partial torques. NN (`|D| = 6`) is G21's B3, not rerun. The
pair term is built as one directed member per `±δ` pair with twice the
coefficient; the hand-written Cartesian energy sums the full `D`, so that halving
is checked: energy differences ≤ 5.4e-14 relative, `total_torque` vs
rigid-rotation central differences ≤ 1.5e-8, uniform-state torque = the bare
constant to 1.2e-11 (all before any MC). The shells were chosen by cost: a timing
run (no torque printed) gave 1.39, 1.86, 4.34, 5.37 s per 1000 sweeps of 8 lanes
for B3, B5, B6, B7; 26 and 122 neighbours split the predicted drop from NN to 2
into steps of 0.12 and 0.09, far above the expected σ_n.

*Reference* (fixed in the script header before any MC that measured K). As for
B3, `K_eff/K = 1 − 2δ − ⟨u_i·u_j⟩_D/2` at leading order, so `n₂ = 2 +
⟨u_i·u_j⟩_D/⟨u_i²⟩`; the transverse spin waves of the NN exchange (q ≠ 0 under
the constraint, equipartition over `E = 3|J| Σ_q (1 − γ_q)|u_q|²` per component)
give `⟨u_i·u_{i+δ}⟩ ∝ N⁻¹ Σ_{q≠0} cos(q·δ)/(1 − γ_q)`, hence

`n₂(D) = 2 + Σ_{q≠0} γ^D_q/(1 − γ_q) / Σ_{q≠0} 1/(1 − γ_q)`, `γ^D_q = |D|⁻¹
Σ_{δ∈D} cos(q·δ)`,

which is B3's `C_L/W_L` for `D` = NN (checked to 1e-12). At `L = 12`: 2.2880 (NN),
2.1716 (B5), 2.0812 (B6); B7 `0.9·2.0812 + 0.3 = 2.1731`. The isotropic part of
`z z′` is an extra ferromagnetic exchange `2d/3` per pair, longer-ranged than `J`;
added to the spin-wave stiffness it moves `n₂` by −1.2e-5 (B5) and −3e-5 (B6, B7)
— negligible at `K0 = 1e-3|J|`, so it was left in the Hamiltonian and out of the
gate (the traceless part's spin-wave change is of the same `O(K/J)`, the `O(K²)`
remainder that G21's K0/2 check bounds).

*Protocol.* G21's (sc 12³, θ = π/4, φ = 0, `K_eff = −⟨ê_φ·T⟩`, 2000 + 20000 sweeps
per T, 8 lanes, lane-spread errors, per-lane weighted log–log fit over pooled m ≥
0.85, pass `|n − n_ref| ≤ 3σ_n + 0.072` and `|e^a − 1| ≤ 3σ_a + 0.004`, B7's
partial-torque identities) **except the temperature grid**, cut for cost before
the run to 9 points inside the window: kT/|J| = 0.05, 0.10, 0.15, 0.20, 0.25,
0.30, 0.38, 0.46, 0.55 (m 0.988 … 0.856). Added check, frozen with the rest:
*nearest reference* — each two-ion-only exponent lies closer to its own `n_ref`
than to the other ranges' and to 2 (the `Δ_n = 0.072` gate alone would not tell
B5 from B6, whose `n_ref` differ by 0.090).

| Benchmark | range | \|D\| | n_ref (L = 12) | n (window fit) | n − n_ref | Verdict |
|---|---|---|---|---|---|---|
| B3 (G21) | NN | 6 | 2.2880 | 2.2990 ± 0.0002 | +0.0110 | **PASS** |
| B5 | \|δ\|² ≤ 3 | 26 | 2.1716 | 2.1782 ± 0.0002 | +0.0066 | **PASS** |
| B6 | \|δ\|² ≤ 9 | 122 | 2.0812 | 2.0841 ± 0.0003 | +0.0029 | **PASS** |
| B7 total (9:1) | \|δ\|² ≤ 9 | 122 | 2.1731 | 2.1715 ± 0.0003 | −0.0016 | **PASS** |
| B7 two-ion part | \|δ\|² ≤ 9 | 122 | 2.0812 | 2.0843 ± 0.0003 | +0.0031 | **PASS** |
| B7 single-ion part | — | — | 3 | 2.9944 ± 0.0003 | −0.0056 | **PASS** |

All `T → 0` intercepts `e^a` are 1 within 1.1e-4; the nearest-reference check
passes for all three ranges (each measured `n` is 0.084–0.127 from the next
reference); B7's partial torques plus the exchange torque equal the total to ≤
3.7e-13 relative on 28 configurations, the binned means to ≤ 6.9e-13;
`K_eff/K` agrees with the in-run O(K) pair average (over `D`) to ≤ 1.4e-4 relative;
health: mean residual ≤ 3.5e-14, acceptance 0.50, drift ≤ 2.2e-10, no warnings.
The local slopes are flat across the window (B5 2.17–2.20, B6 2.08–2.09, B7
2.16–2.18). Against the literature: the two-ion exponent goes 2.299 → 2.178 →
2.084 toward Mryasov's `m²`, and the 9:1 mix gives 2.1715, 0.07 above Mryasov's
`m^2.1` (it was 0.27 above at NN range).

Caveats:

- **The references are for the simulated 12³ lattice, and the bulk values are
  higher.** The same formula gives, from `L = 12` to 24, 48, 96: NN 2.2880,
  2.3151, 2.3280, 2.3343 (→ 2.3405, Watson); B5 2.1716, 2.2029, 2.2179, 2.2252;
  B6 2.0812, 2.1147, 2.1312, 2.1394 — a finite-size shift of about 0.05–0.06 for
  every range (slightly larger for longer ranges: their `γ^D_q` weights the
  long-wavelength modes that a small lattice cuts off). So the agreement is with
  the `L = 12` prediction, and the closeness of the mix to 2.1 is partly a
  finite-size effect: in bulk, this NN exchange with the 122-neighbour two-ion term
  would give about `0.9·2.15 + 0.3 ≈ 2.23`. Reaching Mryasov's 2.1 in bulk needs a
  longer-ranged exchange as well (his FePt exchange extends over 5 unit cells).
  The script header's draft said the shift grows strongly with the range; that
  informational sentence was corrected after the run with the numbers above (it
  never entered a gate).
- The deviations `n − n_ref` (+0.011, +0.007, +0.003) are all positive and shrink
  with the range; they are inside the curvature allowance and nothing here
  separates them from higher-order spin-wave terms. The 3σ statistical part of
  the allowance is ≤ 0.001, so the gates are again set by the stated systematic
  `Δ_n`.
- `max |⟨n̂·T⟩|/σ` (per-lane binning error, against an exact zero) reached 3.93
  on B6 over 72 lane-temperature points (2.79 B5, 2.56 B7): p ≈ 0.006 for 72 normal
  draws, a further hint — with G12's and G21's 3.7 — that the per-lane binning
  errors are somewhat optimistic. No G21b error bar uses them (all come from the
  lane spread).
- The grid was cut (9 temperatures, all in the window, vs G21's 12 in the window
  plus 7 above it), so G21b has no local slopes for m < 0.85.
- Cost: the campaign took 65 min (B5 527 s, B6 1501 s, B7 1866 s) against the
  38 min projected from the timing run; the same ~1.7× excess over a short timing
  run as G21's B3 (61 s per temperature in G21 vs 31 s in this timing run),
  cause not investigated (no other Julia process was running at the start, but
  the machine was shared with other sessions and load was not logged). A quick `--bench=B5,B6,B7` run at L = 6 (a smoke test,
  after the freeze) printed a FAIL of the sample-wise partial-torque identity:
  1.1e-12 relative against the 1e-12 bound, at kT up to 1.0 where `|T|` is small.
  The absolute mismatch, ~1e-13, matches the rounding residue of the exchange
  torque (exactly zero mathematically), so this is summation rounding, not a
  defect; the bound was left unchanged and the campaign's value is 3.7e-13.
