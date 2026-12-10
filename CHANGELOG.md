# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Maintenance

- **Julia 1.13 support** (2026-12-11): the test-only JET bound is widened to
  `0.11, 0.12, 0.13` (JET 0.11 does not install on Julia 1.13), CI runs the suite
  on Julia 1.12 and 1.13, and the G15 regression pins — which Julia 1.13.5
  reproduces without a recapture — are compared on both.

### Documentation

- **Constrained-MC literature reproduction, gate G21** (2026-11-22):
  `bench/validate_cmc_scaling.jl` (manual, not CI) measures the exponent of
  `K_eff(T) ∝ mⁿ` on an sc 12³ ferromagnet — single-ion uniaxial 2.9950(5) and
  cubic 9.959(4) (Callen–Callen 3 and 10), nearest-neighbour two-ion 2.299
  (spin-wave 2.288; the literature `m²` is mean-field), and Mryasov's 9:1
  two-ion + single-ion mix 2.365 with partial torques 2.298 / 2.995. All pass
  their pre-registered gates; results in `docs/specs/constrained-mc.md`,
  "Manual validation". New literature note `references/mryasov2005-fept.md`.
  Extension G21b (`--bench=B5,B6,B7`): spreading the two-ion term over 26 and 122
  neighbours moves its exponent to 2.178 and 2.084 (spin-wave predictions 2.172,
  2.081 at L = 12) and the 9:1 mix to 2.172 (prediction 2.173), confirming the
  range dependence predicted before the run.

- **The cubic-Heisenberg tutorial states the tiling-template contract**
  (2026-08-24). Its one-atom `AllImages` basis is a template, not a model of the
  reference cell: both ends of a self-image pair carry the same spin there, so the
  single column is the constant `e₁·e₁ ≡ 1` and becomes the nearest-neighbor bond
  only once `TiledHamiltonian` expands the images into distinct sites. That is why
  the coefficient is set by hand rather than fitted — SCEFitting's `SCEDataset` now
  refuses such a basis outright. The note also gives the fitting route (a supercell
  with `MinimumImage`; 3×3×3 yields the same single isotropic SALC) and says why the
  one-atom cell is used anyway: it lets `dims` take any `L`, which the finite-size
  sweep needs.

### Added

- **Constrained Monte Carlo (CMC) for the finite-temperature magnetic
  anisotropy** (2026-11-21; spec `docs/specs/261121-constrained-mc/`, decision
  record `docs/specs/constrained-mc.md`). `run_cmc(H, constraint)` samples the
  canonical ensemble restricted to a fixed direction `n̂` of the weighted
  magnetization `M = Σ_{s∈𝒞} w_{a(s)} e_s` (the measure with the `|M|²` factor of
  the delta function on the sphere, so `⟨T⟩ = −n̂ × ∂F/∂n̂` exactly at finite N)
  with the Asselin pair move: a symmetric rotation of the source, a weighted
  compensation by a partner drawn uniformly from the constrained set, the
  Jacobian `2 ln(M∥′/M∥) + ln|e_j∥| − ln|e_j∥′|`, null moves counted as rejected
  attempts, and the exact joint two-spin ΔE for any body order. Signed
  per-cell-atom weights (negative for an antiparallel sublattice), weight-0
  sublattices moved by single-spin Metropolis (hybrid CMC), inactive sites
  frozen. The sweep is serial (one attempt per active site, each from its own
  site stream) and bit-reproducible for a fixed seed at any thread count; the
  start is deterministic (the default pattern `sign(w) n̂`, or a given `init`
  rotated rigidly onto `n̂`) and a `carryover = false` restart consumes no RNG.
  `run_cmc(H, constraints::AbstractVector)` runs one independent lane per
  constraint over threads (lane seeds from a master stream in lane order, results
  in input order and bitwise independent of `ntasks`; observables passed as a
  function of the constraint; per-lane checkpoint files
  `<stem>.lane<k>.jld2`; failing lanes reported together in lane order as one
  `CompositeException`, interrupts stop new lanes and wait for running ones).
  New exports: `run_cmc`, `MagnetizationConstraint` (`direction` or `(θ, φ)`,
  `weights = :auto | :uniform | :magmoms | vector`), `CMCResult`,
  `cmc_observables` (`:energy`, `:energy2`, `:torque` per cell of `H`, `:M_par`,
  `:constraint_residual`, `:torque_frame`, and `:torque_zeeman` with a field —
  `docs/specs/binning-observables.md` B5), `cmc_evaluables` (the specific heat),
  `torque_observable` (the torque of a term-subset Hamiltonian, for the
  single-ion / two-ion split); new public (unexported) `total_torque` (the
  full-system `Σ G_s × e_s`, Zeeman part included). Checkpoint kind `"cmc"`
  (additive under schema v3; stores the constraint — the direction bitwise — and
  the constrained start; `docs/specs/checkpoint-schema.md` C6). Validated by
  in-suite statistical gates (a theorem-based oracle for the measure, dimer and
  three-spin quadratures, the hybrid Langevin law) and by manual runs
  (`bench/validate_cmc_*.jl`: rotated-iid references for 3- and 4-body models,
  the O(K) linear-response identity, unconstrained histograms, and a Nd₂Fe₁₄B
  production smoke). Guide `docs/src/guide/constrained_mc.md`, theory page
  `docs/src/theory/constrained_mc.md`.

- **`:torque_frame` and a start-time observable check for constrained runs**
  (2026-11-21, review fixes to the CMC feature above; decision record
  `docs/specs/constrained-mc.md` D5, `docs/specs/binning-observables.md` B5).
  `cmc_observables` adds `:torque_frame = (ê_φ·T, ê_θ·T, n̂·T) / n_cells`, the
  torque in the spherical frame of the constraint direction (component 1 is
  `−∂f/∂θ`; the `φ = 0` frame at the poles), from the same gradient evaluation
  as `:torque`, so `:torque` and every other statistic are bitwise unchanged.
  It is binned as its own observable because the error of a projection cannot
  be built from the per-component errors of `:torque` (no covariance is kept).
  `run_cmc` (single chain and every lane, before any lane runs) and `resume` now
  refuse with an `ArgumentError` a set from `cmc_observables` built for another
  `H` or another constraint (direction more than 1e-6 away, other per-site
  weights, or — near a pole — a `:torque_frame` whose frame axes differ), and a
  torque observable (`:torque`, `torque_observable`) bound to another `H` —
  previously such a set silently measured along the wrong direction, including a
  lane function `c -> obs` returning one fixed vector.
  Measurement cost (decision record D5, `.claude/bench_log.md` #8): inside
  `run_mc` / `run_cmc` (lanes and `resume` included) the torque observables
  (`:torque`, `:torque_frame`, `torque_observable`) are evaluated from the
  chain's own tesseral rows with per-chain scratch — one allocation-free
  gradient pass per Hamiltonian and measurement, `:torque` and `:torque_frame`
  sharing it, every value bitwise that of the public call; the default
  observables hold no mutable state, so one set may be shared by concurrent
  lanes. A direct call of a torque observable, or one in `run_pt`, evaluates
  `total_torque` on its own (the same values). Measured on the Nd₂Fe₁₄B
  production models (4×4×4) against evaluating every torque through
  `total_torque`: the torque work of a measurement −21–25 % on the pair model
  (l02), −3–5 % on the three-body model (l044_c4.4); allocation per measurement
  of the l02 default set 295 KiB → 736 B (the boxing of the returned values).
  The rest is the gradient itself, about half a constrained sweep per pass, so
  `measure_interval` is the lever (the `run_cmc` docstring and the guide give
  the measured shares: about a third of the wall time at the default
  `measure_interval = 1`, 9–10 % at 5, 5 % at 10). Smaller
  changes: the `CMCResult` table labels its columns `torque_x/y/z` and points to
  `:torque_frame` for projection error bars; the positional (direction, weights)
  constructor of `MagnetizationConstraint` is internal (use the keyword forms);
  `torque_observable` errors name the argument order `(name, Hpart, H)`; the
  weak-constraint warning says that weights are per cell atom (do not
  `reduce_cell` below the magnetic cell). The guide's numerical statements were
  corrected: the example's `K₂` is a genuine second-order effect, the
  Nd₂Fe₁₄B replica χ² is a ~2σ hint (production error bars from replicate
  lanes), and `m³` is a guide while `⟨P₂⟩_iso` is the exact O(K) reference.

- **External field — constant per-atom moments in a uniform field**
  (2026-08-22; spec `docs/specs/260822-zeeman-field/`, decision record
  `docs/specs/zeeman-field.md`). `TiledHamiltonian(...; magmoms, field)` on
  all three constructor forms adds `E_Z = −MU_B_EV_T Σ_s m_{a(s)} (e_s·B)`
  (`magmoms` in μ_B per training-cell atom, `field` in tesla; the moment of a
  site is `m μ_B e_s`, so a ferromagnet aligns with `+B`; eV-fitted model
  assumed, as `temperature` assumes). The term is represented as one body-1
  `ScaledTerm` per moment-carrying atom, appended after the fitted terms
  (`coef = 1.0`, no `(4π)` scale — the one exception to scale-once), so the
  energy / update / gradient / device kernels, the overrelaxation axis (now the
  total local field), the colouring, `_site_energy_scale`, and the fingerprint
  see it through the ordinary term machinery — **no kernel changes**.
  `H.terms[1:H.n_fitted_terms]` are the fitted SALCs, the rest synthetic
  (`ScaledTerm` is public tier — the "fitted only" reading of `H.terms` is
  gone); `show` reports the split and the field. New: `MU_B_EV_T` (exported,
  the value and name of SLCEDynamics' constant), `has_field`, `zeeman_energy`
  (public, unexported), observables `:M = Σ_active m e / n_cells` (μ_B per
  training cell) with `magmoms` and `:M_B = M·B̂` with a field, the guide
  `docs/src/guide/field.md`. A moment-carrying site no fitted cluster touches
  is active in a field (it owns an instance) and frozen / excluded without one;
  `magmoms` without a field is bitwise the field-free Hamiltonian apart from
  the recorded moments. `model_fingerprint` mixes the moments and the field
  explicitly — only when given — and checkpoints carry an informational
  `zeeman/{magmoms, field}` group. **Dependent packages**: the Zeeman part is already
  in `energy_gradient!` when `has_field(H)` — a consumer applying its own
  field (SLCEDynamics' `b_ext`) must assert against it; that assertion does
  not exist on the dependent side yet (open follow-up there). `MU_B_EV_T` is
  exported like `KB_EV`; SLCEDynamics exports an equal constant of the same
  name, so a session loading both must qualify it. The device gates were
  re-claimed on an A100 by `bench/bench_gpu_zeeman.jl` (all pass on CUDA;
  `.claude/bench_log.md` #4).

- **Claude Code development procedure, aligned with Magesty.jl** (2026-08-22).
  `Makefile` (`setup` / `test-unit` / `test-aqua` / `test-jet` / `test-all` /
  `docs` / `test-ci` / `ci-local` / `bench-*`; every test target pins
  `JULIA_NUM_THREADS=4`); `.claude/agents/` (Tier 1 `code-reviewer`, the
  four-axis panel, `test-runner`, `profiler`, `spec-reviewer`, `git-helper`,
  `release-helper`, each tuned to this package's kernels, determinism
  contracts, coupled sites, and test map); the `no-japanese` PostToolUse hook
  (wired by the gitignored `.claude/settings.json`); `mcp-setup.md` +
  `.mcp.json`; `CLAUDE.md` gains Core / Implementation / Language rules, the
  Makefile test table, Performance guidelines, the spec-folder workflow
  (`docs/specs/_template/`, `docs/specs/README.md` — which also indexes the
  existing decision records), design notes (`DESIGN_NOTES.md`,
  `docs/design-notes/README.md`), and the working principles / review tiers;
  `CONTRIBUTING.md`, `SECURITY.md`, issue / PR templates, `CompatHelper.yml`,
  `TagBot.yml`. `.claude/` is now tracked except the settings files, so
  `.claude/bench_log.md` (the GPU validation record) is in the repository.
  One deliberate difference from Magesty: local commits on `main` need no
  per-commit confirmation; remote operations still do.
- **`gpu_run_pt` — replica exchange over device chains** (decision record
  `docs/specs/gpu-prototype.md` G8). One `GPUChainState` per rung sharing one
  uploaded `GPUTiledHamiltonian`, rungs round-robin on the backend queue; the
  swap rule runs on the host over the host-side incremental energies
  (`_swap_accepts`, shared bit-for-bit with `run_pt`'s lanes) and an accepted
  exchange swaps device array references only. Same `PTResult` as `run_pt`;
  device scope: Metropolis-only rungs (`acceptance_or = NaN`), host
  measurement / renormalization / thermalization-only step adaptation
  (checkpoint/resume followed as G8b — next bullet). Bitwise reproducible for
  a fixed (seed, backend, workgroupsize, package + Julia version); the keyed
  device chains are different realizations than any CPU chain (the standing
  P6-breaking scope of the GPU path). `GPUChainState.config` / `.zrows` lose `const` to carry the
  payload swap — the moved/stayed partition is pinned exhaustively in
  `test/unit/test_gpu_pt.jl`, alongside a composition gate (exchange-free
  ladder ≡ independent device chains, bitwise) and the dimer closed-form
  marginal oracle on an exchanging ladder.

- **`gpu_run_pt` checkpoint/resume (G8b).** Checkpoint kind `"gpu_pt"` — an
  additive extension of schema v2 (`docs/specs/checkpoint-schema.md`): per
  rung, config + verbatim incremental energy + `(dev_seed, sweep_index)` +
  step/counters (the keyed device RNG has no stream state, so two integers
  replace the CPU chain's Xoshiro words); `workgroupsize` is stored and reused
  on resume (determinism scope). Writes at segment boundaries + the
  therm→measure boundary, no end-of-run write (as `run_pt`); each lane write
  downloads the device state fresh — a checkpointed run is bitwise identical
  to an uncheckpointed one (gated). Resume entry:
  `resume(path, gH::GPUTiledHamiltonian)`; each driver refuses the other
  kind's file by name. Gates in `test/unit/test_checkpoint.jl` (no-perturb,
  bit-identical mid-measure resume with the file position asserted, interval-0
  boundary resume, kind/fingerprint guards).

### Changed

- **`resume` defaults follow the file's kind** (with constrained MC). The
  `observables` / `evaluables` keywords of `resume(path, H)` now default to
  `nothing`, resolved after the file's kind is read: the standard lists for
  `"mc"` / `"pt"` files (as before), `cmc_observables(H, constraint)` with the
  stored constraint and `cmc_evaluables()` for `"cmc"` files. The return type is
  `Union{MCResult, PTResult, CMCResult}`. `resume(path, gH::GPUTiledHamiltonian)`
  accepts `nothing` for both keywords too (resolved to the standard lists).
  Explicitly passed lists behave as before.
- The API reference is split into three pages (`docs/src/api/index.md`,
  `constrained_mc.md`, `internals.md`).
- **Checkpoint schema v3 — `model_fingerprint` changes for every model
  (`BREAKING` for stored checkpoints, pre-release).** The fingerprint mixer
  was plain FNV-1a, which carries a `Float64` sign bit only into the top hash
  bit: an even number of sign flips anywhere in the payload cancelled exactly,
  so a checkpoint could resume against a reversed field (`B → −B` on an odd
  number of moment-carrying atoms) or against two negated coefficient-tensor
  entries. The mixer now folds the top half into the bottom after every
  multiply and finishes with a murmur avalanche; the Zeeman work's interim
  double-mix of the field words is removed. v2 files are refused by the
  version check; dependent packages storing `model_fingerprint`
  (SCESpinDynamics) inherit the change. Gated by a mixer property test (every
  single-bit flip and every pair of sign flips changes the output, and the
  old mixer is shown to collide) and portable pins (`docs/specs/checkpoint-schema.md` C3).
- `model_fingerprint` is documented as not machine-portable for SCEFitting
  models: the LAPACK-built SALC `folded` tensors differ in their last bits
  between BLAS builds (macOS vs ubuntu CI, 2026-08-22), so a checkpoint resumes
  on the machine family that wrote it. The field-free fingerprint pin now checks
  a frozen copy of the pre-Zeeman hash plus hand-built terms instead of a SALC
  model's numeric value.
- **Revived as the spin-only carve-out of SLCEMonteCarlo.jl (2026-08-12).**
  History is the SCEMonteCarlo era of that repository up to `90b6395`; the
  package gets a new UUID (SLCEMonteCarlo.jl kept the original) and depends on
  the revived spin-only SCEFitting.jl (its new UUID replaces the original one,
  which SLCE.jl kept). Post-carve-out SLCEMonteCarlo.jl fixes that apply to
  spin-only code are backported individually below, each citing its upstream
  SHA.

### Fixed — backports from SLCEMonteCarlo.jl (2026-07-25..08-12)

Every SLCEMonteCarlo.jl fix committed after the carve-out point was audited
against this snapshot (4 classification passes; each defect verified present in
the spin-only code before porting). Ported, with each code site citing its
upstream SHA:

- `ae697c7` — the device gradient replica divides the radial removal by `r²`,
  matching the host fix the revived SCEFitting carries (SLCE `b97bb47`); the
  bitwise host ≡ device grad gate is two-sided again.
- `2607192` (partial) — `reduce_cell`'s periodicity census is **per coset**,
  read off the absolute anchor with the integer adjugate: the old global
  `count % |det M| == 0` accepted a term class living in a single coset — a
  Hamiltonian without the requested periodicity — and emitted it as if it sat
  in every reduced cell.
- `3f71644` (**BREAKING**) — `from_matrix` and the drivers' `init` refuse a
  moment-scaled spin column (finite, 1e-6 unit band, component bound; then an
  exact projection) instead of silently normalizing anything nonzero; the
  checkpoint restore validates each stored column without projecting, so a
  corrupted chain is refused loudly while resume stays bit-identical.
  Implemented locally (`_unit_column` / `_validate_unit_column`) — the revived
  SCEFitting does not carry SLCE's `UnitVector3` doors.
- `a6ce3bd` (partial) — `_resolve_or_passes`: `or_per_metropolis > 0` on a
  model with no `l = 1` channel anywhere is refused at `run_mc`/`run_pt` entry
  (the OR sweep would skip every site and report `acceptance_or = NaN`).
- `6797a5e` (partial) — `_check_evaluables` at the `run_mc`/`run_pt`/`resume`
  doors: a mistyped input name, a non-scalar input, a duplicate name, or an
  evaluable shadowing a measured observable is refused before the run spends
  its samples (`_finalize_stats` raised the same errors after the measurement
  phase; the shadowing case silently replaced the observable's statistics).
- `0278973` (partial) — `_finalize_stats` asserts equal-length evaluable input
  columns ("the accumulators' lockstep is broken") instead of implying it
  truncates; `_write_ckpt_mc`/`_ck_mc!` drop the `TiledHamiltonian` they never
  used.
- `8adec9e` (partial) — every checkpoint write resets the periodic clock:
  boundary writes left a stale `since`, so the next segment's first periodic
  write fired early.
- Test-tier backports: `2b252da` (GPU spin-proposal value pin against explicit
  Philox blocks; exhaustive replica-exchange payload partition over
  `fieldnames(ChainState)` — re-partitioned for the spin-era fields; the
  Bessel-corrected level-1 SEM pinned at `n = 4` by hand arithmetic; χ and
  Binder against their free-spin closed forms `(1 − 8/3π)/kT` and `5/3`;
  `_corr12_obs` moved to `fixtures.jl`), `9f722e9` (the three MC resume gates
  run on a poison-interrupted writer and assert their file's mid-run position —
  they compared a completed file with itself), `c57a250` (the physical ΔE
  oracle runs at body 2/3/4 and mixed 1+2+3; `delta_energy`'s row-difference
  form pinned against a `BigFloat` oracle on a cancelling case), `84067eb`
  (the thermal-cycling gate anchors to the 16-start multistart minimum, not
  only a frozen seed).

Audited and NOT ported (joint/strain/naming/CI-only, or the defective code
postdates the snapshot): `082016d`, `f4e4461`, `2951bbe`, `dc79712`, `d7e1d88`,
`0f1f042`, `0939efd`, `3037f52`, `dd642c3`, `29735ea`, `1e962fe`, `836079e`,
`0df3e5f`, `3e8e912`, `67d9363`, `0338dab`, `c1c9736`, `ad185ac`, `b6972ed`,
`d038b86`, `f2427b9`, `4411981`, `e93dc83` (feature: `set_coefficients!` —
revisit deliberately if the spin line needs coefficient hot-swap), `d9d5193`,
`bbe75d1`, `b9043a5`, `2cdf23e`, `77e0326`, `ce97fad`, `af3e9c5`, `857f5a6`,
`b485673`, `d95b00d`, `413609e`, `7b0cc6b`, `5471379`, `e4b7293`, `523e7f9`,
`48a89a3`, `bcda9d7`, `044fef9`, `c53d6cc`.
- The GPU sweep API — `GPUTiledHamiltonian`, `GPUChainState`,
  `gpu_metropolis_sweep!`, `gpu_run_sweeps!`, `to_host!` — is now **exported**
  (was public-unexported pending the A100 go/no-go): the GO (30.1× at the 8³
  bar) and the l02/l044 production validations landed. The gradient tier
  (`gpu_energy_gradient!` / `GPUGradientScratch` / `gpu_zlm_rows!`) stays
  public-unexported as the dependent-package seam. New docs guide
  (`docs/src/guide/gpu.md`) + API section.

### Added

- `philox_block` / `philox_normal2` (public, unexported): thin facade over the
  GPU path's keyed philox4x32-10 (Random123 known-answer-gated), so dependent
  packages (SCESpinDynamics' thermal noise) share one stream definition.
  Counter-layout contract: MC streams keep `ctr[4] == 0`; consumers must claim
  a nonzero `ctr[4]` domain tag.
- GPU phase 2 — device all-site gradient (`gpu_energy_gradient!` /
  `GPUGradientScratch` / `gpu_zlm_rows!`, public unexported): the device twin
  of `energy_gradient!` for dependent packages' GPU dynamics (SCESpinDynamics
  LLG). One un-colored launch (one workgroup per site, direct-∇Z fold with the
  sweep's entry-walk dispatch and zero-skips); the gradient row
  `_grad_zlm_device` is a bitwise-faithful replica of
  `Harmonics.grad_Zlm_unsafe` incl. the `dnPl` trivial-zero branch (signed
  zeros gated with `===`). The whole pipeline is libm-free, so the kernel is
  bitwise against its serial lane reference (`_gradient_lane_ref!`, the
  one-arithmetic-contract pattern) on the CPU backend in CI — and **confirmed
  bitwise on CUDA** (A100, 2026-07-19: T_grad 3.74 ms/eval at the nbody=3 8³
  fixture, grad/sweep ratio 1.11 — decision record G7). Fixes a latent
  `_zlm_cpow(z, 0)` bug (undefined behavior via `trailing_zeros(0)` —
  unreachable from the value row, hit by the gradient row's `zxy^(n−1)` at
  n = 1).

### Fixed

- `_grad_kernel!` failed to compile on CUDA (`InvalidIRError`): the CUDA
  backend's `@index` returns Int32 and the raw group index had no
  `_entry_walk_grad` method. Value-identical `Int(g)` conversion, mirroring
  `_metro_kernel!`'s documented pattern; caught by the A100 smoke (the KA-CPU
  gates cannot see this class).
- `model_fingerprint` (public, unexported): facade over the checkpoint format's
  stable FNV-1a model fingerprint, so dependent packages' checkpoint files
  (SCESpinDynamics) carry the same model-identity check.
- `energy_gradient!` / `energy_gradient` (public, unexported): all-site,
  tangent-projected, exact-at-any-body-order gradient `G[s] = ∂E/∂e_s`, built on
  the same per-site kernel as `minimize.jl`'s descent (`_site_grad`, bitwise-gated
  against `site_gradient`). Read-only site loop threaded over `ntasks` with
  task-local scratch — bit-identical for any task count, no coloring. One call
  costs about one Metropolis sweep. This is the effective-field/torque entry
  point for dependent packages (`τ_s = G[s] × e_s` matches
  `SCEFitting.predict_torque`; `B_s = −G[s]/(magmom_s·μ_B)` is the caller's —
  moment magnitudes never enter this package).

### Fixed

- `find_ground_state` never hands back a non-finite "winner" silently: a run
  where some starts diverge warns with the count, and an all-non-finite run
  errors instead of returning start 1 as the minimum.
- `_random_unit` redraws on an (astronomically improbable) near-zero Gaussian
  draw instead of emitting a NaN spin; RNG consumption on the no-retry path is
  unchanged, so bit-determinism is unaffected.
- Docs: stale "schema v1" labels in `SPEC.md`/`CLAUDE.md`/the checkpoint design
  record corrected to the current schema v2 (the code's version check was
  already v2).

### Changed

- **`reduce_cell` matches translation copies in canonical site order** (sorted
  `(reduced atom, shift)`, re-anchored, `ls`/`folded` carried through the
  permutation): SCEFitting's canonical SALC members (one term per physical
  instance, up to `N!`× fewer terms — see SCEFitting's persist-v4 change) anchor
  translation copies at different member sites, which the previous
  anchored-form-only grouping could not identify. The periodicity census now
  accepts `q·|det M|` copies for a term list carrying `q` identical summands
  per instance (e.g. hand-built directed pairs), emitting `q` representative
  copies. Fitted-model reductions are unchanged in meaning; hand-built directed
  term lists now reduce to canonical-form representatives.
  `docs/specs/cell-reduction.md` updated. Downstream effect of the SCEFitting
  change: `TiledHamiltonian` on a canonical (or reloaded pre-v4) model has
  ~`N!`× fewer instances/adjacency entries — measured 7.7–8.7× faster sweeps
  and ~6× smaller GPU tables on the l044 production model. Energies agree with
  the previous representation to summation-order (last-ulp) level, so
  checkpoint resume across this boundary is not bit-identical.

### Added

- **GPU Metropolis prototype** (`docs/specs/gpu-prototype.md`; Phase 1 of the
  `gpu-feasibility.md` staging): a KernelAbstractions device sweep —
  `GPUTiledHamiltonian` / `GPUChainState` / `gpu_metropolis_sweep!` /
  `gpu_run_sweeps!` / `to_host!` (`public`, unexported until the A100 go/no-go)
  — with color-serial launches, one workgroup per site, threads term-parallel
  over the adjacency entries, and a direct-ΔE fold. The package references no
  GPU runtime (the caller passes the backend; `CPU()` is the gated reference).
  RNG: **the GPU path draws from a stateless Philox4x32-10 stream keyed by
  (seed, site, sweep)** — a new RNG scheme, so a GPU chain is a different
  trajectory than any CPU chain (P6 scope note; **CPU streams are unchanged**).
  Determinism: bitwise reproducible per (seed, backend, workgroup size,
  version) and scheduling-independent by construction; the device tesseral row
  is a bitwise-faithful replication of the host `_zlm_row!` (gated dense,
  lmax 0:6). Gates: full-sweep bitwise vs a keyed serial reference, repeat-run
  identity, frozen inactive sites, the drift gate, and the exact dimer
  statistics gate. New deps: KernelAbstractions, Adapt (hard — the CPU-backend
  gates run in the default suite); CUDA appears only in the `bench/gpu` env.

### Changed

- **`run_pt` lanes now synchronize pairwise at exchange boundaries** instead of
  through a whole-ladder barrier every segment (`pt-threads-determinism.md`
  P3/P4): with `ntasks ≥ 2` every lane runs as its own task for a whole async
  block (between checkpoint writes / phase ends) and an exchange boundary
  handshakes only the two lanes of each attempted pair — a straggling lane stalls
  its neighbors, not the ladder. The exchange uniforms are pre-drawn per block in
  the serial consumption order, so results are **bit-identical** to before and to
  `ntasks = 1` (trajectories, checkpoints, and resume are unaffected). `ntasks`
  values ≥ 2 no longer chunk lanes (they all mean "one task per lane"; the Julia
  scheduler multiplexes when rungs exceed threads). A dying lane task poisons the
  block so the original exception surfaces (wrapped in `@sync`'s
  `CompositeException`) instead of livelocking. Measured:
  ~5–13 % on mixed P/E cores, largest at `exchange_interval = 1`
  (`.claude/bench_log.md` #7).

- **Pair/triplet fast paths in `site_coeffs!`** (`docs/specs/hamiltonian-tiling.md`
  T5): a body-2 (body-3) site program has one (two) factors per entry, always on
  the other member slots, so the constructor now precomputes the hoisted neighbor
  columns per adjacency entry (`site_col`/`site_col2`, with the sign of `site_col`
  tagging the path so the pair path stays exactly as fast as before) and the
  factor rows per entry (`pent_row`/`pent_row2`); the kernel walks purely
  sequential streams plus the `zrows` gathers. **Bitwise identical**
  (`(1.0·z₁)·z₂… ≡ z₁·z₂…`, same skip and accumulation order — run-level
  fingerprints match) — trajectories, fixed-seed tests, and checkpoints are
  unaffected. Roughly halves `site_coeffs!` on both the pair-heavy and the
  triplet-heavy (production l044-like `nbody = 3`) regimes and cuts Nd₂Fe₁₄B-scale
  sweeps ~2× on top of the color-parallel numbers; an adjacency locality sort was
  measured first and rejected (≤2 % — the cost is the indirection chain, not cache
  capacity). New triplet-heavy bench fixture `nd2fe14b3_model`. Numbers in
  `.claude/bench_log.md` (#5, #6).

- **Color-parallel sweeps** (`sweep_tasks` on `run_mc` / `run_pt` /
  `find_ground_state`) — **breaking for reproducibility and for the checkpoint
  schema**. The update sweeps now scan the sites in the Hamiltonian's color-class
  order (a greedy proper coloring of the "shares a cluster instance" conflict
  graph, precomputed in the `TiledHamiltonian` constructor): sites within one
  class have exactly independent single-spin kernels, so a class is updated by
  `sweep_tasks` concurrent tasks with a barrier between classes. Every site now
  owns its proposal/accept RNG stream (`ChainState.site_rngs`, derived from the
  chain RNG) and the accepted ΔE are staged per site and reduced in fixed class
  order, so the trajectory is **bit-identical for any `sweep_tasks`** (and any
  `ntasks` / thread count — gates in `test/unit/test_parallel.jl`, spec
  `updates-stationarity.md` U1). Measured: ~3× per sweep at 4 performance cores
  for ≳4000-site models (`.claude/bench_log.md` #4); keep
  `ntasks · sweep_tasks` within the thread count under PT. Breaking: the scan
  order and RNG streams change every fixed-seed trajectory, and checkpoints move
  to **schema v2** (adds `chain/site_rngs`, `plan/sweep_tasks`; v1 files are
  rejected).

- **Sweeps and the minimizer are now allocation-free**: the tesseral-row
  tabulation (`_zlm_row!`) and the minimizer gradient (`_gradient!`) thread a
  reusable associated-Legendre recursion workspace (new `plm` buffer on
  `SweepScratch` / `_MinimizeScratch`) through to SCEFitting's new cache-threaded
  `Zlm_unsafe` / `grad_Zlm_unsafe`, eliminating the 2 heap allocations per
  harmonic evaluation that LegendrePolynomials' `dnPl` default made on every call
  (the whole of the remaining sweep allocations after the contraction-program
  change). Values are **bit-identical** — trajectories, fixed-seed tests, and
  checkpoints are unaffected. Numbers in `.claude/bench_log.md` (#3).

- **Energy kernels rebuilt on precompiled sparse contraction programs**
  (`docs/specs/hamiltonian-tiling.md` T5): the `TiledHamiltonian` constructor now
  flattens each template's nonzero `folded` entries into flat index/weight arrays,
  and `site_coeffs!` / `_total_energy` walk those instead of the rank-generic
  contraction — eliminating the per-instance dynamic dispatch (~2–3 heap
  allocations per instance per visit) that dominated every sweep. The programs are
  built in the reference kernels' exact loop and operation order, so results are
  **bitwise identical**: trajectories, fixed-seed tests, and checkpoints are
  unaffected (not a reproducibility-breaking change). The rank-generic kernels
  remain in `energy.jl` as the readable reference, pinned by a new bitwise
  equivalence gate in `test/unit/test_energy.jl`. Numbers in
  `.claude/bench_log.md` (#2).

- **The bit-reproducibility promise is now explicitly scoped** (new authoritative
  section: `docs/specs/pt-threads-determinism.md` P6): guaranteed for a fixed seed
  within one package + Julia version and independent of the thread count — a
  testing discipline (resume ≡ uninterrupted, `ntasks` race gate, non-flaky CI),
  **not** a cross-version guarantee. Julia does not stabilize `rand`/`randn`
  streams across releases; RNG-stream-changing package improvements remain allowed
  (recorded as breaking); ULP-level summation-order details of derived observables
  are outside the promise. README, module docstring, parallelism guide, and
  CLAUDE.md now point at the scoped statement. No code change.

- **Inactive (non-magnetic) sites are now skipped and excluded** (e.g. boron in
  Nd₂Fe₁₄B — any site no cluster instance touches, including sites whose SALC
  coefficients all fitted to zero; `coef == 0` terms are dropped in the
  `TiledHamiltonian` constructor). Such sites are flagged
  (`TiledHamiltonian.site_active`, `n_active`) and: the update sweeps skip them
  (previously they free-random-walked — every move accepted — consuming RNG,
  inflating the measured acceptance, and biasing the adaptive step toward the
  ceiling), the standard observables exclude them (previously `:m`/`:absm`/`:m2`/
  `:m4`, χ and the Binder cumulant were diluted by their random directions, and
  `:sublattice_m` reported their noise; inactive sublattices now report exactly
  zero), per-site normalizations (C, χ, evaluable `n`) use `n_active`, and
  renormalization plus the ground-state descent keep them **bitwise frozen** at
  their initial direction. They remain part of the state (`n_sites`, `config`,
  checkpoints, the `3 × n_atoms` I/O layout). **Breaking for reproducibility**:
  models containing inactive sites consume a different RNG stream, so fixed-seed
  trajectories and acceptance statistics differ from previous versions
  (all-magnetic models are unaffected). Conventions recorded in
  `docs/specs/updates-stationarity.md` (U1) and
  `docs/specs/binning-observables.md` (B3); gates in `test/unit/test_inactive.jl`.

- `run_mc` / `run_pt` default `seed` is now drawn fresh per call
  (`rand(UInt64)`) instead of the fixed `0`, so repeated default runs are
  independent samples rather than silent duplicates. Reproducibility is opt-in
  (pass an explicit `seed`) and never lost: the seed actually used is recorded
  in the result and in checkpoints.

### Added

- Benchmark suite (`bench/`, own environment): bottleneck-oriented scripts —
  `bench_kernels` (the single-spin attempt decomposed: `_zlm_row!` /
  `site_coeffs!` / `delta_energy`, plus `_total_energy` and the diagnostics
  paths), `bench_sweeps` (ns/attempt and allocs/sweep for Metropolis and
  overrelaxation), `bench_tiling` (`TiledHamiltonian` construction + retained
  memory), `bench_run` (`run_mc` with measurement-overhead isolation; `run_pt`
  thread scaling), `bench_minimize` (gradient pass, BB descent, multi-start
  search), and `bench_profile` (line-level `Profile` tree/flat reports per
  target). Two fixtures span the kernel regimes: a 2-atom bcc Fe `l = 1` model
  (light kernel, large lattice) and a synthetic-coefficient Nd₂Fe₁₄B model
  (`bench/assets/nd2fe14b.toml`, ~9400 terms, site adjacency ~276 — the real
  l02 production regime). Baselines and first findings (per-instance
  dynamic-dispatch allocations in the energy kernels) in `.claude/bench_log.md`.
- Ground-state search: `minimize_energy` (deterministic Riemannian
  Barzilai–Borwein projected-gradient descent on the sphere product, nonmonotone
  Armijo safeguard, no optimizer dependency, no RNG in the descent) and
  `find_ground_state` (multi-start simulated annealing with optional thermal
  cycling — `cycles`/`reheat` — polished by the same descent; threads-parallel and
  bit-identical for a fixed seed regardless of `ntasks`), both returning
  `GroundStateResult` with the per-start energy table as a degeneracy diagnostic.
  Includes the PT-polish recipe (`inits = pt.final_configs, anneal_sweeps = 0`),
  an executed docs guide with figures, and the decision record
  `docs/specs/ground-state-search.md`.
- Docs: a parallelism guide — how the Threads lane pool works, the explicit
  limits (no MPI/GPU; one PT ladder is bounded by one node), and multi-node
  recipes (`Threads.@threads` over temperatures, SLURM job arrays with blind
  `resume` retries — backed by a new idempotent-resume gate).
- Docs: executed figures in the parallel-tempering guide — four annealed chains vs
  four PT runs on a random-anisotropy model (one chain freezes into a basin 100×
  its own error bar away; PT rescues every seed), and the ladder diagnostics
  (swap acceptance collapsing with system size, recovering with rung count). The
  docs build now runs with `-t 4` so PT examples sweep lanes in parallel.
- Docs: an executed tutorial (`tutorials/cubic_heisenberg.md`) — the ferromagnetic
  transition of a simple-cubic classical Heisenberg model, with figures (energy,
  specific heat, magnetization, susceptibility, Binder-cumulant crossing on the
  literature ``k_BT_c/|J| = 1.443``) computed at docs-build time, plus a
  user-defined staggered-magnetization observable on the antiferromagnetic
  counterpart. CairoMakie + Spglib added to the docs environment.
- Cell reduction: `reduce_cell` / `ReducedCell` — re-express a model fitted on a
  supercell in a user-chosen smaller (or re-based, non-diagonal `M` included) cell,
  after verifying the lattice relation, the atomic mapping, and that every fitted
  term has its full set of translation copies; `TiledHamiltonian(red; dims)` then
  counts `dims` in reduced-cell units, decoupling finite-size checks from the
  training-cell granularity (`docs/specs/cell-reduction.md`).
- Geometry/I-O helpers: `supercell_crystal` (site ordering matched to
  `TiledHamiltonian`), `to_matrix` / `from_matrix`.
- Checkpoint/restart: `checkpoint`/`checkpoint_interval` on `run_mc`/`run_pt` +
  `resume` — versioned plain-data JLD2 schema (model fingerprint, Xoshiro words,
  accumulator cascades), atomic writes, and bit-identical resumed runs
  (`docs/specs/checkpoint-schema.md`).
- `run_pt`: replica exchange (parallel tempering) over threads — one lane per
  ladder rung, payload-swap exchanges every `exchange_interval` sweeps
  (thermalization and measurement alike), per-lane adaptive steps and
  accumulators, and bit-identical results for a fixed seed regardless of
  `ntasks`/thread count (`docs/specs/pt-threads-determinism.md`).
- Overrelaxation sweeps (`or_per_metropolis`): deterministic involutive reflection
  about the local `l=1` field axis + Metropolis correction — exactly microcanonical
  on pure-`l=1` channels, exact for any body order via the accept step
  (stationarity: `docs/specs/updates-stationarity.md`).
- `run_mc`: single-temperature and warm-started ladder (annealing) runs of
  single-spin Metropolis with the exact `ΔE = c_s·ΔZ` kernel, symmetric
  flip+Rodrigues proposal, thermalization-only adaptive step (frozen during
  measurement), periodic renormalize + energy re-anchoring with drift tracking,
  and bit-reproducible seeding. Results as `MCResult` / `TempResult` with a
  summary-table printer.
- Composable measurement layer: `Observable` / `Evaluable` with the standard set
  (`E`, `E²`, `m`, `|m|`, `m²`, `m⁴`, per-sublattice magnetization) and derived
  `C/k_B`, |m|-connected `χ`, Binder `U = ⟨m⁴⟩/⟨m²⟩²` (conventions:
  `docs/specs/binning-observables.md`).
- Error analysis: streaming `LogBinner` (log-binning plateau errors + `τ_int`,
  O(levels) memory), `BinStore` + leave-one-bin-out `jackknife` for derived
  quantities.
- `TiledHamiltonian`: the fitted SCE unfolded onto an `N₁×N₂×N₃` supercell from the
  public `multipole_terms` introspection (per-site integer `shifts`, toroidal wrap),
  with template-once + CSR-instance memory layout and the `(4π)^(body/2)` scale
  applied exactly once. Supports self-image (`AllImages`) clusters when `dims` keeps
  the images distinct sites.
- The 4-function energy contract: `total_energy`, `site_coeffs!` (leave-one-out
  coefficients — exact single-spin `delta_energy` for any body order), and
  `site_gradient` (on-sphere, via `Harmonics.grad_Zlm_unsafe`).
- Package scaffold: module skeleton, temperature control (`KB_EV`, `resolve_kt` —
  kelvin XOR model-energy-unit keywords), test harness (`TEST_MODE`
  default/all/unit/aqua/jet with Aqua + JET), Documenter docs skeleton.
