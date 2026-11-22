# SCEMonteCarlo.jl benchmarks

Performance benchmarks for the MC hot paths, built to **localize bottlenecks**, not
just to time end-to-end runs: the sweep cost is decomposed into its kernels, every
in-place path reports its allocation count (nonzero = red flag), and a profiler
script gives line-level attribution. Each script is standalone and runs in the
`bench/` environment (its own `Project.toml`/`Manifest.toml`, which develops this
package and `../SCEFitting.jl`).

## Setup (once)

```bash
julia --project=bench -e 'using Pkg; \
    Pkg.develop([PackageSpec(path="."), PackageSpec(path="../SCEFitting.jl")]); \
    Pkg.add(["BenchmarkTools", "Spglib", "StaticArrays", "Statistics", "Printf", \
             "Random", "LinearAlgebra", "Profile"]); Pkg.instantiate()'
```

(or `make bench-setup` once the environment exists).

## Run

```bash
julia --project=bench bench/bench_kernels.jl  [n_bcc] [n_2141]           # attempt kernels, per call
julia --project=bench bench/bench_sweeps.jl   [nsweeps] [n_bcc] [n_2141] # ns/attempt + allocs/sweep
julia --project=bench bench/bench_tiling.jl   [n_bcc] [n_2141]           # TiledHamiltonian ctor + memory
julia --project=bench bench/bench_run.jl      [sweeps] [n_bcc] [n_2141]  # run_mc + run_pt end-to-end
julia -t 8 --project=bench bench/bench_run.jl                            # ... with PT thread scaling
julia --project=bench bench/bench_minimize.jl [n_bcc] [n_2141] [nstarts] # gradient + ground state
julia --project=bench bench/bench_profile.jl  [target] [fixture] [secs]  # line-level hotspots
```

## How to find a bottleneck

1. `bench_sweeps.jl` — is the ns/attempt near the kernel lower bound printed by
   `bench_kernels.jl`? A large gap = proposal/RNG/copy bookkeeping, not the energy
   kernels. Nonzero allocs/sweep = something in the hot loop allocates.
2. `bench_kernels.jl` — which stage dominates an attempt: the tesseral row
   (`_zlm_row!`), the leave-one-out accumulation (`site_coeffs!` — expected, it
   scales with site adjacency × nnz of the folded tensors), or the ΔE dot?
3. `bench_profile.jl sweep 2141` — line-level attribution inside the winner
   (call tree + flat). Other targets: `or`, `total_energy`, `gradient`, `minimize`.
4. `bench_run.jl` — the measure_interval 1 vs 10 gap is the observables/binning
   overhead; the run_pt ntasks 1 vs N ratio is pure thread scaling (results are
   bit-identical by design, so wall time is the only difference).

## Fixtures (`fixtures.jl`)

Two synthetic-coefficient `SCEPredictor` models span the kernel-cost regimes:

- **`bcc_fe_model()`** — 2-atom bcc Fe training cell, isotropic `l = 1` pair basis
  (nlm = 4, 16 shift-carrying directed pair terms, site adjacency 16): the
  light-kernel / large-lattice regime, where throughput is bookkeeping-bound.
  Tiled 8³ → 1024 sites by default.
- **`nd2fe14b_model()`** — the 68-atom Nd₂Fe₁₄B cell (`assets/nd2fe14b.toml`,
  same structure asset as SCEFitting's bench), 9 sublattice species (B
  non-magnetic, `lmax = 0`), `l ≤ 2`, every resolvable pair → ~9400 terms and site
  adjacency ~276 (cf. the real l02 production model, 4692 terms): the heavy-kernel
  regime where `site_coeffs!` dominates. Tiled 2³ → 544 sites by default
  (4³ = 4352 sites is the manual-smoke size).

Coefficients are seeded random (timing is value-independent); `BENCH_KT = 0.025 eV`
gives realistically mixed acceptance so the accepted-move bookkeeping is included.
Helpers: `rand_config`, `chain_state` (frozen step), `describe`, `bench_one` /
`bench_header` / `argn` / `argf` (as in SCEFitting's bench).

## Constrained-MC manual validation (`validate_cmc_*.jl`)

Statistical validation runs of `run_cmc` against oracles that never touch the
constrained-MC code — too slow for CI. Each script states its oracle, the
fixture, and a tolerance rule fixed before the run in its header, prints one
row per comparison, and ends with a `PASS` / `FAIL` verdict. Shared helpers
(frames, rotations, Simpson weights, lane pooling, hand-written sc lattice
terms) live in `validate_cmc_common.jl`. Results are recorded in
[`../docs/specs/constrained-mc.md`](../docs/specs/constrained-mc.md), "Manual
validation". Run one at a time (each uses every thread):

```bash
julia --project=bench -t 4 bench/validate_cmc_manybody.jl        [nsamp_ref] [sweeps]   # G8,  ~4 min
julia --project=bench -t 4 bench/validate_cmc_linear_response.jl [sweeps]               # G9,  ~3 min
julia --project=bench -t 4 bench/validate_cmc_histogram.jl       [sweeps_hist] [sweeps] # G11, ~2.5 min
julia --project=bench -t 4 bench/validate_cmc_smoke.jl           [n] [sweeps] [l02_dir] [seed] # G12, ~7 min
julia --project=bench -t 4 bench/validate_cmc_scaling.jl         [--full] [--bench=B1,…] [--data=FILE] # G21, ~30 s quick / ~2.2 h full; G21b: --bench=B5,B6,B7, ~65 min full
```

- **G8** (`validate_cmc_manybody.jl`) — 3- and 4-body fixtures (two of them odd
  under time reversal) at N = 3–4 against the rotated-iid reference: iid spins
  rotated rigidly so that `M̂_w → n̂`, reweighted by `e^{−βE}` (`total_energy`;
  torques by finite differences of `total_energy`).
- **G9** (`validate_cmc_linear_response.jl`) — sc 4×4×4 ferromagnet plus a tiny
  single-ion `K`: `K_eff(T)/K` from the CMC torque against `⟨P₂(e·M̂)⟩` measured by
  plain `run_mc` on the isotropic model.
- **G11** (`validate_cmc_histogram.jl`) — sc 3×3×3 plus single-ion `K`: the
  Simpson integral of the CMC torque over θ against `−kT ln` of the unconstrained
  `run_mc` histogram of `M̂`.
- **G12** (`validate_cmc_smoke.jl`) — production smoke: the Nd₂Fe₁₄B l02 exchange
  (refit from its training data in `l02_dir`, see the `CLAUDE.md` manual-smoke
  note) plus a synthetic space-group-adapted anisotropy; θ scan in the a–c plane
  with lanes, two weight choices, symmetry / closed-path / partial-torque checks,
  timing.
- **G21** (`validate_cmc_scaling.jl`) — literature reproduction: the exponent of
  `K_eff(T) ∝ mⁿ` on an sc nearest-neighbour ferromagnet for single-ion uniaxial
  (Callen–Callen `m³`), cubic (`m¹⁰`), nearest-neighbour two-ion, and a 9:1
  two-ion + single-ion mix (Mryasov's FePt decomposition, with partial torques).
  Each Hamiltonian is first checked against a hand-written Cartesian energy and
  finite-difference torques; the two-ion references are the spin-wave values
  `2 + ⟨u_i·u_j⟩/⟨u²⟩` (the literature `m²` is mean-field). The default is a quick
  6³ run; `--full` is the recorded 12³ campaign. **G21b** (`--bench=B5,B6,B7`,
  not in the default) spreads the two-ion term over 26 and 122 neighbours (and a
  9:1 mix at 122) to test the predicted range dependence of that exponent;
  `--timing` and `--verify-only` print the cost or stop after the model checks.

## Recording results

Append a before/after entry to [`../.claude/bench_log.md`](../.claude/bench_log.md)
when you touch a hot path (`energy.jl`, `updates.jl`, `hamiltonian.jl` ctor,
`minimize.jl`, the observables/binning measurement path). Note machine, Julia
version, thread count, and the fixture/dims.
