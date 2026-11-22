# G21 — literature reproduction: the temperature scaling of the anisotropy measured
# by constrained MC (docs/specs/constrained-mc.md, "Manual validation", row G21).
#
#   julia --project=bench -t 4 bench/validate_cmc_scaling.jl [--full] [--bench=B1,B2,B3,B4]
#                                                           [--pilot] [--data=FILE]
#
# Default: a quick run (sc 6×6×6, 4 lanes, short chains, ~30 s) that exercises every
# step; `--full` is the campaign recorded in the decision record (133 min on 4
# threads of an Apple M4; B2's l = 4 term alone took 61 min). `--bench` selects benchmarks; `--pilot` maps m(T) only (no torque is
# printed — it fixed the temperature grid below); `--data` writes the per-lane rows
# (TSV) for plotting.
#
# BENCHMARKS (exchange: simple-cubic nearest-neighbour Heisenberg ferromagnet,
# E_ex = J Σ_bonds e_i·e_j, J = −1, each bond once; K0 = 1e-3 |J| throughout):
#   B1  single-ion uniaxial, E_a = −K Σ_i (e_i^z)², K = K0. Callen–Callen:
#       K_eff/K = m³ at low T (Asselin et al. 2010, Fig. 2: torque at θ = 45°).
#   B2  single-ion cubic, E_a = −(K_c/2) Σ_i (x⁴ + y⁴ + z⁴) (Asselin's Eq. (1)
#       convention), K_c = K0. Callen–Callen: K_c,eff/K_c = m¹⁰ (Asselin: θ = 22.5° in
#       the xz plane).
#   B3  two-ion, E_a = −d₂ Σ_{i≠j NN} e_i^z e_j^z (ordered pairs, Mryasov Eq. (5)),
#       6 d₂ = K0. Literature: m² (Mryasov et al. 2005, Fig. 2; mean-field level).
#   B4  mixed, d₁ = 0.1 K0 single-ion + 6 d₂ = 0.9 K0 two-ion (T = 0 ratio 9:1,
#       α = 0.9). Literature: K/K(0) ≈ α m² + (1 − α) m³ ~ m^(3−α) = m^2.1 (Mryasov
#       Eq. (9)); two-ion part m², single-ion part m³ (partial torques,
#       `torque_observable`).
# The z z pair term carries an isotropic part (e_i^z e_j^z = e_i·e_j/3 + traceless):
# it shifts the exchange by d₂/3 per ordered pair (≤ 1.7e-4 |J| here), left in —
# T_c and the absolute K are not targets, and m is measured, not inferred from T.
#
# MODEL CONSTRUCTION. Exchange: `sc_pair_terms` (validate_cmc_common.jl). On-site
# terms: a body-1 term of one l whose coefficients are the least-squares projection
# of the Cartesian function onto the tesseral Z_lm (with a constant column) at 400
# random directions (residual printed, must be < 1e-12 relative: the function is
# exactly representable); raw coefficient 1/√(4π) undoes the constructor's
# (4π)^(1/2). Two-ion: l = 1 ⊗ 1 pair terms with folded[2, 2] = 1 (m = 0 ⊗ m = 0;
# Z_10 = N1·z), raw coefficient −d₂/(N1² 4π) per directed member (6 per site = the
# ordered NN pairs). VERIFIED BEFORE ANY MC against a hand-written Cartesian energy
# (`cart_energy`, loops over sites and bonds, no package term machinery):
#   (V1) energy differences of the anisotropy-only Hamiltonian (and of the full one)
#        on 60 random + 60 near-ordered configurations, max |ΔE_pkg − ΔE_cart| /
#        max |ΔE_cart| < 1e-10;
#   (V2) `total_torque` of the anisotropy-only Hamiltonian against central
#        differences (h = 2e-5) of `cart_energy` under rigid rotations about x̂, ŷ,
#        ẑ, and a random axis on 8 configurations, < 1e-7 relative to max |T|; the
#        exchange torque ≤ 1e-12 N |J| (isotropic: zero configuration by
#        configuration);
#   (V3) the T = 0 relation: on the uniform state along n̂, c_K ê_φ·T / N equals
#        the bare constant (K, K_c, 6 d₂) to 1e-10 (c_K below; the first draft's
#        1e-12 failed at 1.5e-12 on the cubic term — rounding of the l = 4 gradient).
#
# TORQUE → K_eff (by hand; n̂(θ, φ = 0), ê_φ = ŷ, ⟨ê_φ·T⟩ = −∂f/∂θ per cell, one
# spin per cell). To O(K) the free energy keeps the angular form of the bare term
# with a renormalized constant:
#   uniaxial and two-ion: f = −K_eff cos²θ + const ⇒ ⟨ê_φ·T⟩ = −K_eff sin 2θ, so at
#     θ = π/4: K_eff = −⟨ê_φ·T⟩ (c_K = −1/sin 2θ);
#   cubic: f = −(K_c,eff/2)(n_x⁴ + n_y⁴ + n_z⁴) + const, in the xz plane
#     = const + (K_c,eff/4) sin²2θ ⇒ ⟨ê_φ·T⟩ = −(K_c,eff/2) sin 4θ, so at θ = π/8:
#     K_c,eff = −2⟨ê_φ·T⟩ (c_K = −2/sin 4θ).
# At T = 0 each reduces to the bare constant (V3 checks the arithmetic; the fit
# intercept checks the limit). A B4 partial torque gives the K_eff of its own term
# with the same c_K (a partial torque is a free-energy gradient only to O(K)).
#
# REFERENCE EXPONENTS (fixed before the campaign; n₂ is evaluated by
# `n2_spin_wave` below and printed, the Î-model allowances by a separate
# evaluation of Î_{l+1/2}(x) = I_{l+1/2}(x)/I_{1/2}(x) at x = L⁻¹(m), Langevin
# inverse by root finding, fitted over 9 equally spaced m in the window):
#   single-ion l: K_eff/K = ⟨P_l(e·n̂)⟩ to O(K) (addition theorem), and at leading
#     order in T, (e·n̂)² = 1 − u² gives ⟨P_l⟩ = 1 − [l(l+1)/2]·δ with m = 1 − δ, for
#     ANY exchange: 3 (l = 2) and 10 (l = 4) — Callen–Callen, exact as T → 0.
#   two-ion: K_eff/K = ⟨(3(e_i·n̂)(e_j·n̂) − e_i·e_j)/2⟩_NN to O(K); at leading order
#     = 1 − 2δ − ⟨u_i·u_j⟩/2, so the exponent is 2 + ⟨u_i·u_j⟩/⟨u_i²⟩, which DEPENDS
#     on the exchange: for NN exchange on an L³ sc lattice (q ≠ 0 spin waves, the
#     uniform mode removed by the constraint) ⟨u_i·u_j⟩/⟨u²⟩ = C_L/W_L with
#     W_L = (1/N)Σ_{q≠0} 1/(1 − γ_q), C_L = (1/N)Σ_{q≠0} γ_q/(1 − γ_q),
#     γ_q = (cos q_x + cos q_y + cos q_z)/3: n₂ = 2.2880 (L = 12), 2.2767 (L = 10),
#     2.3405 (L → ∞, Watson's W = 1.5164). The literature "m²" is the mean-field
#     value (f₂ ~ M², Mryasov's Eq. (8) discussion), exact only for infinite-range
#     exchange. B3, the B4 two-ion part, and the B4 total (α n₂ + 3(1 − α) =
#     2.3592 at L = 12) are therefore GATED against the spin-wave values, and their
#     literature values (2, 2.1) are reported with the deviation predicted here.
#   B1, B2, and the B4 single-ion part are gated against 3, 10, 3.
#
# PROTOCOL (`--full`, fixed before the campaign; the temperature grid from a pilot
# run that printed m(T) only):
#   lattice sc 12×12×12 (N = 1728), one spin per cell; weights :uniform;
#   K0/|J| = 1e-3: βK ≤ 0.02 on the grid and the O(K²) remainder of K_eff/K is
#     O(K/J) ~ 1e-3, below the statistical error — checked by repeating B1 at
#     kT = KT_HALF with K0/2 (K_eff/K must agree within 3σ_comb). The signal-to-noise
#     of the torque does not depend on K (the exchange torque vanishes configuration
#     by configuration; the anisotropy torque scales with K), so a small K costs
#     nothing;
#   temperatures KTS (×|J|, low → high, one carried-over ladder per lane);
#   SWEEPS_THERM thermalization + SWEEPS_MEASURE measurement sweeps per
#     temperature, measure_interval = 5; R = 8 duplicate lanes per benchmark
#     (independent seeds from the lane rule); error bars from the replicate spread,
#     σ = std(lanes)/√R, never from the binning errors;
#   m = :M_par per cell (weights 1 ⇒ |M|/N);
#   fit window: pooled m ≥ 0.85 for B1, B3, B4; m ≥ 0.90 for B2. Why: in the
#     Callen–Callen Î_{l+1/2}(L⁻¹(m)) model the local slope stays within 4 % (l = 2,
#     m ≥ 0.85: 2.89) and 6 % (l = 4, m ≥ 0.90: 9.44) of the asymptote;
#   estimator: per lane, a weighted least-squares line log(K_eff/K) = a + n log m
#     over the window (weights 1/σ_k² of the pooled relative error at each
#     temperature, the same for every lane); n = mean of the R lane slopes,
#     σ_n = std/√R; same for the intercept a (the T → 0 extrapolation: e^a must be 1);
#   pass: |n − n_ref| ≤ 3σ_n + Δ_n and |e^a − 1| ≤ 3σ_a + Δ_a, with the curvature
#     allowance from the Î model fitted in the same window, doubled: Δ_n = 0.072,
#     Δ_a = 0.004 (l = 2; also used, as a stated heuristic, for the two-ion and
#     mixed fits) and Δ_n = 0.43, Δ_a = 0.015 (l = 4);
#   reported, not gated: the local slope d log K / d log m between adjacent
#     temperatures over the whole range, the quadratic-in-log m fit, K_eff/K against
#     the in-run ⟨P_l⟩ / pair average (the O(K) identity), health (residual,
#     acceptance, step, drift, warnings);
#   B4 identities: the partial torques plus the exchange torque equal the total
#     configuration by configuration (the final configuration of every lane and 20
#     near-ordered configurations, public calls, ≤ 1e-12 relative), and the binned
#     means agree to ≤ 1e-10 relative.

include(joinpath(@__DIR__, "validate_cmc_common.jl"))
using Printf: Printf

# `@printf` with a format assembled from several literals
pf(fmt::String, args...) = print(Printf.format(Printf.Format(fmt), args...))

# --- arguments ------------------------------------------------------------------------

const FULL = "--full" in ARGS
const PILOT = "--pilot" in ARGS
const BENCHES = let a = findfirst(s -> startswith(s, "--bench="), ARGS)
    a === nothing ? ["B1", "B2", "B3", "B4"] : split(ARGS[a][9:end], ",")
end
const DATAFILE = let a = findfirst(s -> startswith(s, "--data="), ARGS)
    a === nothing ? nothing : ARGS[a][8:end]
end

const L = FULL || PILOT ? 12 : 6
const R = FULL ? 8 : 4
const SWEEPS_THERM = FULL ? 2_000 : 1_000
const SWEEPS_MEASURE = FULL ? 20_000 : PILOT ? 2_000 : 3_000
const MEASURE_INTERVAL = 5
const J = -1.0
const K0 = 1e-3
const ALPHA = 0.9
# kT/|J|, low → high (one ladder per lane). Full grid from the pilot's m(T).
# The pilot (sc 12³, 4 lanes × 3000 sweeps) gave m = 0.988 (0.05), 0.952 (0.20),
# 0.913 (0.35), 0.900 (0.40), 0.858 (0.55), 0.841 (0.60), 0.773 (0.80), 0.696 (1.00),
# 0.617 (1.15); 0.40 was replaced by 0.38 and 0.42 to keep every point clear of the
# m = 0.90 window edge.
const KTS = FULL ?
    [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.38, 0.42, 0.46, 0.50, 0.55, 0.60, 0.70,
     0.80, 0.90, 1.00, 1.10, 1.20] :
    PILOT ?
    [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80,
     0.90, 1.00, 1.10, 1.15] :
    [0.05, 0.15, 0.30, 0.42, 0.60, 0.80, 1.00]
const KT_HALF = 0.42                        # the K0/2 repeat (B1), inside both windows
const SEED = 2101

# Spin-wave and Î-model references (header): n_ref per benchmark part, the curvature
# allowances, the fit windows.
# n₂ = 2 + C_L/W_L, the lattice sums over q ≠ 0 of the L³ sc lattice (header).
function n2_spin_wave(L)
    W = C = 0.0
    for a = 0:(L - 1), b = 0:(L - 1), c = 0:(L - 1)
        (a, b, c) == (0, 0, 0) && continue
        γ = (cospi(2a / L) + cospi(2b / L) + cospi(2c / L)) / 3
        W += 1 / (1 - γ)
        C += γ / (1 - γ)
    end
    return 2 + C / W
end
const N2 = n2_spin_wave(L)
const REF = Dict("B1" => (lit = 3.0, gate = 3.0, Δn = 0.072, Δa = 0.004, mmin = 0.85),
                 "B2" => (lit = 10.0, gate = 10.0, Δn = 0.43, Δa = 0.015, mmin = 0.90),
                 "B3" => (lit = 2.0, gate = N2, Δn = 0.072, Δa = 0.004, mmin = 0.85),
                 "B4" => (lit = 3 - ALPHA, gate = ALPHA * N2 + 3 * (1 - ALPHA),
                          Δn = 0.072, Δa = 0.004, mmin = 0.85),
                 "B4:two-ion" => (lit = 2.0, gate = N2, Δn = 0.072, Δa = 0.004,
                                  mmin = 0.85),
                 "B4:single-ion" => (lit = 3.0, gate = 3.0, Δn = 0.072, Δa = 0.004,
                                     mmin = 0.85))

# --- the Hamiltonians -----------------------------------------------------------------

const Z0 = SVector(0, 0, 0)
const AXES = (SVector(1, 0, 0), SVector(0, 1, 0), SVector(0, 0, 1))

# A body-1 term of angular momentum l representing f(e) up to a constant: the
# least-squares projection of f onto (1, Z_l,−l … Z_l,l) at npts random directions.
function onsite_term(f, l::Int; npts = 400, rng = Xoshiro(2102))
    pts = [rand_unit(rng) for _ = 1:npts]
    A = [k == 0 ? 1.0 : SCEFitting.Harmonics.Zlm_unsafe(l, k - l - 1, e)
         for e in pts, k = 0:(2l + 1)]
    y = f.(pts)
    c = A \ y
    resid = maximum(abs, A * c - y) / maximum(abs, y)
    resid < 1e-12 || error("f is not an l = $l function (residual $resid)")
    return MultipoleTerm(1 / sqrt(4π), 1, [1], [Z0], [l], c[2:end]), resid
end

# −d₂ Σ_{i≠j NN} e_i^z e_j^z: one directed member per ordered NN pair.
function two_ion_terms(d2::Real)
    n1 = SCEFitting.Harmonics.N1
    F = zeros(3, 3)
    F[2, 2] = 1.0                                  # (m = 0) ⊗ (m = 0): Z_10 = N1·z
    return [MultipoleTerm(-d2 / (n1^2 * 4π), 2, [1, 1], [Z0, s * a], [1, 1], copy(F))
            for a in AXES for s in (1, -1)]
end

uniaxial(K) = onsite_term(e -> -K * e[3]^2, 2)
cubic(Kc) = onsite_term(e -> -Kc / 2 * (e[1]^4 + e[2]^4 + e[3]^4), 4)

# Each benchmark: the term groups (name => terms), the Cartesian parameters, the
# constraint angle, the torque → K conversion, and the bare constants of its parts.
function benchmark(name::AbstractString; K = K0)
    ex = sc_pair_terms(J)
    if name == "B1"
        t, res = uniaxial(K)
        return (; groups = ["exchange" => ex, "single-ion" => [t]], res,
                p = (; J, K1 = K, Kc = 0.0, d2 = 0.0), θ = π / 4,
                parts = ["total" => K])
    elseif name == "B2"
        t, res = cubic(K)
        return (; groups = ["exchange" => ex, "cubic" => [t]], res,
                p = (; J, K1 = 0.0, Kc = K, d2 = 0.0), θ = π / 8,
                parts = ["total" => K])
    elseif name == "B3"
        return (; groups = ["exchange" => ex, "two-ion" => two_ion_terms(K / 6)],
                res = 0.0, p = (; J, K1 = 0.0, Kc = 0.0, d2 = K / 6), θ = π / 4,
                parts = ["total" => K])
    elseif name == "B4"
        t, res = uniaxial((1 - ALPHA) * K)
        return (; groups = ["exchange" => ex, "two-ion" => two_ion_terms(ALPHA * K / 6),
                            "single-ion" => [t]], res,
                p = (; J, K1 = (1 - ALPHA) * K, Kc = 0.0, d2 = ALPHA * K / 6),
                θ = π / 4,
                parts = ["total" => K, "two-ion" => ALPHA * K,
                         "single-ion" => (1 - ALPHA) * K])
    end
    error("unknown benchmark $name")
end

cK(name, θ) = name == "B2" ? -2 / sin(4θ) : -1 / sin(2θ)
tiled(terms) = TiledHamiltonian(1, terms; dims = (L, L, L))
group_terms(b, names) = reduce(vcat, [ts for (g, ts) in b.groups if g in names])

# --- the independent Cartesian energy -------------------------------------------------

lin(i, j, k) = 1 + mod(i, L) + L * (mod(j, L) + L * mod(k, L))

# E = J Σ_bonds e·e′ − K1 Σ z² − (Kc/2) Σ (x⁴ + y⁴ + z⁴) − d₂ Σ_{i≠j NN} z z′, every
# bond visited once (the ordered-pair sum is twice the bond sum).
function cart_energy(cfg, p)
    E = 0.0
    for k = 0:(L - 1), j = 0:(L - 1), i = 0:(L - 1)
        e = cfg[lin(i, j, k)]
        E += -p.K1 * e[3]^2 - p.Kc / 2 * (e[1]^4 + e[2]^4 + e[3]^4)
        for (di, dj, dk) in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
            f = cfg[lin(i + di, j + dj, k + dk)]
            E += p.J * dot(e, f) - 2 * p.d2 * e[3] * f[3]
        end
    end
    return E
end

near_ordered(rng, n̂, σ) =
    SpinConfig([normalize(n̂ + σ * SVector(randn(rng), randn(rng), randn(rng)))
                for _ = 1:L^3])
random_config(rng) = SpinConfig([rand_unit(rng) for _ = 1:L^3])
rotate_all(cfg, w, α) = SpinConfig([rot_about(e, w, α) for e in cfg])

# (V1)–(V3) for one benchmark; returns true when every check passes.
function verify(name, b)
    N = L^3
    H = tiled(group_terms(b, first.(b.groups)))
    Han = tiled(group_terms(b, filter(!=("exchange"), first.(b.groups))))
    Hex = tiled(group_terms(b, ["exchange"]))
    pan = merge(b.p, (; J = 0.0))
    all(lin(i, j, k) == MC.site_index(H, 1, (i, j, k))
        for k = 0:(L - 1), j = 0:(L - 1), i = 0:(L - 1)) ||
        error("site order differs from the hand-written index")
    rng = Xoshiro(2103)
    n̂ = vdir(b.θ, 0.0)
    cfgs = [[random_config(rng) for _ = 1:60]; [near_ordered(rng, n̂, 0.2) for _ = 1:60]]
    function ediff(Hx, px)
        d = [total_energy(Hx, c) - total_energy(Hx, cfgs[1]) for c in cfgs]
        dc = [cart_energy(c, px) - cart_energy(cfgs[1], px) for c in cfgs]
        return maximum(abs, d - dc) / maximum(abs, dc)
    end
    v1a, v1f = ediff(Han, pan), ediff(H, b.p)
    # (V2) torque vs rigid-rotation central differences of the Cartesian energy
    h = 2e-5
    v2, tex = 0.0, 0.0
    for c in cfgs[[1:4; 61:64]]
        T = MC.total_torque(Han, c)
        for w in (AXES..., rand_unit(rng))
            wv = SVector{3,Float64}(w)
            fd = -(cart_energy(rotate_all(c, wv, h), pan) -
                   cart_energy(rotate_all(c, wv, -h), pan)) / (2h)
            v2 = max(v2, abs(dot(T, wv) - fd) / max(norm(T), 1e-300))
        end
        tex = max(tex, norm(MC.total_torque(Hex, c)))
    end
    # (V3) the uniform state: c_K ê_φ·T / N = the bare constant of every part
    u = SpinConfig(fill(n̂, N))
    v3 = 0.0
    for (part, Kb) in b.parts
        Hp = part == "total" ? H : tiled(group_terms(b, [part]))
        Tφ = dot(veφ(b.θ, 0.0), MC.total_torque(Hp, u)) / N
        v3 = max(v3, abs(cK(name, b.θ) * Tφ - Kb) / Kb)
    end
    ok = v1a < 1e-10 && v1f < 1e-10 && v2 < 1e-7 && tex <= 1e-12 * N && v3 < 1e-10 &&
         b.res < 1e-12
    pf("  [%s] projection residual %.1e; V1 ΔE rel. err. anisotropy %.1e, full %.1e;" *
            " V2 torque rel. err. %.1e, |T_ex| %.1e; V3 %.1e  %s\n",
            name, b.res, v1a, v1f, v2, tex, v3, ok ? "ok" : "FAIL")
    return ok
end

# --- observables ----------------------------------------------------------------------

const BONDS = [(lin(i, j, k), lin(i + di, j + dj, k + dk))
               for k = 0:(L - 1), j = 0:(L - 1), i = 0:(L - 1)
               for (di, dj, dk) in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]

function scaling_observables(H, c, partials)
    n̂ = c.direction
    P2 = Observable(:P2, 1, (cfg, E, Hr) -> sum(e -> 1.5 * dot(e, n̂)^2 - 0.5, cfg) /
                                            length(cfg))
    P4 = Observable(:P4, 1, (cfg, E, Hr) -> sum(cfg) do e
        x2 = dot(e, n̂)^2
        (35 * x2^2 - 30 * x2 + 3) / 8
    end / length(cfg))
    A2 = Observable(:A2, 1, (cfg, E, Hr) -> sum(BONDS) do (s, t)
        (3 * dot(cfg[s], n̂) * dot(cfg[t], n̂) - dot(cfg[s], cfg[t])) / 2
    end / length(BONDS))
    return [cmc_observables(H, c); P2; P4; A2; partials]
end

# --- one benchmark run ----------------------------------------------------------------

function run_benchmark(name; K = K0, kts = KTS, seed = SEED, label = name)
    b = benchmark(name; K = K)
    H = tiled(group_terms(b, first.(b.groups)))
    partials = Observable[]
    if name == "B4"
        H2 = tiled(group_terms(b, ["two-ion"]))
        H1 = tiled(group_terms(b, ["single-ion"]))
        partials = [torque_observable(:T_two_ion, H2, H),
                    torque_observable(:T_single_ion, H1, H)]
    end
    con = MagnetizationConstraint(b.θ, 0.0; weights = :uniform)
    veφ(b.θ, 0.0) ≈ SVector(0.0, 1.0, 0.0) || error("ê_φ is not ŷ")
    t = @elapsed rs = run_cmc(H, fill(con, R); kT = kts .* abs(J),
                              sweeps_therm = SWEEPS_THERM,
                              sweeps_measure = SWEEPS_MEASURE,
                              measure_interval = MEASURE_INTERVAL,
                              observables = c -> scaling_observables(H, c, partials),
                              seed = seed)
    nT = length(kts)
    m = [rs[r].points[k].stats[:M_par].mean[1] for r = 1:R, k = 1:nT]
    lanestat(key, c) = [rs[r].points[k].stats[key].mean[c] for r = 1:R, k = 1:nT]
    Kc = cK(name, b.θ)
    Kparts = Dict{String,Matrix{Float64}}()
    Kparts["total"] = Kc .* lanestat(:torque_frame, 1) ./ b.parts[1][2]
    if name == "B4"   # ê_φ = ŷ: component 2 of the Cartesian partial torques
        Kparts["two-ion"] = Kc .* lanestat(:T_two_ion, 2) ./ (ALPHA * K)
        Kparts["single-ion"] = Kc .* lanestat(:T_single_ion, 2) ./ ((1 - ALPHA) * K)
    end
    diag = (; P2 = lanestat(:P2, 1), P4 = lanestat(:P4, 1),
            A2 = lanestat(:A2, 1))
    health = (; resid = maximum(r -> maximum(p -> p.stats[:constraint_residual].mean[1],
                                             r.points), rs),
              acc = extrema(p.acceptance_metropolis for r in rs for p in r.points),
              step = extrema(p.final_step for r in rs for p in r.points),
              drift = maximum(p.max_drift for r in rs for p in r.points),
              nTn = maximum(abs(p.stats[:torque_frame].mean[3]) /
                            max(p.stats[:torque_frame].err[3], 1e-300)
                            for r in rs for p in r.points))
    return (; name, label, b, H, rs, m, Kparts, diag, health, t, kts, K)
end

# --- analysis -------------------------------------------------------------------------

lane_σ(X) = vec(std(X; dims = 1)) ./ sqrt(size(X, 1))
pooled(X) = vec(mean(X; dims = 1))

# Weighted LS line y = a + n x; returns (a, n).
function wline(x, y, w)
    W = sum(w)
    x̄, ȳ = sum(w .* x) / W, sum(w .* y) / W
    n = sum(w .* (x .- x̄) .* (y .- ȳ)) / sum(w .* (x .- x̄) .^ 2)
    return (ȳ - n * x̄, n)
end

function fit_window(m, Kr, mmin)
    mp, Kp = pooled(m), pooled(Kr)
    win = findall(>=(mmin), mp)
    length(win) >= 3 || return nothing
    w = (Kp[win] ./ (lane_σ(Kr)[win] .* sqrt(size(Kr, 1)))) .^ 2   # 1/σ_rel² per lane
    fits = [wline(log.(m[r, win]), log.(Kr[r, win]), w) for r = 1:size(m, 1)]
    a, n = first.(fits), last.(fits)
    Rr = length(fits)
    # quadratic in log m on the pooled means (diagnostic)
    x, y = log.(mp[win]), log.(Kp[win])
    q = [ones(length(x)) x x .^ 2] \ y
    return (; win, n = mean(n), σn = std(n) / sqrt(Rr), a = mean(a),
            σa = std(a) / sqrt(Rr), nq = q[2], mrange = extrema(mp[win]))
end

function report(run)
    println("\n", "-"^92)
    @printf("%s (%s): wall %.1f s for %d lanes × %d temperatures × %d sweeps\n",
            run.label, join(first.(run.b.groups), " + "), run.t, R, length(run.kts),
            SWEEPS_THERM + SWEEPS_MEASURE)
    h = run.health
    pf("  health: max ⟨residual⟩ %.1e, acceptance %.3f–%.3f, step %.3f–%.3f, " *
            "max drift %.1e, max |⟨n̂·T⟩|/σ %.2f\n", h.resid, h.acc..., h.step...,
            h.drift, h.nTn)
    mp, σm = pooled(run.m), lane_σ(run.m)
    diagkey = run.name == "B2" ? :P4 : run.name == "B3" ? :A2 : :P2
    println("  kT/|J|   m (pooled)        K_eff/K (pooled)      local slope      " *
            "K/K vs O(K) avg ($(diagkey))")
    Kr = run.Kparts["total"]
    Kp, σK = pooled(Kr), lane_σ(Kr)
    dg = run.name == "B4" ?
         ALPHA .* pooled(run.diag.A2) .+ (1 - ALPHA) .* pooled(run.diag.P2) :
         pooled(getfield(run.diag, diagkey))
    for k in eachindex(run.kts)
        sl = ""
        if k < length(run.kts)
            s = [log(Kr[r, k + 1] / Kr[r, k]) / log(run.m[r, k + 1] / run.m[r, k])
                 for r = 1:R]
            sl = @sprintf("%7.3f ± %.3f", mean(s), std(s) / sqrt(R))
        end
        @printf("  %5.2f   %.5f ± %.5f   %.6f ± %.6f   %-16s %+.2e\n", run.kts[k],
                mp[k], σm[k], Kp[k], σK[k], sl, Kp[k] / dg[k] - 1)
    end
    verdicts = Bool[]
    for (part, _) in run.b.parts
        key = part == "total" ? run.name : "$(run.name):$part"
        ref = REF[key]
        f = fit_window(run.m, run.Kparts[part], ref.mmin)
        if f === nothing
            println("  [$key] fewer than 3 temperatures in the window m ≥ $(ref.mmin)")
            push!(verdicts, false)
            continue
        end
        ea, σea = exp(f.a), exp(f.a) * f.σa
        okn = abs(f.n - ref.gate) <= 3 * f.σn + ref.Δn
        oka = abs(ea - 1) <= 3 * σea + ref.Δa
        push!(verdicts, okn && oka)
        pf("  [%-14s] window m ≥ %.2f (%d T, m %.3f–%.3f): n = %.4f ± %.4f " *
                "(quadratic n₀ %.3f)\n", key, ref.mmin, length(f.win), f.mrange..., f.n,
                f.σn, f.nq)
        pf("      gate n_ref = %.4f: dev %+.4f vs allowance 3σ + %.3f = %.4f  %s;" *
                "  literature %.2f: dev %+.4f (%.1fσ)\n", ref.gate, f.n - ref.gate,
                ref.Δn, 3 * f.σn + ref.Δn, okn ? "ok" : "FAIL", ref.lit, f.n - ref.lit,
                (f.n - ref.lit) / f.σn)
        pf("      T → 0: K_eff(m → 1)/K_bare = %.5f ± %.5f vs allowance 3σ + %.3f" *
                "  %s\n", ea, σea, ref.Δa, oka ? "ok" : "FAIL")
    end
    return all(verdicts)
end

function b4_identities(run)
    b = run.b
    H = run.H
    Hex = tiled(group_terms(b, ["exchange"]))
    H2 = tiled(group_terms(b, ["two-ion"]))
    H1 = tiled(group_terms(b, ["single-ion"]))
    rng = Xoshiro(2104)
    cfgs = [[r.final_config for r in run.rs];
            [near_ordered(rng, vdir(b.θ, 0.0), 0.3) for _ = 1:20]]
    worst = 0.0
    for c in cfgs
        T = MC.total_torque(H, c)
        parts = MC.total_torque(Hex, c) + MC.total_torque(H2, c) + MC.total_torque(H1, c)
        worst = max(worst, norm(T - parts) / norm(T))
    end
    # binned means: total = two-ion + single-ion (+ the exchange torque, rounding)
    wm = 0.0
    for r in run.rs, p in r.points
        tot = p.stats[:torque].mean
        s = p.stats[:T_two_ion].mean + p.stats[:T_single_ion].mean
        wm = max(wm, norm(tot - s) / norm(tot))
    end
    ok = worst <= 1e-12 && wm <= 1e-10
    pf("  B4 identities: sample-wise |T − ΣT_part|/|T| ≤ %.1e (%d configurations), " *
            "binned means ≤ %.1e  %s\n", worst, length(cfgs), wm, ok ? "ok" : "FAIL")
    return ok
end

function write_rows(io, run)
    for (part, _) in run.b.parts, k in eachindex(run.kts), r = 1:R
        @printf(io, "%s\t%s\t%.4f\t%d\t%.8f\t%.8e\t%.8e\t%.8e\t%.8e\n", run.label, part,
                run.kts[k], r, run.m[r, k], run.Kparts[part][r, k], run.diag.P2[r, k],
                run.diag.P4[r, k], run.diag.A2[r, k])
    end
end

# --- main -----------------------------------------------------------------------------

banner("G21 — anisotropy scaling vs m (Callen–Callen, Mryasov two-ion), " *
       (FULL ? "FULL" : PILOT ? "PILOT (m(T) only)" : "quick") *
       ": sc $(L)³, $R lanes, $SWEEPS_THERM + $SWEEPS_MEASURE sweeps per T, " *
       "measure_interval $MEASURE_INTERVAL")
println("K0 = $K0 |J|, J = $J, α = $ALPHA; kT/|J| = $KTS; n₂(spin wave, L = $L) = $N2")

if PILOT
    t = @elapsed run = run_benchmark("B1")
    println("pilot (B1 model): kT/|J|, pooled m ± σ; wall $(round(t; digits = 1)) s, " *
            @sprintf("%.2f μs per site-sweep per lane",
                     1e6 * t / (R / Threads.nthreads()) /
                     (length(KTS) * (SWEEPS_THERM + SWEEPS_MEASURE) * L^3)))
    for (k, kT) in enumerate(KTS)
        @printf("  %5.2f  %.5f ± %.5f\n", kT, pooled(run.m)[k], lane_σ(run.m)[k])
    end
    exit()
end

println("\nModel verification (before any MC):")
vok = all(verify(name, benchmark(name)) for name in BENCHES)
vok = vok && verify("B1 (K0/2)", benchmark("B1"; K = K0 / 2))
vok || error("model verification failed — no MC run")

allok = true
io = DATAFILE === nothing ? nothing : open(DATAFILE, "w")
io === nothing || println(io, "bench\tpart\tkT\tlane\tm\tK_over_Kbare\tP2\tP4\tA2")
t_total = @elapsed for name in BENCHES
    run = run_benchmark(name)
    ok = report(run)
    name == "B4" && (ok &= b4_identities(run))
    io === nothing || write_rows(io, run)
    @printf("  %s verdict: %s\n", name, ok ? "PASS" : "FAIL")
    global allok &= ok
    if name == "B1"   # the O(K²) check: K0/2 at one temperature
        half = run_benchmark("B1"; K = K0 / 2, kts = [KT_HALF], seed = SEED + 1,
                             label = "B1 (K0/2)")
        k = findfirst(==(KT_HALF), KTS)
        x, y = run.Kparts["total"][:, k], half.Kparts["total"][:, 1]
        σc = sqrt(std(x)^2 / R + std(y)^2 / R)
        okh = abs(mean(x) - mean(y)) <= 3σc
        pf("  O(K²) check at kT = %.2f: K_eff/K = %.6f ± %.6f (K0) vs %.6f ± %.6f " *
                "(K0/2), dev %+.2fσ  %s (%.1f s)\n", KT_HALF, mean(x), std(x) / sqrt(R),
                mean(y), std(y) / sqrt(R), (mean(x) - mean(y)) / σc,
                okh ? "ok" : "FAIL", half.t)
        io === nothing || write_rows(io, half)
        global allok &= okh
    end
end
io === nothing || close(io)
@printf("\nG21 verdict: %s (total MC wall %.1f min)\n", allok ? "PASS" : "FAIL",
        t_total / 60)
