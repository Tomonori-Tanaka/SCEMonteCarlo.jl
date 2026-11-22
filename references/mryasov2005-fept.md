# Mryasov 2005 — FePt effective spin Hamiltonian, two-ion anisotropy and K ~ M^2.1

- **Citation**: O. N. Mryasov, U. Nowak, K. Y. Guslienko, R. W. Chantrell,
  *Temperature-dependent magnetic properties of FePt: Effective spin Hamiltonian
  model*, Europhys. Lett. 69, 805 (2005).
- **DOI / URL**: arXiv:physics/0411020 (<https://arxiv.org/abs/physics/0411020>)
- **Local PDF**: not stored (the arXiv version was read)
- **Tags**: FePt, two-ion anisotropy, Callen–Callen, temperature scaling of K,
  Langevin dynamics

## Summary

Maps constrained-LSDA energies of non-collinear Fe/Pt configurations onto a
classical Fe-only spin Hamiltonian (Eq. (5)):
`H = −Σ_{i≠j} J̃_ij S_i·S_j − Σ_i d_i (S_i^z)² − Σ_{i≠j} d_ij S_i^z S_j^z`, in which
the induced Pt moments renormalize the Fe–Fe exchange and generate, through the
large Pt spin–orbit term, an effective single-ion term `d_i` (Eq. (6)) and a
two-ion term `d_ij ∝ k_Pt Σ_ν J_iν J_jν` (Eq. (7)). The single-ion constants are
`k_Pt = 1.427 meV` and `k_Fe = −0.097 meV` (K₁(0) = 7.7×10⁷ erg/cc). Langevin
dynamics (long-ranged exchange up to 5 unit cells, spherical particles up to
14464 moments, K₁ from the internal-energy difference — first-order perturbation
theory) gives a two-ion share about nine times the single-ion share; the two-ion
part scales as `M²` over a wide range and the single-ion part as `M³` at low T,
so `K₁(T)/K₁(0) ≈ α M² + (1 − α) M³ ~ M^(3−α)` (Eq. (9)) with `3 − α = 2.09`,
matching the measured `M^2.1`.

## Relevance to this package

The two-ion and mixed benchmarks B3 / B4 of the constrained-MC scaling check
(`bench/validate_cmc_scaling.jl`, decision record `docs/specs/constrained-mc.md`,
"Manual validation", G21): a nearest-neighbour `−d₂ Σ_{i≠j} e_i^z e_j^z` term,
alone and mixed 9:1 with a single-ion `−d₁ Σ (e^z)²`, with the partial torques
(`torque_observable`) separating the two shares as in the paper's Fig. 2a/2b.
Sign convention mirrored: both anisotropy terms enter with a minus sign and
ordered pairs `i ≠ j`.

## Notes

- The paper does NOT tabulate `J_ij` or `J_iν`; those are in its ref. [18],
  O. N. Mryasov, J. Magn. Magn. Mater. 272–276, 800 (2004). The 9:1 ratio and
  `α` are taken from the text (Fig. 2a discussion and Eq. (9)).
- The `M²` law of the two-ion part is the mean-field statement (`f₂(T) =
  ⟨S_i S_j⟩ ~ M²`, the discussion of Eq. (8)). Beyond mean field the pair
  correlation adds a positive correction: at low T the exponent is
  `2 + ⟨u_i·u_j⟩/⟨u_i²⟩` (transverse spin-wave correlation of the pair), which is
  small for long-ranged exchange (as in the paper's FePt model) but 0.34 for
  nearest-neighbour exchange on the simple-cubic lattice (Watson integral) — the
  value the package's B3 benchmark reproduces. So `3 − α` is exchange-dependent;
  it is not a universal law. It also depends on the range of `d_ij` (Eq. (7)
  ties it to the range of the Fe–Pt exchange `J_iν`): G21b measures 2.18 and 2.08 for a two-ion
  term over 26 and 122 neighbours with NN exchange on 12³ spins.
- K₁ here is defined from the internal energy, not the free energy; the two agree
  to first order in the anisotropy (Asselin et al. 2010 make the same remark).
