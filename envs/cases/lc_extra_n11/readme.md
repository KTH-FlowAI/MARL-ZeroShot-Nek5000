# lc_extra_n11: Type-II channel training

This active case restores the legacy channel sources from
`envs/exp_cases/lc_extra_n11`. The archived copy is retained for provenance.
The mesh uses 12 x 9 x 11 spectral elements, 12 GLL nodes per edge,
and an open-channel domain of `(2*pi, 1, pi)`. `SIZE` defines the compiled
mesh dimensions; the main training YAMLs use matching metadata.
Shared mesh inputs are in `data/simulations/refined_large_channel`.

## Reward convention

With `runner.reward_fn: net_gain`, both signed fluxes are averaged over
x and z before their absolute values are taken at each solver step:

- Pressure cost: `abs(mean_xz(p_prime * v_wall))`.
- Kinetic cost: `rho/2 * abs(mean_xz(v_wall**3))`.

These values are then averaged over the action interval. Python subtracts
the normalized costs from the wall-shear reduction (`U_b = 1`). This is
the paper's Type-II training convention. The separate `lc_extra_n11_Bewley`
case retains Type I for deterministic paper evaluation. A deterministic
run of this Type-II case still reports Type II; selecting `net_gain`
alone does not change the convention.

Commit `f6d6268` moved pressure-work magnitudes after spatial averaging.
The archived kinetic term still used local magnitudes. This restored case
also moves the kinetic magnitude after both spatial averages, matching
the Type-II equation in the R2 manuscript.

## Build and use

From the repository root:

```bash
bash utils/compile_case.sh --path envs/cases/lc_extra_n11 --solver drl
bash utils/compile_case.sh --path envs/cases/lc_extra_n11 --solver raw
```

The coupled binary is `nek5000`; embedded evaluation uses `nek5000_solo`.
Build fresh binaries: stale executables from the archived case are not copied.
Set `simulation.compile_path: envs/cases/lc_extra_n11` and use the matching shared
mesh, restart fields, and MPI capacity from the intended YAML configuration.
