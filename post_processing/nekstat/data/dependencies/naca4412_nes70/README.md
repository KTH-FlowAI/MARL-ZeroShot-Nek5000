# NACA4412 dual NES post-processing (70 STS fields)

Standalone geometry/interpolation/build dependencies for the `*_NES70`
simulation cases. The existing 66- and 68-field templates are unchanged.
Use `configs/naca4412_nes70_post.yml`, setting `source.path` and the correct
statistics sampling window. Each selected STS header must have exactly 70
fields; mixed/legacy input is rejected before scalar loading.

| STS field | Python/MAT field | Definition before span/time averaging |
| --- | --- | --- |
| 67 | `act_cost_p_bewley` | `abs((p-pbar)*phi)` |
| 68 | `act_cost_k_bewley` | `0.5*rho*abs(phi)**3` |
| 69 | `act_cost_p_hasegawa` | `max((p-pbar)*phi,0)` |
| 70 | `act_cost_k_hasegawa` | `0.5*rho*max(phi**3,0)` |

`phi` is the total prescribed wall-normal velocity, including uniform
suction or separate blowing where that simulation applies them. `pbar` is
the instantaneous spanwise mean at each surface position. These are scalar
costs already computed before averaging in the simulation; post-processing
does not rotate, recenter, clip, or take absolute values again. The output
contains 70 statistics followed by the original 68 derivatives.

The matching NACA4412 geometry and interpolation mesh are copied from
the existing template. Extra scalar fields need no mesh regeneration.
Use the wall values and integrate over the full actuated surface, including
any separate blowing patch. This exporter does not select a drag baseline
or compute normalized whole-wing NES.

```bash
PYTHONPATH=src python3 -m nekstat.cli build configs/naca4412_nes70_post.yml --rebuild
PYTHONPATH=src python3 -m nekstat.cli run configs/naca4412_nes70_post.yml
```

The separate `nek5000_4412_nes70` executable was built successfully.
All 23 Python tests passed, including the 70-field binary layout, unchanged
derivative offsets and original statistics, four-field MAT round trips,
and rejection of incomplete/mixed export schemas. No production STS dataset
was processed during preparation.
