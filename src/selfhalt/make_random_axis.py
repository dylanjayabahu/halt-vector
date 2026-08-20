"""Build a RANDOM-DIRECTION control axis for the distillation
specificity ablation (control-direction distillation).

The recon self-halt is trained to reconstruct the STEERED L18 activation
`h_base + sched*(alpha/100)*mean_norm*u` along a unit axis `u` (train_reptarget.py).
The real self-halt uses the value / math-lock-on axis
(`axis_math_lockon.npy`); this writes a magnitude-MATCHED control whose direction
is an isotropic random unit vector instead. The trainer unit-normalizes
`axis[layer]` itself, so the raw values only need to be a fixed-seed Gaussian of
the same [n_layers, hidden] shape as a real axis.

Purpose: show that reconstructing a random direction of the SAME magnitude at
`B_end` does NOT install the halt -> the effect is direction-specific to the value
axis, not "any L18 target at B_end." Companion to the `axis_game.npy` control (a
real but non-stop learned feature) and the inference-side game control (rho=+0.09).

Reproducible: fixed `--seed`; shape read from a reference axis (default the
math-lock-on axis) so it is shaped identically to the real axes.
"""
from __future__ import annotations

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output .npy path (e.g. .../axis_random.npy)")
    ap.add_argument("--ref-axis", default="", help="reference axis .npy to copy shape [n_layers, hidden] from")
    ap.add_argument("--n-layers", type=int, default=28, help="used only when --ref-axis is empty")
    ap.add_argument("--hidden", type=int, default=3584, help="used only when --ref-axis is empty")
    ap.add_argument("--layer", type=int, default=18, help="layer to report unit-norm / orthogonality for")
    ap.add_argument("--seed", type=int, default=17, help="RNG seed (match the main run's seed)")
    args = ap.parse_args()

    if args.ref_axis:
        shape = np.load(args.ref_axis).shape
        print(f"    [shape] from ref {args.ref_axis}: {shape}")
    else:
        shape = (args.n_layers, args.hidden)
        print(f"    [shape] explicit: {shape}")

    rng = np.random.default_rng(args.seed)
    axis = rng.standard_normal(shape).astype(np.float32)   # isotropic; trainer unit-normalizes per layer
    np.save(args.out, axis)

    L = args.layer
    unit = axis[L] / (np.linalg.norm(axis[L]) + 1e-8)
    print(f"    wrote {args.out} shape={axis.shape} seed={args.seed} layer={L} ||unit(L{L})||={np.linalg.norm(unit):.3f}")
    if args.ref_axis:
        ref = np.load(args.ref_axis)
        rlu = ref[L] / (np.linalg.norm(ref[L]) + 1e-8)
        print(f"    cos(random_L{L}, ref_L{L}) = {float(unit @ rlu):+.4f}  (expect ~0: near-orthogonal in {shape[1]}-d)")


if __name__ == "__main__":
    main()
