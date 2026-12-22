# SPDX-License-Identifier: Apache-2.0
"""Work in progress from Dec 22 2026. Nothing imports this package.

Drop-in candidates for the persistent gfx1250 kernels. The flags below are module constants of
each file and are off by default; set them before the kernel is built.

latent_moe_front_a11  replaces ops/latent_moe_persist_gfx1250.py. Faster hand-offs up to the expert
                      table. Bit-exact in the 8-row benches made. No race test, no 16/48-row check.
latent_moe_tail_b13   same base, faster experts and tail. Same status. Not combined with a11 yet.
latent_moe_front_a12  a11 plus a shorter top-16 and an early expert table. Compiles, never launched.
dsa_v13_pairs         replaces dsa_persist_gfx1250. Validated: bit-exact and race-tested.
dsa_v18_sweep         faster than v13, bit-exact at 8 rows with 397K context. No race test. Fewer than
                      8 rows, more than 8 rows, short contexts and the refinement path are untested.
                      Set monokernel.L1A_DIRECT = 0 before testing more than 8 rows.
"""

_MOE_BASE = dict(PF_END=6, PF_ROUTE=6, WS_TDM=1, DN_LAG=100, HALF=3)
MOE_FRONT_A11_FLAGS = dict(
    _MOE_BASE, TOPK_FAST=1, PK_PART=1, SH_LAG0=240, SH_LAG=160, FR_WIN=3, XS=1, PF_SPLIT=2
)
MOE_TAIL_B13_FLAGS = dict(_MOE_BASE, SHP_PRE=1)
