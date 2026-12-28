# TODO

## Cross-modality (off-diagonal) covariance

Raised 2026-12-28 while discussing the explainer film. If each modality sends only its own message, the receiver gets $T_c\xi$ and $T_cCT_c^\top$, and the cross blocks $T_cCT_d^\top$ with $c\neq d$ are lost. The full belief crosses only as one joint message through the stacked $T$.

What the option comments in `vfe3/config.py` say (read 2026-12-28, the implementation was not checked):

- `predictive_covariance = "passthrough"` keeps the incoming covariance, so attention sends no covariance at all, diagonal or not.
- `predictive_covariance = "moment_matched"` with the kernel readout computes an exact moment-matched covariance and mentions sums over head pairs $(h,g)$, which suggests that the cross blocks are already included.

To do:

- [ ] Confirm in the implementation, on a tiny float64 model, that `moment_matched` includes the blocks with $h\neq g$, and note what is dropped when covariances are stored diagonally.
- [ ] If they are included, no new model is needed. Compare `moment_matched` with `passthrough`, and with a variant that zeroes the blocks $h\neq g$, to see whether the cross terms help prediction.
- [ ] If they are not included, design the joint message first.
- [ ] Any training run needs a size estimate and the author's go-ahead.
