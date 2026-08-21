# Upstream lineage and modification history

This repository is an attributed derivative of
[xwshen51/DEAR](https://github.com/xwshen51/DEAR), imported from upstream
`main` at commit
[`54a5603c6ae044bef52a98bcc7bc8b6835a30027`](https://github.com/xwshen51/DEAR/commit/54a5603c6ae044bef52a98bcc7bc8b6835a30027)
(2022-10-10). The upstream repository and this derivative are licensed under
Apache-2.0; see `LICENSE` and `NOTICE`.

The following files retain substantial upstream DEAR code and history:

| This repository | Upstream source | Modifications |
|---|---|---|
| `src/dear_highres/bgm.py` | `bgm.py` | Package imports, component seeding, inference/correctness fixes |
| `src/dear_highres/causal_model.py` | `causal_model.py` | Package integration and explicit counterfactual intervention API |
| `src/dear_highres/datasets.py` | `utils.py` (`dataload_withlabel`) | Explicit schemas, deterministic order, satellite tiles, fixed image-domain/resize contracts |
| `src/dear_highres/resnet.py` | `resnet.py` | Package integration and batch-size-one-safe normalization |
| `src/dear_highres/sagan.py` | `sagan.py` | Resolution-generic 64/96/128 construction and discriminator shape fix |
| `src/dear_highres/train.py` | `train.py` | One configurable trainer, portable logging/checkpoints, domain and seed contracts |

The extraction commit in this repository is `792a7ed` (2026-08-17). Further
changes are listed in `CHANGELOG.md`. This ledger preserves source lineage
because the standalone extraction did not import the upstream Git commit DAG.

The original paper citation is retained in `CITATION.cff`, `NOTICE`, and the
README. Removed upstream-only experiment scripts, result images, and adapters
are available in the upstream repository at the pinned commit above.
