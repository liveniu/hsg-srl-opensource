# Pretrained checkpoints

Eleven supported domains include:

| File | Contents |
| --- | --- |
| `hsg_srl_seed{0,1,2}.pt` | Shared bounded residual models |
| `penalties_only_seed*.pt`, `bound_only_seed*.pt`, `mvc_only_seed*.pt` | Constraint controls |
| `constant_seed*.json`, `affine_seed*.json` | Camera-level fitted controls |
| `support.json` | Cameras, split bounds and pair support |
| `pair_order.npz` | Camera/track/time ordering keys and first-512 temporal hashes |

M0/M1 contain support/order metadata and use HSG. Model files are tensor state dictionaries loaded with `weights_only=True`. `manifest.json` lists asset hashes and sizes.

New training writes to `results/trained/`. Select it with `eval.py --checkpoint-root results/trained`. Run pair preparation to regenerate the feature arrays required for training.
