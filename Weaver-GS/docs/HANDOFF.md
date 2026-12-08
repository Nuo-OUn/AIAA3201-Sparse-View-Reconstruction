# Handoff notes


All active formal experiments were verified complete at the 2026-11-14 closeout: 609 final 30k results across main, OOD and additional controls, plus 25 visualization diagnostic tasks and five CPU scorer ablations. The experiment source uses historical internal names (G1/W0/QSS/scale399); `configs/method_names.json` maps them to paper terminology.

Datasets and large third-party assets are external. The small deployed scorer is included in this folder; the exact G1/W0 1000-update LoRA tensors are supplied as same-repository Release assets (see `models/README.md`). All have content hashes and origin records. A collaborator can reproduce every reported aggregate and figure locally without a GPU. Re-running full reconstruction requires dataset access, the supplied endpoint tensors, Linux/CUDA and a new machine-specific workspace binding. No old cluster access configuration, scheduler credentials or automatic submission controller is shipped.

`code/campaign` and `code/native_project` are source-level scientific worker snapshots. They retain fail-closed execution/specification checks and some historical module names required by imports. `/workspace/owner_a`, `/workspace/owner_b` and `/workspace/accelerator` are anonymous logical aliases, not working accounts. Do not use their recorded source hashes as hashes of the anonymized copies. `provenance/source_map.json` and `native_source_map.json` separate original and exported bytes. Do not remove source/GT/checkpoint guards just to make an unbound archived spec run.

The A800/H100 adapter code and CUDA sources are provided. GPU reruns were intentionally not launched during cleanup, so portability of a newly installed GPU environment is not claimed as tested. Build extensions for the actual device architecture (sm80 or sm90); never reuse an incompatible binary. The original 150-second checkpoint guard, exact cold-restore checks and native optimizer semantics remain in the source.

The private GitHub repository's existing files and history are preserved. This clean folder alone is audited; the older material elsewhere in the repository is outside this handoff and is not certified secret-free. Full datasets, raw training tensors, diffusion weights, environments, transport packages, abandoned trial results, temporary logs and scheduler recovery scripts are excluded.
