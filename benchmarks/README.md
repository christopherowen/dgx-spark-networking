# Benchmarks

`benchmark_oneshot.py` times the one-shot all-reduce and all-gather
against torch.distributed (NCCL) on every rank, eager and graph-replayed,
with correctness gates before and after timing and one JSON receipt (schema
`sparknet.oneshot.benchmark`) holding the command, source revision, GPU
identities, raw samples, per-rank medians and the cross-rank
median-of-slowest summary. Launch with torchrun, one process per node, in an
owned cluster window with serving stopped.

`mesh_ring.c` times DirectMesh's all-gather and exchange between real Sparks without a
GPU, checks every byte that arrives, and shows how long the others take to notice a rank
that died. Build it with
`mkdir -p build && cc -O2 -std=gnu11 -Iinclude benchmarks/mesh_ring.c
sparknet/oneshot/_roce_proxy.c sparknet/oneshot/_roce_config.c -libverbs -lpthread -o build/mesh_ring` and start it on
every node; the head of the file says how.
