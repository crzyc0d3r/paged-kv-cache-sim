# Paged key-value cache simulator

Compare three ways to store the keys and values used during transformer
decoding. This NumPy simulator measures how many requests fit into a
fixed memory budget when each request reserves its maximum length,
allocates blocks as needed or shares a common prompt.

## Run the experiments

From the repository root, install NumPy and run the driver using its
full filename in this checkout.

```bash
python -m pip install numpy
python simulate.py.tmp.79924.fc85d93ac06a
```

The experiments use synthetic tensors and fixed random seeds. They run
on the CPU without a model download.

## Reading the results

1. **Correctness.** The first experiment checks that attention over
   100 tokens matches a contiguous reference, that 16-token blocks require
   seven allocations, that a fork stays isolated after a write and that
   freeing both sequences returns every block to the pool.
2. **Prefix sharing.** Eight requests share one 512-token prompt and each
   adds 64 tokens. The prompt needs 32 blocks and each reply needs four.
   That makes **64 physical blocks** with sharing and **288** with separate
   prompt copies.
3. **Capacity.** The final table compares 100 requests under a budget of
   64,000 token slots. Read the admitted count alongside utilization, the
   fraction of allocated slots that hold data.

## How it works

![Eight sequences use 64 physical blocks with prefix sharing or 288 with independent copies.](docs/architecture.svg)

[BlockPool](pagedkv/pool.py) owns fixed-size blocks and counts references.
Each [PagedSequence](pagedkv/sequence.py) maps logical positions to those
blocks. Forking shares the prefix. Appending to a shared partial block
first makes a private copy.

[Attention](pagedkv/attention.py) gathers the blocks into contiguous arrays
before computing a single-head result. The comparison with the
[contiguous allocator](pagedkv/contiguous.py) measures storage and
capacity. It does not benchmark GPU kernels or decoding speed.
