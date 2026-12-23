# What matched, and under which settings?

[Results](base.md) · [605 cases](matrix.tsv) · [All run digests](hashes.tsv) · [Original settings by group](protocols.json) · [Other observations](other-runs.json)

The matrix compares two independently generated continuations at each request. It uses the frozen reference `e5235741` and the full candidate tree `f9fcdb67`. The [timer](base.md) used `dev` at `f041a45c`. The candidate ran on one NVIDIA RTX PRO 6000 Blackwell Server Edition under memory limits. The host held excess VRAM aside and applied a cgroup cap with swap disabled. [Weights and shard hashes](weights.json) · [Probe excerpt](probe.txt) · [Binary identities](binaries.json).

### From a case to its evidence

For example, case **155** is turn six of an IQ2_XS conversation under 12 + 96 GB. In [matrix.tsv](matrix.tsv) its group identifies the launch. The reference reused zero prefix tokens and Flash reused 5,120. [The two digest columns](vectors/05.tsv) agree at every choice for that case. Under a different reference configuration all 128 vectors differed even though both engines emitted the same text.

Each of the 125 groups starts in a fresh process with a warm-up. Subsequent requests stay in order. The groups cover a 64, 512, 64 sequence, a standalone 512, eight chat turns and a context curve. One profile needs two curve groups. The group selection favours compatible buffer geometry and the original reference where possible. It chooses the whole group from configuration metadata before comparing outputs. This prevents mixing individual turns from different trials.

The [group list](protocols.json) gives the measured settings on both sides and the order of case IDs, with 0 for warm-up. [hashes.tsv](hashes.tsv) uses the group and case together as the key. It reports SHA-256 over the concatenated binary vector hashes, over the ordered greedy IDs as little-endian unsigned 32-bit integers, and over the output bytes, separately for both programs. Each per-profile TSV includes the full vector digests from both sides. A difference in one component will change the digest, but the digest alone cannot recover that component or estimate an error norm.

### Reference variants

| Reference | Cases | What changed |
|---|---:|---|
| Same limits | 355 | 335 fresh reference cases plus 20 from an archived IQ3_XXS reference at 32 + 64 GB. A used controlled allocation and expert-transfer settings. |
| Different limits | 136 | A ran with a different memory allowance. These cases test the candidate output while the candidate stays inside its profile. |
| Mapped K/V | 24 | Diagnostic A placed FP16 cache copies in GPU-addressable pinned host RAM. The kernels and element types were unchanged. |
| Mixed IQ1_S | 90 | Original A rejects layer 18. The diagnostic loader treats the IQ2_S gate, IQ2_XXS up and Q2_0 down projections separately. This group includes all 35 paged cases. |

For a typical `reserved` pair both programs set `COLI_CUDA_KV_START=0`. A also uses `COLI_CUDA_CHAIN_POOL_READ=1`, `COLI_CUDA_CHAIN_POOL_LOAN=0` and `COLI_CUDA_CHAIN_SWAP=0`. Other original-reference protocols adjust initial cache size, headroom, stage size, segment length or QSA memory. The actual values are recorded per group. These comparisons do not establish parity when each engine chooses all defaults.

In the 19 IQ1_S FP16 cases at 8 + 96 GB the initial buffers held 1,024 rows on A and 2,048 on B. The larger reservation still permitted 1,024-row compute chunks. For the two largest models, a separate copy of a weight shard used VRAM outside the candidate's allowance. It served as backing storage. The controlled capacity says nothing about the bandwidth or price of a smaller card.

### Where outputs differed

- On IQ1_M, changing the reference prompt block from 1,024 to 256 rows changed the first vector of the 512-token input. The first different ID was at step 20.
- For case 155, aligning the last QSA score block to 63 rows recovered all 128 matches. Testing only token IDs would have missed the discrepancy.
- An earlier Q2_0 control used a different pair, `dev f0148844` and candidate tree `4c572864`. Automatic settings matched 0 of 384 vectors. With `COLI_CUDA_CHAIN_POOL_READ=1` on the reference, 384 of 384 matched.
- [Other runs](other-runs.json) lists 11 mismatching observations from alternate protocols. Four incomplete group trials are recorded separately. None of these trials adds a case to the 605.

The matrix I/O check observed no weight reads on B in the 246 requests it monitored. There is no counter for the other 359. There are 22 A rows with a recorded read, including shared references. A read means both process bytes and sectors on the dedicated weight volume increased. The volume was backed by RAM. The timing campaign used its own sampling and stopping rules.

### Per-profile vector digests

| Profile | Weights | VRAM + RAM in GB | K/V bits | Requests | Comparison steps |
|---:|---|---|---:|---:|---:|
| [01](vectors/01.tsv) | IQ1_M | 12 + 96 | 16 | 20 | 2,560 |
| [02](vectors/02.tsv) | IQ1_M | 16 + 96 | 16 | 20 | 2,560 |
| [03](vectors/03.tsv) | IQ1_M | 24 + 64 | 16 | 20 | 2,560 |
| [04](vectors/04.tsv) | IQ1_M | 32 + 64 | 16 | 20 | 2,560 |
| [05](vectors/05.tsv) | IQ2_XS | 12 + 96 | 16 | 20 | 2,560 |
| [06](vectors/06.tsv) | IQ2_XS | 16 + 96 | 16 | 20 | 2,560 |
| [07](vectors/07.tsv) | IQ2_XS | 24 + 64 | 16 | 20 | 2,560 |
| [08](vectors/08.tsv) | IQ2_XS | 32 + 64 | 16 | 20 | 2,560 |
| [09](vectors/09.tsv) | IQ3_XXS | 12 + 96 | 16 | 20 | 2,560 |
| [10](vectors/10.tsv) | IQ3_XXS | 16 + 96 | 16 | 20 | 2,560 |
| [11](vectors/11.tsv) | IQ4_XS | 12 + 96 | 16 | 20 | 2,560 |
| [12](vectors/12.tsv) | IQ4_XS | 16 + 96 | 16 | 20 | 2,560 |
| [13](vectors/13.tsv) | Q2_0 | 12 + 96 | 16 | 20 | 2,560 |
| [14](vectors/14.tsv) | Q2_0 | 16 + 96 | 16 | 20 | 2,560 |
| [15](vectors/15.tsv) | Q2_0 | 24 + 64 | 16 | 20 | 2,560 |
| [16](vectors/16.tsv) | Q2_0 | 32 + 64 | 16 | 20 | 2,560 |
| [17](vectors/17.tsv) | Q2_K_XL | 12 + 96 | 16 | 20 | 2,560 |
| [18](vectors/18.tsv) | Q2_K_XL | 16 + 96 | 16 | 20 | 2,560 |
| [19](vectors/19.tsv) | Q2_K_XL | 24 + 64 | 16 | 18 | 2,304 |
| [20](vectors/20.tsv) | Q2_K_XL | 32 + 64 | 16 | 20 | 2,560 |
| [21](vectors/21.tsv) | Q3_K_XL | 12 + 96 | 16 | 20 | 2,560 |
| [22](vectors/22.tsv) | Q3_K_XL | 16 + 96 | 16 | 20 | 2,560 |
| [23](vectors/23.tsv) | IQ1_M | 16 + 64 | 16 | 20 | 2,560 |
| [24](vectors/24.tsv) | IQ1_M | 12 + 64 | 16 | 18 | 2,304 |
| [25](vectors/25.tsv) | Q2_0 | 16 + 64 | 16 | 19 | 2,432 |
| [26](vectors/26.tsv) | IQ3_XXS | 32 + 64 | 16 | 20 | 2,560 |
| [27](vectors/27.tsv) | IQ1_S | 12 + 64 | 16 | 19 | 2,432 |
| [28](vectors/28.tsv) | IQ1_S | 8 + 64 | 16 | 17 | 2,176 |
| [29](vectors/29.tsv) | IQ1_S | 8 + 96 | 16 | 19 | 2,432 |
| [30](vectors/30.tsv) | IQ1_S | 8 + 64 | 4 | 18 | 2,304 |
| [31](vectors/31.tsv) | IQ1_S | 8 + 64 | 8 | 17 | 2,176 |
