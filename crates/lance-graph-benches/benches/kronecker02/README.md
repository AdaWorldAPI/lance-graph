# KRONECKER-02 — How much can stay virtual?

Research only, measured against AdaWorldAPI/lance-graph at 47b58c6d287e47c2aeb00b6deb02368f8ac104c1. No public API, owner, planner, addressing scheme or production evaluator changed.

**The consumer decides what can stay virtual.** In the native mixed-axis test, Cube addressed the last cell of 256⁵ × 64 with its existing CartesianLaw. Six independent full masks occupied 168 payload bytes and their product counted 70,368,744,177,664 possible assignments in a lab fold. The actual relation had three observations, two distinct cells and one duplicate. No expansion into 2⁴⁶ rows was needed for any of those answers. The masks exclude mapping, frame, relation and container storage. They describe the domain. They cannot reconstruct those three observations.

The biggest practical opportunity is to eliminate a bound variable before expanding its neighbors. The biggest risk is to discard the observation identity that ties those neighbors together.

## Architecture census

Paths below start in crates/ at the base commit. The source takes precedence over PR summaries.

| Contract or path | Verified behavior |
|---|---|
| #2160, lance-graph-contract/src/lane_law.rs:16–28,100,138 | Keep identity[index].key : identity[index].value. Stored values, presence and computed values have different roles. LawProgram composes single-input affine maps over one modulus (0 denotes wrapping u32). A two-input product, membership lookup or generic join is outside this contract. |
| lance-graph-dt64/src/lane.rs:294,752,793 and src/lib.rs:1241,1266 | bind_lanes, check_bound, bind_law and BindStore admission provide source and method checks. The symbolic variable interface below is a proposal. |
| lance-graph-dt64/src/dr.rs:35–76,467,1026,1284 and src/dr/pair.rs:135,176 | Width is W64 or W256. Dynamic coverage uses tiles. A reserved slot may be absent. Match the basis and frame, including on historical reads. PairPlane preserves pair membership in both directions. Repeated insertions collapse. |
| #2332 / #2345 correspondence, lance-graph-xlog/src/cube.rs:640–650,1032–1042,2306–2308 and lance-graph-planner/tests/hg5_native_correspondence.rs | Cube resolves a key with local or locate. Tiled positions use the tile ordinal and local position. There is no Morton encoding in this path. |
| lance-graph-xlog/src/cube/nary.rs:84–145,241,336,362,545 | CartesianLaw uses a column permutation and suffix products of radices. A space of exactly 2⁶⁴ cells fits u64 addresses, its count needs more bits. nary_groups can allocate a transient permutation of observed rows. |
| lance-graph-xlog/src/cube.rs:1252–1359,1370,1382,1422,1497,1594,1644 | Support, bag counts, admission and Boolean reachability exist. The free-column set restriction still calls mults at line 1285 and retains a tiled refusal. A value bind plus join_size avoids this. |
| quack-mult-lab/src/lib.rs:528–588 and lance-graph-quack/src/lib.rs:475,578 | The lab alternative uses a guarded GroupReduce Count through lower and execute_into. IN expands comparisons. It builds scratch and a sink on each call. SQL WHERE uses validity-aware filtering. This is separate from changing Cube's implementation. |
| lance-graph-mask-risc/src/exec.rs:398–442 and sibling ndarray/src/simd_masking_ops.rs:577,1987, src/simd_avx512.rs:7036 | Ternary mask operations exist. Arm G directly checks ndarray with both truth tables across 17 words. The multi-plane addition schedule is experimental. |
| xlog-relcomp-probe/tests/gate_b.rs:434–443 | The probe declines Magic Sets for a nonrecursive case. The bounded demand transformation tested here runs in Python. |

## Exact semantics

Take compatible domains in a single admitted snapshot. Each independent variable contributes a nonnegative function cᵢ. A set uses 0 or 1. Its mask must already include the relevant guards. A bag can instead use the number of matching live observations.

- C(i₁,…,iₙ) = ∏ cᵢ(iᵢ). Distributing finite sums gives COUNT = ∏ Σ cᵢ. For sets this is a product of popcounts. If a late axis is empty the exact answer is zero. In a bounded implementation test emptiness before multiplying or permit an intermediate overflow refusal.
- With X₁ = X₂ substitute once and sum c₁(i)c₂(i). For sets this is popcount(M₁ AND M₂). For two references to the very same observation require ordinal equality where the query specifies it. A self-join on value alone permits different observations.
- For R(a,b) and S(b,y) let u and v be guarded per-b degrees. SUM u(b)v(b) counts joined occurrences. OR of shared support tests existence. Popcount of shared support counts distinct b. Eliminating b is safe for these folds. Returning b or reconstructing proofs requires retained witnesses or replay. Joins can create a joint factor on surviving neighbors.
- A diagonal and an anti-diagonal have identical unary projections. Multiplying their projections creates two false cells in each case. Keep a joint relation, a proven predicate or an exact decomposition. Overlapping rectangles add under bag union. Boolean union requires deduplication before cardinality.
- For separable K, summing Aᵢⱼ Bₖₗ xⱼ yₗ over j,l gives (Ax)ᵢ(By)ₖ. This works over Boolean OR/AND or natural-number addition/multiplication. A sum of r operators applied to s terms yields at most rs terms. Repetition can generate rᵗ terms from one input without simplification. Term count is an implementation cost, not a proof of minimum rank.
- In the block experiment i mod r = j mod r, the r residue classes give disjoint rectangles. Choosing one representative per class extracts an r-dimensional identity submatrix, proving real rank r before external masks. At r=512 equality substitution itself is cheaper in principle than expanding 512 terms. Rank alone misses this simplification.

## Measurements

Linux x86-64, AMD EPYC 9V74, single logical CPU 1. Compare only like terminals within a harness. Timings are wall nanoseconds on one machine. No PMU counters, hardware traffic, energy or deployment throughput inferred.

### A–C. Cartesian, substitution and joint factors

At 256 × 256 full support, A allocated 1,572,864 B for 65,536 fixed six-u32 lab tuples and took 423,823 ns to materialize and dispose. This representation deliberately uses the same slot width at every arity. Reading an already built vector length took about 0.55 ns. B counted from 64 mask bytes in 3.96 ns with no allocation. A scan for equal coordinates took 36,375 ns versus 2.96 ns by intersection. Tiny batched values include loop overhead. A prepared cardinality is preferable if the entire query repeats. See [cost.csv](cost.csv) for empty, singleton, sparse, full, 2–6 axes and the 400,000-row enumeration cap.

| 512 × 512 predicate terms | Term fold ns | Packed joint fold ns |
|---:|---:|---:|
| 1 | 3.44 | 633 |
| 128 | 311 | 647 |
| 256 | 606 | 631 |
| 288 | 689 | 634 |
| 512 | 1,214 | 627 |

With fixed left and right masks the warm crossover lies between 256 and 288 tested terms. At 288, building factors took 13,881 ns, expanding them into rows another 26,740 ns. That expansion needs roughly 485 comparable folds to pay for itself at the observed 55 ns saving. Both representations assume known structure. Discovery of a factorization from arbitrary rows was not timed.

[operators.csv](operators.csv) independently compares dense application and explicit term propagation for two 8-element axes. For r=4 and two steps, 16 terms took 196 µs versus 426 µs dense. At three steps, 64 terms took 944 µs versus 659 µs. Dense construction added 1.75 ms once. At r=8 and three steps the 512-term calculation took 6.86 ms versus 606 µs. Python integer semantics are exact. These timings characterize this expansion algorithm, with no recompression.

### D–F. Multiplicity and routing

For each Y, generate f destinations (17Y+k) mod n, each repeated d times. Hot mode h=1 concentrates all sources on the first f destinations. Bind reliable Y by stride s and request X below q. Every exact arm checks the same vector against enumeration. D_cap3 checks min(3,count) separately. Saturation preserves an at-least-three question for nonnegative contributions and destroys exact counts. Fixture counts fit u32. Production must check widths including group sums.

| ns, all 256 outputs | f=8, d=2, s=4 | f=256, d=1, s=1 |
|---|---:|---:|
| D full scatter | 6,676 | 106,550 |
| D cap at three | 6,684 | 106,740 |
| D visit only reliable Y runs | 662 | 21,372 |
| E route and pack | 12,946 | 530,323 |
| E prepacked scalar logic | 1,412 | 2,977 |
| E prepacked compiler-vectorizable logic | 536 | 1,089 |
| E prepacked VPTERNLOGQ aligned | 485 | 978 |
| E same, shifted 8 B | 898 | 1,869 |
| E decode to integers | 812 | 919 |
| E full portable pipeline | 15,769 | 544,313 |

E gives every (Y, repeat) a separate destination bitmap. The fixture guarantees distinct destinations within one layer. Arbitrary duplicate streams would require assigning collision-free layers or first grouping counts. For aligned words the low bit is XOR (0x96), the high bit majority (0xe8), because the number of set inputs is 0,1,2 or 3. Route carry to the next weight and zero-pad half adders. The padded pitch is eight words per 512 destinations. Both source and scratch shift together in the alignment experiment. Logic includes schedule traversal. Decode is a separate measurement. Summing medians only estimates combined cost.

The sparse run baseline exploits known contiguous Y runs and arithmetic spacing. Even prepared aligned logic plus decode loses there. Dense pre-existing planes show promise, but building them per query loses badly. The dense fixture also has a known constant fan-out to every X, so a symbolic shortcut could do better still. Do not infer a production SIMD win from this case.

F builds sparse reverse adjacency with observation ordinals. With n=256, f=16, d=2, s=4 and q=1 it visited 32 entries in 56 ns versus 1,207 ns for Y runs. Index construction cost 81,482 ns, about 71 comparable selective queries to amortize if the index persists. At q=16 it won 843 to 1,216 ns. At q=32 it lost 1,674 to 1,179 ns. Use existing adjacency first.

[recursion.csv](recursion.csv) measures six-step walks on 4,096 edges. The backward pass deduplicates (depth,vertex) demand. The forward evaluation adds every matching parallel edge. One goal took 17.8 µs against 3.51 ms scanning all edges, almost tied with 18.5 µs forward sparse propagation. At 16 goals forward won 19.5 to 58.8 µs. Construction of reverse and forward indices cost 453 and 706 µs respectively, including edge reversal for the latter. Demand direction matters. Two self-loops can double walk counts at every step while Boolean reachability stabilizes. Use a depth bound or a defined fixed-point semantics. No unbounded bag closure is admitted here.

### G. Current Lance-graph

[Native example](../../../quack-mult-lab/examples/kronecker02.rs) and [native.csv](native.csv). The example uses actual DR maps, Cube and PairPlane. The all-X guard uses the existing quack-mult-lab builder with Quack lowering, Mask-RISC and borrowed lanes. The X=0 Cube join binds observes to 0 and joins reliable on Y. A backward PairPlane row intersects reliable for distinct witnesses. It cannot count repeated observations. The same f=8, d=2, s=4 data generator drives D–F. Source Y is unique in reliable. If reliable itself is a bag, decide explicitly between semijoin membership and multiplying by its degree.

| Domain | Tiles | X=0 bag / distinct Y | All X prepare + execute ns | Cube join_size ns | Pair fold ns |
|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 4 / 2 | 100,320 | 8,103 | 80 |
| 256 | 1 | 4 / 2 | 1,466,302 | 24,287 | 130 |
| 257 | 2 | 4 / 2 | 1,690,147 | 30,305 | 191 |
| 513 | 3 | 6 / 3 | 5,980,679 | 52,268 | 250 |

These columns have different outputs and setup. They are diagnostic debug timings. Cube and PairPlane are already constructed. The example verifies every all-X output, Cube support and the X=0 count. The six-axis count in the opening is a separate checked product in the example, not a native Kronecker opcode. Native checks also refuse foreign and stale frames, repeated digit order and 256⁹ addresses. The 38 existing integration tests include absence, present zero, NULL under K3 and TORQUE refusals. The oracle checks 120 dense operator trials, 250 random graph differentials, duplicate demand, ordinal paths, redistribution and cycles. The C++ harness checks count overflow separately from address width.

### Measurement boundaries and reproduction

Run `CPU=1 bash reproduce.sh` from this directory on Linux, choosing an allowed CPU or omitting CPU. Requires Bash, git, curl, tar, gzip, GNU sed, g++ (tested 14.2), Python 3.10+ (tested 3.12.16), Rust 1.100.1, and access to source archives and locked crates. K02_ARCHIVES may contain lance-graph.tgz, ndarray.tgz and OGAR.tgz with Git archive commit IDs as pinned in the script. It prints a fresh temporary directory and leaves outputs there. The reproduction run used local pinned archives and repeated the same 256–288 crossover. Manifests in the temporary copies redirect git dependencies to the pinned siblings. Rust implementation sources are unchanged. The isolated debug runner copies integration tests and the example, excluding crate unit tests and the rest of the workspace.

- C++ uses 21 calibrated batches, compiler barriers, steady_clock and native optimization. cost.csv includes p10, median, p90, and units per microsecond. A–C fold units are logical candidates, builder units are tuples, axis positions or matrix cells. D/F count visited observations. E logic counts padded 64-bit adders and decode counts outputs. Virtual candidates per microsecond do not measure physical tuple throughput. Example at 256², A built 155 tuples/µs while B represented the same domain in one 64-byte read. VP arms require AVX-512F. GCC disables auto-vectorization for the scalar control.
- Allocation counts and extra peak live bytes cover tracked C++ vector requests above the input baseline, excluding allocator metadata. Timed constructors include disposal. C++ peak process RSS was 14,040 KiB. Sparse D_live_runs needed 1,024 B of output, E_full peaked at 28,128 B extra. Prepared E logic allocates nothing during the timed run but requires existing scratch and planes.
- body_payload_B is a partial logical byte ledger. A counts tuple writes or equality fields, B mask reads, C terms three words per term-word, joint a left mask plus selected row/right streams. D/F count edge or ordinal/key fields, E pack/full count source only, logic three input and two output words, decode unique useful plane bytes. Zero for schedule means no source payload. These omit metadata, repeated cache accesses, write allocation and some sinks. No physical bytes or per-phase native/Python allocations were measured.
- Python uses 21 wall samples per point, fixed seed and arbitrary integers. Native uses 31 debug samples, black-boxed results and drops outside timing. No cross-language speed ratios. Input generation, factor discovery, general unstructured duplicate routing and historical index maintenance are outside these measurements.

## Integration recommendation — proposed only

Keep the existing lane law unchanged. At admission a symbolic binding could borrow a source identity, frame and map basis, key/value lane references or an admitted unary law, presence, validity, variable-to-axis assignments and any joint relation with its observation weights. Preserve Silver's shared observation index across decomposed tables and Golden's property identity within the SoA. Require a proven correspondence before combining positions. Check current bindings against their source and method, and historical bindings against their pinned snapshot. Reject mismatched bases, invalid permutations and overflow before execution.

For supported(X) from observes(Y,X) and reliable(Y), bind reliable Y first when its runs are selective. For a small bound X start from existing reverse adjacency. Apply live and K3 guards to observation ordinals before projection. Use OR for existence, SUM for observation counts and unique (Y,X) membership for distinct evidence. Retrieve matching edge ordinals only for a witness request. Repeated derivations can share the same observation. Retain the derivation path when provenance requires it.

Push equalities and terminal sums through independent factors first. Track surviving joint scope, term count, demand and reuse. Switch to a packed joint, sparse adjacency or grouped sink when cheaper. Never allocate a Cartesian table just because a mixed-radix address exists. The next production candidate to measure is a borrowed reliable-Y membership test inside the guarded grouping path against today's IN expansion, with frame refusal and duplicate preservation. The data do not justify adding a count plane, a new law or a general Magic Sets executor.
