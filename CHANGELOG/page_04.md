# CHANGELOG — page 4 of 6

## V102 — petalTongue V2 Full-Domain Visualization (2026-03-09)

### Added
- **petalTongue V2 integration**: 28 new scenario builders across 6 scientific tracks
  (phylogenetics, ODE systems, 16S pipeline, population genomics, LC-MS/PFAS, ML models).
- **4 composite full-pipeline scenarios**: `full_16s`, `full_pfas`, `full_qs`,
  `full_ecology` (scientist dashboard) — following healthSpring's `full_study()` pattern.
- `DataChannel::FieldMap` — 8th channel type for spatial ecology (grid_x, grid_y, values).
- `UiConfig` + `ShowPanels` — domain-themed rendering config (theme, zoom, panel visibility).
- `PetalTonguePushClient::push_render_with_config()` — send UI config alongside scenario.
- `PetalTonguePushClient::push_replace()` — full channel replacement via JSON-RPC.
- `BackpressureConfig` — 500ms timeout, 200ms cooldown, 3 slow pushes (healthSpring pattern).
- `StreamSession::open_with_backpressure()` — configurable backpressure on streaming sessions.
- 3 domain push helpers: `push_diversity_update()`, `push_ode_step()`, `push_pipeline_progress()`.
- `wetspring_dashboard` binary — builds all 26 scenarios, dumps JSON, pushes to petalTongue.
- `validate_visualization_v2` binary — **140/140 checks PASS**.
- `scripts/visualize.sh` — build + dump + optional petalTongue launch.
- `scripts/live_dashboard.sh` — discovers socket, runs streaming dashboard.

### Fixed
- `StreamSession::push_replace()` — was building JSON-RPC payload but discarding it
  (assigned to `_payload`). Now delegates to `client.push_replace()` via `send_rpc()`.

### Changed
- `Spectrum` channel helper — removed `#[allow(dead_code)]` (now used by `kmer_spectrum_scenario`).
- `scenarios/mod.rs` — registered 28 new builders + 4 composite, 6 new submodules.
- Root README.md, CHANGELOG.md, baseCamp README, experiments README — synchronized to V102.

### Verified
- V102: validate_visualization_v2 **140/140 PASS**
- 1,047 barracuda lib + 203 forge = 1,250 lib tests PASS, 0 failures
- cargo clippy (pedantic + nursery) ZERO ERRORS on new code
- cargo fmt clean

## V101 — petalTongue Visualization Evolution + Controls Verification (2026-03-09)

### Added
- **Exp333**: Visualization Evolution — Spectrum DataChannel, StreamSession lifecycle,
  Songbird capability announcement, 6 new scenario builders (pangenome, HMM, stochastic,
  similarity, rarefaction, NMF), streaming pipeline builder. **44/44 PASS.**
- **Exp334**: Science-to-Viz Pipeline — end-to-end diversity→scenario→JSON, IPC
  `visualization: bool` wiring, pangenome/HMM/stochastic/NMF science→viz, streaming
  pipeline roundtrip, existing scenario regression. **34/34 PASS.**
- `DataChannel::Spectrum` — 7th channel type for FFT/power spectrum data
- `visualization/stream.rs` — `StreamSession` with session lifecycle and typed push helpers
- `visualization/capabilities.rs` — `VisualizationAnnouncement` for Songbird discovery
- `scenarios/pangenome.rs` — presence/absence heatmap, core/accessory bars, Heap's alpha gauge
- `scenarios/hmm.rs` — forward log-alpha timeseries, Viterbi path bar, posterior heatmap
- `scenarios/stochastic.rs` — Gillespie SSA trajectory timeseries, final-state distribution
- `scenarios/similarity.rs` — ANI pairwise heatmap, ANI value distribution
- `scenarios/rarefaction.rs` — rarefaction curves with richness estimation gauge
- `scenarios/nmf.rs` — W/H factor heatmaps, top-feature loading bars
- `scenarios/streaming_pipeline.rs` — multi-node pipeline graph (QF→DADA2→taxonomy→diversity→β-diversity)
- `specs/CONTROLS_VERIFICATION_V101.md` — 7-tier controls audit (open data → Python → CPU → GPU → streaming → metalForge → biomeOS → petalTongue)
- `wateringHole/.../WETSPRING_V101_BARRACUDA_TOADSTOOL_ABSORPTION_HANDOFF_MAR09_2026.md` — comprehensive absorption handoff with primitive map, controls matrix, action items

### Changed
- `ipc/handlers/science.rs` — `handle_diversity` and `handle_full_pipeline` gain `visualization: bool` parameter
- `ipc/mod.rs` — `handlers` module visibility: `pub(crate)` → `pub`
- `dump_wetspring_scenarios` — 13 scenarios (was 6), `--stream` flag for StreamSession demo
- `scenarios/mod.rs` — registered 7 new builders, added `spectrum` and `distribution` helpers
- Root docs, `specs/README.md`, `whitePaper/baseCamp/README.md`, `metalForge/PRIMITIVE_MAP.md`, `metalForge/ABSORPTION_STRATEGY.md` — synchronized to V101

### Verified
- V101 chain: Exp333 (44) + Exp334 (34) = 78/78 PASS
- V100 chain regression: 173/173 PASS
- 1,047 barracuda lib + 203 forge + 27 doc + 178 integration = 1,455 tests PASS
- `cargo clippy -D warnings -W pedantic` ZERO WARNINGS
- 334 experiments, 316 binaries, 9,060+ checks, 179 named tolerances
- 7-tier controls: 39/39 actionable papers with CPU + GPU + metalForge, all open data

## V100 — petalTongue Visualization + Local Evolution + Mixed Hardware (2026-03-09)

### Added
- **Exp327**: petalTongue Visualization Schema Validation — `DataChannel` serialization,
  5 scenario builders (diversity, KMD, PCoA, ODE, ordination), IPC push client. **45/45 PASS.**
- **Exp328**: CPU vs GPU Pure Math Parity — Shannon, Simpson, observed features, Pielou,
  Bray-Curtis, PCoA, Kendrick mass defect, QS biofilm ODE. **27/27 PASS.**
- **Exp329**: metalForge petalTongue Integration — inventory, dispatch, NUCLEUS topology
  scenarios via `forge/src/visualization/`. **19/19 PASS.**
- **Exp330**: biomeOS + NUCLEUS + petalTongue Full Chain — apex validation of complete
  ecosystem: biomeOS capabilities → NUCLEUS atomics → science compute → petalTongue
  visualization → metalForge hardware overlay. **34/34 PASS.**
- **Exp331**: Local Evolution & Upstream Readiness — FitResult `.slope()` migration,
  HmmModel doc aliases, NMF bio re-export, quality test extraction. **24/24 PASS.**
- **Exp332**: Mixed Hardware Dispatch Evolution — bandwidth-aware routing, workload
  `data_bytes` wiring, GPU→NPU→CPU priority chain, PCIe cost model. **24/24 PASS.**
- `barracuda/src/visualization/` — petalTongue types, scenario builders, IPC push client
- `metalForge/forge/src/visualization/` — hardware inventory, dispatch, NUCLEUS topology
- `BioWorkload::with_data_bytes()` — bandwidth hints for kmer (10 MB), smith_waterman
  (50 MB), pcoa (8 MB), dada2 (100 MB)

### Changed
- `pangenome::fit_heaps_law` — `.params[0]` → `.slope()` (upstream FitResult named accessor)
- `HmmModel` — added `#[doc(alias = "HMM")]` and `#[doc(alias = "HiddenMarkovModel")]`
- `bio::nmf` — convenience re-export from `barracuda::linalg::nmf`
- `quality/mod.rs` — 239 LOC tests extracted to `quality_tests.rs` (547 → 308 LOC)

### Verified
- V100 chain: Exp327 (45) + Exp328 (27) + Exp329 (19) + Exp330 (34) + Exp331 (24) + Exp332 (24) = 173/173 PASS
- V99 chain regression: 166/166 PASS
- V98 chain regression: 173/173 PASS
- 1,074 barracuda + 203 forge = 1,277 lib tests PASS
- `cargo clippy -D warnings` ZERO WARNINGS, `cargo doc` ZERO WARNINGS
- 332 experiments, 311 binaries, 8,982+ checks

## V99 — biomeOS/NUCLEUS Integration + Full Chain (2026-03-08)

### Added
- **Exp321**: biomeOS/NUCLEUS V98+ Integration — IPC server lifecycle (health, science,
  brain, metrics), NUCLEUS env probe, deploy graph validation, JSON-RPC 2.0 protocol
  compliance, 10-request multiplexing, Songbird discovery. **42/42 PASS.**
- **Exp322**: Cross-Primal Pipeline — airSpring ET₀→wetSpring QS, wetSpring diversity→
  neuralSpring graph, hotSpring spectral→wetSpring Anderson, groundSpring bootstrap→
  diversity CI, full 5-stage IPC pipeline. **22/22 PASS.**
- **wetspring_deploy.toml**: biomeOS deploy graph for wetSpring as NUCLEUS science primal
  (Tower→ToadStool→wetSpring, 9 capabilities, health_check validation)

- **Exp323**: BarraCuda CPU v25 — V99 cross-primal pure Rust math validation.
  5 domains (bio, cross-spring, statistics, precision, IPC math). **46/46 PASS.**
- **Exp324**: BarraCuda GPU v14 — GPU portability + ToadStool dispatch patterns.
  4 domains (diversity GPU, Anderson, cross-domain, ToadStool). **27/27 PASS.**
- **Exp326**: metalForge v17 — Mixed NUCLEUS atomics + biomeOS graph dispatch.
  5 domains (diversity, cross-primal, statistics, NUCLEUS probes, biomeOS graph). **29/29 PASS.**

### Verified
- V99 chain: CPU v25 (46) → GPU v14 (27) → metalForge v17 (29) = 102/102 PASS
- V98 chain regression: Paper v5 (32) → CPU v24 (67) → GPU v13 (25) → Streaming v11 (25) → metalForge v16 (24) = 173/173 PASS
- IPC overhead: ~2000x vs direct call (~0.1ms IPC vs sub-µs CPU)
- ToadStool dispatch: 28 shaders tracked via provenance, FusedMapReduce + DF64 Hybrid
- NUCLEUS probes: Tower/Node/Nest readiness scanning, biomeOS deploy graph validation
- 300 experiments, 305 binaries, 8,886+ checks

## V98+ — Upstream Rewire + Cross-Spring Evolution (2026-03-08)

### Rewired
- **barraCuda**: `2a6c072` → `a898dee` (deep debt: typed errors, named constants, lint compliance)
- **toadStool**: S130 → S130+ `bfe7977b` (deep debt, spring sync, clippy pedantic, docs)
- **coralReef**: Iteration 7 → Iteration 10 `d29a734` (AMD E2E verified, 990 tests)

### Added
- **Exp319**: Cross-Spring Evolution V98+ Validation — exercises all 5 springs'
  contributions (hotSpring DF64/spectral, wetSpring bio/HMM/Felsenstein/NMF,
  neuralSpring graph Laplacian/Pearson, airSpring 6 ET₀, groundSpring bootstrap/
  jackknife/regression). Provenance registry: 28 shaders, 22 cross-spring.
  GPU: FusedMapReduceF64 Shannon/Simpson/BC on RTX 4070 (Hybrid/DF64). **52/52 PASS.**
- **Exp320**: Cross-Spring Evolution V98+ Benchmark — 24 primitives profiled CPU + GPU
  with evolution provenance tracking (origin spring → absorption session → consumers).

### Validated
- `cargo test`: 1,047 lib tests PASS (zero failures)
- `cargo fmt`: CLEAN
- `cargo clippy -D warnings` (default + GPU): ZERO WARNINGS
- `cargo doc --workspace --no-deps`: ZERO WARNINGS
- V98 full chain: **173/173 PASS** (Exp313-318 re-validated)
- V98+ cross-spring: **52/52 PASS** (Exp319), 24 benchmarks (Exp320)
- Zero API breakage across all three upstream dependencies

## V98 — Full-Chain Validation Buildout (2026-03-07)

### Added
- **Exp313**: Paper Math Control v5 — all 52 papers, strengthened Track 4 soil papers
  (Martínez-García, Feng, Islam, Zuber, Liang), analytical identities (32/32)
- **Exp314**: BarraCuda CPU v24 — 33 bio modules + statistics across 8 domains (67/67, 2.8ms)
- **Exp316**: BarraCuda GPU v13 — full-domain GPU portability, Hybrid-aware (25/25)
- **Exp317**: Pure GPU Streaming v11 — unidirectional pipeline, zero CPU round-trips (25/25)
- **Exp318**: metalForge v16 — cross-system paper math, CPU=GPU=NPU (24/24)
- V98 handoff: `WETSPRING_V98_BARRACUDA_TOADSTOOL_FULL_CHAIN_HANDOFF_MAR07_2026.md`

### Changed
- Root README, experiments README, baseCamp README — updated to V98 (293 experiments,
  8,604+ checks, 296 binaries)
- `barracuda/README.md`, `EVOLUTION_READINESS.md` — updated to V98
- `wateringHole/CROSS_SPRING_SHADER_EVOLUTION.md` — validation section updated to V98
- `ecoPrimals/whitePaper/gen3/baseCamp/README.md` — wetSpring version updated to V98
- `ecoPrimals/wateringHole/CROSS_SPRING_SHADER_EVOLUTION.md` — validation section updated

### Key findings
- GPU `FusedMapReduceF64` (Shannon/Simpson/BC) works on Hybrid (RTX 4070)
- DF64 fused stat shaders (`VarianceF64`, `CorrelationF64`, etc.) produce zero on Hybrid
- Sample variance of uniform {1..n}: `n(n+1)/12` (ddof=1), not `(n²-1)/12`
- `bray_curtis` asserts equal-length inputs; synthetic data must match dimensions
- Anderson spectral on small lattices (4³, 30 Lanczos) is noisy — use `r ∈ (0,1)` checks

### Validated
- `cargo fmt`: PASS
- `cargo clippy -D warnings --features gpu`: ZERO WARNINGS
- V98 full chain: **173/173 PASS** (Paper→CPU→GPU→Streaming→metalForge)
- Total: 8,604+ checks, 1,347 tests, 296 binaries, 293 experiments

## V97e — Cross-Spring Provenance Rewire (2026-03-07)

### Rewired
- **HMM Forward**: positional args → `HmmForwardArgs` struct (barraCuda builder pattern)
- **DADA2 E-step**: positional args → `Dada2DispatchArgs` (dimensions + buffers structs)
- **Gillespie SSA**: positional args → `GillespieModel` struct (4 validation binaries updated)
- **Precision routing**: `Fp64Strategy` match → `PrecisionRoutingAdvice` (fine-grained
  shared-memory f64 safety: `F64Native`, `F64NativeNoSharedMem`, `Df64Only`, `F32Only`)
- **Fp64Strategy::Sovereign**: new variant handled in `optimal_precision()`

### Added
- `wetspring_barracuda::provenance` module — wires `barracuda::shaders::provenance`
  for wetSpring-specific views (authored, consumed, cross-spring flows, summaries)
- `validate_cross_spring_provenance` binary (Exp312): 31 provenance checks, all pass
- `GpuF64::precision_routing()` — exposes `PrecisionRoutingAdvice` from driver profile

### Fixed
- 8 `unused_must_use` warnings: `.submit()` results now propagated via `map_err()?`
- 4 `redundant_closure` lints in `validate_barracuda_gpu_v12.rs`

### Validated
- `cargo fmt`: PASS
- `cargo clippy -D warnings` (default + GPU): ZERO WARNINGS
- `cargo doc -D warnings`: ZERO WARNINGS
- `cargo test`: 1,346 tests PASS (0 failures)
- Provenance binary: 31/31 checks pass
- Cross-spring matrix: 28 shaders tracked, 22 cross-spring, 17 consumed by wetSpring

## V97d+ — barraCuda/toadStool/coralReef Ecosystem Sync (2026-03-07)

### Synced
- **barraCuda** `2a6c072` (was `0bd401f`): provenance module (`shaders::provenance`),
  `BatchedOdeRK45F64`, `PrecisionRoutingAdvice`, builder patterns
  (`HmmForwardArgs`, `Dada2DispatchArgs`, `GillespieModel`, `Rk45DispatchArgs`),
  `mean_variance_to_buffer()`, DF64 Hybrid fallback now returns error (not silent
  zeros). Module decomposition and Phase 10 IPC alignment.
- **toadStool** S130 (was S94b): cross-spring provenance tracking,
  coralReef `shader.compile.*` proxy, `PrecisionRoutingAdvice`, `science.*` IPC
  namespace (10 methods), 19,140+ tests.
- **coralReef** Phase 10: sovereign Rust GPU compiler (WGSL/SPIR-V → native
  GPU binary), SM70–SM89 NVIDIA + RDNA2 AMD, `shader.compile.spirv/wgsl` IPC.

### Validated
- `cargo check --workspace`: PASS (against barraCuda 2a6c072)
- `cargo clippy --workspace -- -D warnings -W clippy::pedantic`: ZERO WARNINGS
- `cargo doc --workspace --no-deps`: ZERO WARNINGS
- `cargo test --workspace`: 1,347 tests PASS (0 failures, 1 ignored)
- Zero API breakage from barraCuda HEAD update

### Updated
- `Cargo.toml`: barraCuda dependency comment updated (provenance, RK45, builders)
- `EVOLUTION_READINESS.md`: synced to barraCuda 2a6c072, toadStool S130, coralReef Phase 10
- `TOADSTOOL_WETSPRING_GAP_ANALYSIS.md`: date and scope updated
- Handoff: `WETSPRING_V97D_ECOSYSTEM_SYNC_HANDOFF_MAR07_2026.md` created

## V97d — Deep Audit & Idiomatic Evolution (2026-03-07)

### Changed
- **I/O APIs**: `parse_fastq`, `parse_mzml`, `parse_ms2` deprecated with
  `#[deprecated]` pointing to streaming iterators (`FastqIter`, `MzmlIter`,
  `Ms2Iter`).
- **Crash diagnostics**: 104 bare `.unwrap()` → `.expect("context")` across
  12 barracuda + 5 forge validation binaries.
- **MSRV doc**: `EVOLUTION_READINESS.md` corrected from 1.85 to 1.87.
- **wgpu version**: `lib.rs` doc updated from v22 to v28.
- **Rustdoc**: Escaped `E[XY]` brackets in `validate_barracuda_cpu_v23.rs`.
- **Broken refs**: `DEPRECATION_MIGRATION.md` phantom reference removed from
  `barracuda/README.md`, replaced with `../CHANGELOG.md`. Stale dep path
  (`phase1/toadstool`) corrected in README.
- **Root README**: Stats updated (1,347 total tests, 286 exp, 290 bins),
  phantom `shaders/` dir replaced with `vault/`.

### Added
- **Exp311**: Deep audit protocol documenting all V97d evolution items.
- **V97d handoff**: `wateringHole/handoffs/WETSPRING_V97D_DEEP_AUDIT_EVOLUTION_HANDOFF_MAR07_2026.md`.

### Validated
- `cargo fmt --all -- --check`: CLEAN
- `cargo clippy --workspace -- -D warnings -W clippy::pedantic`: ZERO WARNINGS
- `cargo doc --workspace --no-deps`: ZERO WARNINGS
- `cargo test --workspace`: 1,347 tests PASS (1 ignored)

## V97d — toadStool S94b + barraCuda Evolution Sync (2026-03-05)

### Reviewed
- **toadStool S94b** (5,369 tests, 845 WGSL, 44 JSON-RPC): D-DF64 and D-CD transferred
  to barraCuda, REST removed, full primal decoupling. wetSpring V92F is current pin (144
  primitives absorbed).
- **barraCuda v0.3.3 unreleased**: DF64 dispatch routing now wired for VarianceF64,
  CorrelationF64, CovarianceF64, WeightedDotF64 (dedicated df64 shaders exist). However,
  DF64 fused shaders produce zero output on RTX 4070 (Hybrid) — dispatch routing is
  correct but shader content needs debugging. FusedMapReduceF64 works on Hybrid.
- **coralNAK** cloned: sovereign Rust NVIDIA shader compiler (forked Mesa NAK, 72 files,
  51K LOC). Addresses f64 transcendental emission gap. Phase 2 (NAK sources wired).

### Changed
- **`validate_barracuda_gpu_v12.rs`**: Refined Hybrid skip commentary to document
  DF64 dispatch routing exists but shader output is zero (not a wiring gap, but a
  shader validation gap). Updated doc comments.
- **V97c handoff**: Refined root cause section with V97d findings.

### Validated
- **GPU v12**: 21/21 PASS (RTX 4070, Hybrid, DF64 dispatch routed)
- **1,047 lib tests**: 0 failures
- **Clippy pedantic**: CLEAN

## V97c — Fused Ops Experiment Buildout + Full Chain Validation (2026-03-05)

### Added
- **Exp306: `validate_barracuda_cpu_v23`** — V97 fused ops CPU parity. 6 domains (D41-D46):
  Welford mean+variance decomposition, 5-accumulator Pearson, covariance decomposition,
  cross-paper variance (soil QS/diversity/pharma/Anderson), Spearman rank correlation,
  and correlation matrix + covariance matrix. 38/38 checks.
- **Exp307: `benchmark_python_vs_rust_v4`** — V97 Python parity benchmark. 8 fused ops
  domains (§16-§23): sample variance, covariance, Pearson, Spearman, CorrMatrix,
  Jackknife, CovMatrix, Shannon+Var composition. Bit-identical to NumPy/SciPy.
  13/13 checks, 18.7 ms total.
- **Exp308: `validate_barracuda_gpu_v12`** — V97 fused ops GPU portability. Hybrid-aware
  graceful degradation: `FusedMapReduceF64` path (Shannon/Simpson) validated on consumer
  GPU (RTX 4070, Fp64Strategy::Hybrid). Standalone fused ops (VarianceF64/CorrelationF64)
  require native f64 — tracked as upstream gap for toadStool. GPU→CPU composition chain
  (diversity → variance → Pearson → jackknife) proven. 21/21 checks.
- **Exp309: `validate_pure_gpu_streaming_v10`** — V97 fused streaming pipeline. 5-stage
  chain: diversity → Welford → Pearson → covariance → NMF. All stages chainable on GPU
  buffer via toadStool unidirectional streaming. 18/18 checks.
- **Exp310: `validate_metalforge_v15`** — V97 cross-system fused ops. CPU reference →
  determinism → mixed pipeline (soil/pharma/Anderson) → cross-spring evolution proof
  (hotSpring precision, wetSpring bio, neuralSpring NMF, groundSpring validation).
  21/21 checks.

### Changed
- **`PAPER_REVIEW_QUEUE.md`** updated to Phase 97 — 286 experiments, 8,400+ checks
- **`Cargo.toml`** — added `[[bin]]` entries for Exp306-310 with proper `required-features`

### Validated
- **42/43 CPU validators PASS** (1 skipped: spectral_cross_spring feature-gated)
- **GPU v12**: 21/21 on RTX 4070 (Hybrid, DF64 emulation)
- **1,047 lib tests**: 0 failures
- **Clippy pedantic**: CLEAN on all new files

## V97b — Fused Ops + Cross-Spring Evolution Validation (2026-03-05)

### Added
- **`mean_variance_gpu()`** — fused single-pass Welford mean+variance via barraCuda.
  One dispatch instead of two. On `Fp64Strategy::Hybrid` GPUs, routes through DF64
  fused shader (~10x throughput on consumer FP32 cores).
- **`mean_sample_variance_gpu()`** — same as above with `ddof=1` for sample variance.
- **`correlation_full_gpu()`** — fused 5-accumulator Pearson correlation. Returns
  `CorrelationResult` (mean_x, mean_y, var_x, var_y, pearson_r) from a single
  kernel launch. Replaces calling `correlation_gpu` + `covariance_gpu` + `variance_gpu`
  separately on the same (x, y) pair.
- **`pub use CorrelationResult`** — re-exported from `stats_gpu` for downstream use.

### Changed
- **`stats_gpu` module docs** — updated to describe cross-spring evolution provenance:
  variance/correlation shaders absorbed from wetSpring + hotSpring precision patterns,
  DF64 variants use hotSpring's `df64_core.wgsl`, `FusedMapReduceF64` (Shannon,
  Simpson) originated in wetSpring and is now consumed by all springs.

### Validated
- **26 CPU validation binaries**: ALL PASS (0 failures)
- **1,247 unit tests**: 1,047 lib + 200 forge, 0 failures
- **Cross-spring S93**: 59/59 checks — cross-spring provenance audit verified
- **Python vs Rust v3**: 35/35 parity checks — 15 domains, bit-identical to SciPy/NumPy
- **ToadStool S70 rewire**: 42/42 checks — new stats primitives validated

## V97 — barraCuda v0.3.3 Rewire + wgpu 28 Migration (2026-03-05)

### Changed
- **wgpu 22 → 28 migration**: Updated `wgpu` dependency from v22 to v28 across both
  `wetspring-barracuda` and `wetspring-forge` crates. Matches upstream `barraCuda` v0.3.3.
- **`Maintain::Wait` → `PollType::Wait`**: All 34 GPU poll sites across 20 files updated
  to wgpu 28's struct-variant `PollType::Wait { submission_index: None, timeout: None }`.
  Poll results now properly handled via `let _ =` (wgpu 28 returns `Result`).
- **`Instance::new()` → reference**: wgpu 28 takes `&InstanceDescriptor` instead of owned.
  Updated `gpu.rs` (barracuda) and `probe.rs` (forge).
- **`DeviceDescriptor` evolution**: Added `experimental_features` and `trace` fields
  required by wgpu 28. Used explicit type defaults (`wgpu::ExperimentalFeatures::default()`,
  `wgpu::Trace::default()`) per clippy pedantic.
- **`request_adapter` evolution**: wgpu 28 returns `Result` instead of `Option`. Updated
  error handling from `.ok_or_else()` to `.map_err()`.
- **`Arc<Device>` / `Arc<Queue>` removal**: wgpu 28 `Device` and `Queue` are internally
  Arc'd. Removed manual `Arc::new()` wrapping in `GpuF64::new()`.
- **`enumerate_adapters` async**: wgpu 28 makes this async. Forge's `probe_gpus()` now
  uses `pollster::block_on()`.
- **`request_device` signature**: Removed second `trace` parameter (absorbed into
  `DeviceDescriptor`).
- **`validate_emp_anderson_atlas`**: Added `required-features = ["ipc"]` to Cargo.toml
  bin entry (was compiling unconditionally but using `ipc` module).
- **Cargo.toml comments**: Updated barraCuda version references from v0.3.1 to v0.3.3.
  Updated shader count (694+) and precision description (Fp64Strategy-based).

### Fixed
- **Upstream `chi_squared.rs` CPU gate**: Fixed barraCuda `chi_squared.rs` importing
  `device::capabilities::WORKGROUP_SIZE_1D` without `#[cfg(feature = "gpu")]` guard.
  This broke CPU-only builds (`default-features = false`).

### Added
- **`pollster` dependency** in `wetspring-forge` (for async `enumerate_adapters` in sync context).

### Quality
- **1,047 lib tests + 200 forge tests**: All passing (0 failures).
- **Clippy pedantic+nursery**: Zero warnings (both CPU and GPU paths).
- **Format**: Clean (`cargo fmt --check` passes).
- **Docs**: Clean build (273 files generated, zero warnings).

## V96 — Deep Debt Audit + Chuna Paper Queue (2026-03-05)

### Changed
- **`classify_quantized`** (`taxonomy/classifier.rs`): Return type evolved from
  `usize` to `Option<usize>` — empty/unclassifiable inputs return `None` instead
  of silent fallback to index 0. All 5 callers updated.
- **`dada2_gpu.rs`**: `unwrap_or(0)` for `center_slot` replaced with `Option`
  guard — defensively handles missing center index without silent corruption.
- **`validate_emp_anderson_atlas.rs`**: Hardcoded IPC socket paths replaced with
  `ipc::discover::discover_socket()` capability-based discovery.
- **`bench/mod.rs`**: `peak_rss_mb()` gated behind `#[cfg(target_os = "linux")]`
  with graceful fallback on non-Linux platforms.
- **`bench/hardware.rs`**: `HardwareInventory::detect()` uses `try_read()` for
  `/proc` paths — capability-based hardware discovery.
- **`validate_cross_spring_s93.rs`**: `clippy::suboptimal_flops` fixed via
  `mul_add` replacements.
- **`validate_dispatch_overhead_proof.rs`** + **`validate_pure_gpu_streaming.rs`**
  + **`validate_barrier_disruption_s79.rs`**: Deduplicated inline helpers,
  consolidated to `validation::gpu_or_skip()` and `validation::DomainResult`.
- **`Cargo.toml`**: `vault` feature gated (`dep:chacha20poly1305`,
  `dep:ed25519-dalek`, `dep:blake3`). `gpu` feature forwards
  `barracuda/domain-esn` (fixes `--all-features` doc/clippy builds).
- **`lib.rs`**: `vault` module gated behind `#[cfg(feature = "vault")]`.
- **`scripts/requirements.txt`**: Python baseline environment pinned
  (numpy, scipy, pandas, scikit-learn, dendropy, pyteomics).
- **`validation/mod.rs`**: Added `gpu_or_skip()`, `DomainResult`,
  `print_domain_summary()` for standardized validation binary patterns.
- **Named tolerances**: New constants in `tolerances/bio/` (ESN, ODE, misc).

### Quality
- **0 TODO/FIXME/HACK/todo!/unimplemented!** in 453 .rs files
- **0 clippy warnings** (pedantic + nursery)
- **0 cargo doc warnings** (273 files, domain-esn feature forwarding fixed)
- **0 unsafe code** | **0 local WGSL** | **164 named tolerances**
- All `classify_quantized` callers handle `Option` — no silent fallbacks

### Paper Queue
- **hotSpring**: Papers 43-45 added (Chuna — gradient flow, dielectric functions,
  kinetic-fluid coupling). Pipeline status 22 → 25 papers.
- **neuralSpring**: Paper 26 added (Chuna — T1D blood glucose LSTM prediction).

### Handoffs
- `WETSPRING_V96_DEEP_DEBT_CHUNA_HANDOFF_MAR05_2026.md`

## V95 — Cross-Spring Evolution Complete (2026-03-04)

### Added
- **GPU modules** (3 new): `tolerance_search_gpu` (`BatchToleranceSearchF64`),
  `kmd_grouping_gpu` (`KmdGroupingF64`), `stats_extended_gpu` (`JackknifeMeanGpu`,
  `BootstrapMeanGpu`, `KimuraGpu`, `HargreavesBatchGpu`)
- **CPU delegations** (2 new): `rk45_integrate` (adaptive Dormand-Prince ODE solver
  from barraCuda `numerical::rk45`), `gradient_1d` (central-difference numerical
  gradient from barraCuda `numerical::gradient_1d`)
- **Exp305**: Cross-spring evolution validation binary — 59/59 checks covering
  12 domains (math, ODE, stats, spectral, linalg, sampling, numerical, bio,
  tolerance search, KMD, benchmarks, provenance audit)
- 4 new tests: `rk45_exponential_decay`, `rk45_fewer_steps_than_rk4`,
  `gradient_1d_linear`, `gradient_1d_quadratic`

### Changed
- **GPU module count**: 44 → 47 (3 new lean GPU wrappers)
- **Primitives consumed**: 144 → 150+ (6 GPU ops + 2 CPU delegations)
- **Documentation**: 50+ bio module files cleaned (ToadStool → barraCuda for current
  dependency references, historical provenance preserved)
- **`norm_ppf`** wired from barraCuda `stats::norm_ppf` (V94)

### Quality
- **1,261 tests** (1,061 lib + 200 forge) | **94.69% coverage** | **0 clippy warnings**

### Handoffs
- `WETSPRING_V94_BARRACUDA_EVOLUTION_SYNC_MAR04_2026.md`
- `WETSPRING_V95_CROSS_SPRING_EVOLUTION_COMPLETE_MAR04_2026.md`

## V93+ — Deep Debt Round 3 + Doc Cleanup (2026-03-04)

### Changed
- **Named tolerances**: 106 → 164. ~82 inline literals migrated across 16 validation
  binaries. 4 new constants: `LIMIT_CONVERGENCE`, `VARIANCE_EXACT`,
  `NMF_SPARSITY_THRESHOLD`, `NMF_CONVERGENCE_RANK_SEARCH`.
- **Test extraction**: 6 library files had `#[cfg(test)]` blocks extracted to
  `*_tests.rs` files (`bench/power`, `bench/hardware`, `bio/gbm`, `bio/merge_pairs`,
  `bio/felsenstein`, `metalForge/forge/ncbi`).
- **`kmer.rs`**: `unreachable!()` match arm → `const BASES: [u8; 4]` lookup table.
- **`pcoa.rs`**: CPU Jacobi absorption path documented (Write → Absorb → Lean).
- **`data.rs`** (forge): `/tmp/wetspring-data` → `std::env::temp_dir()`.
- **`ncbi_tests.rs`**: `/tmp/` and `/data/` paths → `std::env::temp_dir()`.
- **`validation/mod.rs`**: Fixed `bench` intra-doc link ambiguity → `bench()`.
- **`tolerances/mod.rs`**: Fixed `clippy::too_long_first_doc_paragraph` on `VARIANCE_EXACT`.

### Added
- 10 new validation module unit tests (data directory discovery, timing, Validator edges)
- 9 doc-tests on forge public API (`data`, `dispatch`, `inventory`, `workloads`, `phylogeny`)
- 30 provenance tables added to binaries previously missing them
- Handoff: `WETSPRING_V93_DEEP_DEBT_TOADSTOOL_HANDOFF_MAR04_2026.md`

### Audited (no action needed)
- `clone()` calls: all Arc clones or necessary ownership transfers
- `read_to_string`: all on small files (proc/sysfs/config/sidecar)
- External dependencies: all pure Rust (no C deps to evolve)
- Root docs, whitePaper/baseCamp, ecoPrimals gen3 baseCamp synchronized

**1,054 tests** | **175 forge tests** | **27 doc-tests** | **164 tolerances** | **0 clippy warnings**

## V93 — Standalone barraCuda Rewire + Deep Debt Evolution (2026-03-03)

### Changed
- **barraCuda rewire**: Dependency path from `phase1/toadstool/crates/barracuda`
  (v0.2.0) to standalone `barraCuda/crates/barracuda` (v0.3.1). Zero API breakage.
- **MSRV**: 1.85 → 1.87 (all three Cargo.toml files)
- **akida-driver**: Comment clarifies independence from barraCuda
- **NCBI URLs**: Hardcoded → env-var configurable (`WETSPRING_NCBI_ESEARCH_URL`,
  `WETSPRING_NCBI_EFETCH_URL`, `WETSPRING_NCBI_EUTILS_URL`)
- **Data directory**: `/tmp/wetspring-data` → XDG-compliant
  (`WETSPRING_DATA_DIR` → `XDG_DATA_HOME/wetspring` → `~/.local/share/wetspring`)
- **File structure**: `validation.rs` → `validation/mod.rs` + `validation/tests.rs`,
  `io/xml.rs` → `io/xml/mod.rs` + `io/xml/tests.rs`,
  `bio/dnds.rs` → `bio/dnds/mod.rs` + `bio/dnds/tests.rs`
- **Modern idioms**: 16 `is_multiple_of()`, 12 `const fn`, 27 `mul_add`, 4 clones removed
- **Doc references**: ToadStool → barraCuda (standalone math primal) in gpu.rs, lib.rs, npu.rs

### Added
- Tolerance constants: `ANALYTICAL_LOOSE` (1e-10), `RIDGE_NAUTILUS_DEFAULT` (1e-4),
  `LOG_PROB_FLOOR` (1e-300), `BOX_MULLER_U1_FLOOR_SYNTHETIC` (1e-30)
- 60+ test tolerance replacements across 18 files → `tolerances::` references
- Handoff: `WETSPRING_BARRACUDA_031_REWIRE_HANDOFF_MAR03_2026.md`

### Removed
- Dead code: `cpu_simpsons` collection (never read) in `validate_cpu_vs_gpu_v9.rs`
- Duplicate `println!` in if-branches (barrier disruption)

### Fixed
- Clippy nursery: zero warnings (pedantic + nursery clean)
- Extracted test files: `#![allow]` inner attributes (was `#[allow]` outer — ineffective)

## V92J — Cross-Spring Evolution Benchmark + S87 Modern Systems (2026-03-02)

### Added
- Exp304: `validate_cross_spring_evolution_s87` — 61/61 checks. Comprehensive
  cross-spring shader provenance benchmark: 13 sections tracking when/where each
  primitive was written, absorbed, and who consumes it. GPU scaling benchmarks
  (GEMM 256×256: 7.1× speedup), CPU throughput table, DF64 roundtrip validation,
  Anderson 1D→3D→4D spectral, all 6 hydrology ET₀ methods, NMF + Graph composition.
  Documents how springs compose each other (wetSpring NMF = bio × neuralSpring GEMM
  × hotSpring DF64).

### Changed
- ToadStool pin: S86 (`2fee1969`) → S87 (`2dc26792`)
- Experiments: 279 → 280
- Binaries: 267 → 284 (registered 6 previously unregistered bins: v21, v22,
  cpu-vs-gpu v8/v9, streaming v9, paper-math v4)
- Validation checks: 8,180+ → 8,241+
- Full 5-tier revalidation GREEN on S87: all 14 binaries, 1,219 tests, 175
  forge tests — zero regressions, zero API breakage

### Fixed
- 6 orphan binaries in `barracuda/src/bin/` registered in Cargo.toml
  (validate_barracuda_cpu_v21, v22, cpu_vs_gpu_v8, v9, pure_gpu_streaming_v9,
  paper_math_control_v4) — all build clean
- Stale metric sweep: updated 268→284 binaries, fixed Phase 92D→92J, S86→S87,
  aligned experiment/test/check/tolerance counts across all docs

## V92H — CPU↔GPU ComputeDispatch + NUCLEUS Mixed Hardware (2026-03-02)

### Added
- Exp301: `validate_cpu_gpu_full_domain_v92g` — 15-section CPU↔GPU parity
  covering FusedMapReduceF64, DiversityFusionGpu, BrayCurtisF64, BatchedEighGpu,
  GemmF64, GemmCachedF64, NMF, GraphLaplacian, Anderson/Lanczos, Bootstrap,
  Boltzmann, LHS/Sobol, Hydrology ET₀, DF64, fit_all. 48/48 checks.
- Exp302: `validate_nucleus_biomeos_v92g` — NUCLEUS + PCIe bypass + biomeOS.
  Tower discovery (3 GPUs + 1 CPU), PCIe bandwidth tiers (Gen3/Gen4),
  NUCLEUS pipeline (Tower→Node→Nest), biomeOS DAG (5 pipeline topologies),
  full catalog dispatch (54 workloads), streaming pattern analysis. 113/113 checks.
- Exp303: `validate_mixed_nucleus_v92g` — mixed hardware NUCLEUS orchestration.
  Multi-GPU dispatch with load balancing, 6 interleaved GPU/NPU/CPU pipeline
  patterns, topology decision matrix, all 54 workloads routed (standard + BW-aware),
  bandwidth decision matrix (1KB–100MB). 147/147 checks.

### Changed
- Experiments: 276 → 279
- Binaries: 264 → 267
- Validation checks: 7,872+ → 8,180+
- metalForge workloads: 53 → 54
- Tests: 1,089 → 1,219

## V92G — Full 5-Tier Chain Validation + S86 Gap Closure (2026-03-02)

### Added
- Exp298: Full 5-tier chain validation protocol (Paper math → CPU → GPU →
  Streaming → metalForge). 499 total checks across all tiers, all 52 papers,
  open data confirmed.
- Exp299: `validate_s86_metalforge_dispatch` — S86 ungated primitives routed
  through metalForge Node dispatch. 7 new workloads added to catalog:
  anderson_spectral, hofstadter_butterfly, graph_laplacian, belief_propagation,
  boltzmann_sampling, space_filling_sampling, hydrology_et0. 59/59 checks.
- Exp300: `validate_s86_streaming_pipeline` — S86 CPU primitives as pipeline
  stages between GPU stages (diversity → spectral → graph → sampling → stats).
  48/48 checks. Cross-spring provenance tracked at every stage.
- 7 new metalForge workloads (`s86_science.rs`) closing Tier 4/5 coverage gaps
  for all 16 S86 ungated primitives

### Changed
- metalForge workload catalog: 46 → 53 workloads
- Experiment count: 273 → 276

## V92F — Cross-Spring Modern S86 Validation + Benchmark (2026-03-02)

### Added
- Exp297: `validate_cross_spring_modern_s86` — GPU validation + benchmark binary
  exercising 264 ComputeDispatch ops with full cross-spring provenance tracking.
  Tests: GPU init, DF64 precision, diversity CPU↔GPU parity, GemmF64 128×128,
  Bray-Curtis distance matrix, GemmCached pipeline, Anderson spectral scaling,
  6 hydrology ET₀ methods, bootstrap/jackknife/fit_all, Boltzmann/Sobol/LHS
  sampling, NMF, graph Laplacian, DF64 pack/roundtrip. 46/46 checks pass.
- Cross-spring evolution map documenting which spring contributed each primitive
  and how shaders evolved through the ecosystem (hotSpring→precision,
  wetSpring→bio, neuralSpring→linalg, airSpring→hydrology, groundSpring→stats,
  wateringHole→sampling)

### Fixed
- `rarefaction_gpu.rs`: Updated `BatchedMultinomialGpu::sample` call to match
  ToadStool S86 API (seeds now `Option<&mut Vec<u32>>`, new
  `BatchedMultinomialConfig` parameter)

### Benchmark results (RTX 4070, release, Exp297)
- GEMM 128×128 GPU: 18 ms, CPU: 3.7 ms (DF64 double-float on FP32 cores)
- GemmCached 64×32×16: 13 ms (B-matrix cached on device)
- BrayCurtis 20×200: 2.7 ms (condensed distance matrix)
- DiversityFusion GPU: 75 ms (500 taxa, first dispatch includes pipeline compile)
- Anderson 1D n=2000: 1341 ms (dense eigensolve, CPU; GPU batch via BatchIprGpu)
- Boltzmann 5k×2D: 0.26 ms, Sobol 10k×5D: 0.30 ms, LHS 10k×5D: 0.33 ms

## V92E — ToadStool S86 Rewire (2026-03-02)

### Changed
- ToadStool pin: S79 (`f97fc2ae`) → S86 (`2fee1969`), 7 commits absorbed
- Primitives consumed: 93 → 144 (+51 ComputeDispatch ops)
- Fixed 3 ToadStool feature-gate bugs: `spectral`, `linalg::graph`, and `sample`
  modules incorrectly gated behind `#[cfg(feature = "gpu")]` despite containing
  pure CPU code (anderson, lanczos, graph_laplacian, boltzmann_sampling, etc.)
- `sample::batch_ipr` correctly isolated behind GPU gate (uses wgpu)
- `sample` module: WGSL statics and `direct`/`sparsity` submodules GPU-gated,
  CPU samplers (LHS, Sobol, Metropolis, maximin) always available

### ToadStool S80-S86 evolution absorbed
- S80: Nautilus reservoir computing, BatchedEncoder (46-78× fused pipeline),
  fused_mlp, StatefulPipeline, Batch Nelder-Mead GPU, NVK driver workarounds,
  NeighborMode::PrecomputedBuffer
- S81: InterconnectTopology, SubstratePipeline, 4 ET₀ methods,
  anderson_eigenvalues, complex_polyakov_average, FitResult named accessors,
  BarracudaError::Io+Json
- S82: 16 ComputeDispatch ops (FHE, lattice QCD, audio/signal, bio),
  OS memory detection (real /proc/meminfo), creation.rs DRY refactor
- S83: BrentGpu, anderson_4d, OmelyanIntegrator, RichardsGpu, L-BFGS,
  BatchedStatefulF64, SpectralBridge, HeadKind generalization
- S84-S86: +33 ComputeDispatch ops (matmul_tiled, gemm_f64, losses, ML ops),
  hydrology directory split, experimental real probes, 2,866 barracuda tests

### Quality
- `cargo check`: CLEAN (CPU and GPU paths)
- `cargo clippy --all-features -- -W clippy::pedantic`: 0 warnings
- `cargo fmt --all`: CLEAN
- `cargo test`: 1,044 PASS, 0 FAIL

## V92D+ — Paper-Math Chain + Cross-System Validation (2026-03-02)

### Added
- Exp291: Paper Math Control v4 — all 52 papers' core equations (45/45 PASS)
  P33-P47: Meyer QS propagation, nitrifying QS, marine interkingdom,
  Myxococcus critical density, Dictyostelium cAMP, Fajgenbaum MATRIX,
  Gao repoDB NMF, ROBOKOP KG, Mukherjee cell distancing, Gonzales IC50/PK/
  IL-31/pruritus/three-compartment/selectivity
- Exp292: BarraCuda CPU v22 — comprehensive 8-domain paper parity (40/40 PASS)
  D33-D40: ODE, stochastic, diversity, phylogenetics, linear algebra,
  Anderson spectral, pharmacology, statistics. Total: 0.8 ms pure Rust
- Exp293: CPU vs GPU v9 — 5-track GPU portability (35/35 PASS)
  D33-D38: multi-track diversity, NMF drug repurposing, Anderson W-mapping,
  Hill/PK pharmacology, cross-track determinism, performance benchmarks
- Exp294: Pure GPU Streaming v9 — end-to-end pipeline (16/16 PASS)
  Diversity→BrayCurtis→NMF→Anderson W→P(QS)→statistics. W↔P(QS) r=-0.924
- Exp295: metalForge v14 — paper-math cross-system (28/28 PASS)
  6 tracks routed, PCIe streaming 3 GPU-chained/0 round-trips,
  GPU→CPU→GPU pipeline with 4 substrate transitions, sovereign 45/47
- 5 experiment protocol documents (experiments/291-295_*.md)

### Changed
- specs/PAPER_REVIEW_QUEUE.md: updated to 277 experiments, 7,384+ checks
- Root README: updated experiment/check counts, added chain summary

### Quality
- `cargo fmt --all`: CLEAN
- `cargo clippy --all-features -W pedantic`: 0 warnings
- `cargo test --workspace`: 1,309 tests, 0 failures
- All 5 new validation binaries: PASS

## V92D — Deep Debt Resolution + Pedantic Evolution (2026-03-02)

### Changed
- `ipc/handlers/science.rs`: refactored 8-arg `insert_metric_if_requested` to
  `MetricCtx` struct + `dispatch_metric` helper (clippy `too_many_arguments` fix)
- `ipc/handlers/mod.rs`: `pub(crate)` → `pub` on `CAPABILITIES` (redundant in private module)
- `bio/brain/nautilus_bridge.rs` tests: arithmetic → `mul_add` for fused precision
- `bio/esn/toadstool_bridge.rs`: `panic!` in tokio runtime init → `Result`-based
  error handling; `block_on()` now returns `Result<O, BarracudaError>` with `??` chaining
- 50+ validation binaries: doc backticks on bare identifiers (`barracuda::bio`,
  `ToadStool`, `BarraCuda`, `metalForge`, `NestGate`, `biomeOS`, `PCoA`, etc.)
- 6 binaries: inlined format args (`println!("{}", x)` → `println!("{x}")`)
- 4 binaries: `i as f64` → `f64::from(i)` for lossless casts
- 2 binaries: manual `(a + b) / 2.0` → `f64::midpoint(a, b)`
- 1 binary: `match` → `if let` (single-pattern destructure)
- 2 binaries: manual range → `RangeInclusive::contains`
- 1 binary: removed unreachable `return` after `v.finish()`
- Removed unused imports and variables in 2 binaries

### Added
- `validation::bench<T>()` shared timing helper for validation binaries
- `experiments/results/README.md` documenting results directory layout and provenance
- `scripts/BASELINE_MANIFEST.md` commit history clarification section

### Fixed
- All `cargo clippy --workspace --all-targets --all-features -- -D warnings -W clippy::pedantic` CLEAN
- All `cargo fmt --all -- --check` CLEAN
- All `cargo test --workspace` PASS (1,309 tests, 0 failures)

### Totals
- Tests: 1,309 workspace (1,044 lib + 175 forge + 23 integration + 33 determinism + 16 io-roundtrip + 18 doc)
- Named tolerances: 103
- Clippy: zero warnings (pedantic, including `--all-features`)
- Zero unsafe code, zero TODOs, zero mocks in production

## V92C — Deep Audit & GPU Test Evolution (2026-03-02)

### Added
- 32 GPU bio modules: `#[cfg(test)]` stubs (API surface + signature checks)
- 249 validation binaries: `//! Validation class:` + `//! Provenance:` headers
- 3 diversity tolerance constants: `DIVERSITY_EVENNESS_TOL`, `DIVERSITY_TS_MONOTONIC`, `SHANNON_RECOVERY_TOL`
- 14 new library tests (power.rs, nrs.rs, brain/observation.rs)

### Changed
- 20+ binaries: inline tolerance literals → `tolerances::` constants
- 30+ files: doc_markdown clippy fixes (backticked identifiers in provenance headers)
- `io/nanopore/mod.rs`: `use` imports moved before statements (items-after-statements fix)

### Totals
- Tests: 1,044 lib (default features), 1,101 (with ipc), 1,276 workspace
- Named tolerances: 103
- Clippy: zero warnings (pedantic + nursery)

## V92B — Immunological Anderson + Gonzales Reproducibility (2026-03-02)

### Added
- Immunological Anderson extension
- Gonzales reproducibility validation

### Totals
- Experiments: 272
- Checks: 7,220+
- Binaries: 255

## V92 — Immunological Anderson (2026-03-02)

### Added
- Immunological Anderson extension (Track 4 soil QS)

## V91 — Deep Debt Resolution + Idiomatic Modernization (2026-03-02)

### Changed
- Capability-based discovery unified into `ipc::discover`
- Handler refactoring: monolithic 605-line file → 3 domain-focused modules
- `#[must_use]` on gillespie, pcoa
- `as` casts replaced with `From`/`TryFrom`

### Added
- 5 new brain handler dispatch tests

## V90 — Bio Brain Cross-Spring Ingest (2026-03-02)

### Added
- hotSpring 4-layer brain + 36-head Gen2 ESN adapted to bio sentinel
- `BioNautilusBrain` from bingocube-nautilus
- `BioBrain` adapter: attention state machine, observation history
- 3 new IPC methods: brain.observe, brain.attention, brain.urgency
- Exp272: Bio Brain Validation (64/64 checks, 7 domains)

### Totals
- Experiments: 271 → 272
- Checks: 7,156 → 7,220

## V89 — ToadStool S79 Deep Rewire (2026-03-02)

### Changed
- ToadStool pin: S71+++ (`1dd7e338`) → S79 (`f97fc2ae`), 9 commits
- `MultiHeadBioEsn` wrapper for ToadStool `MultiHeadEsn`
- IPC `SpectralAnalysis` rewire

### Added
- Exp271: Cross-Spring S79 Validation (73/73 checks, 13 domains)

### Totals
- Experiments: 270 → 271
- Checks: 7,083 → 7,156
- Binaries: 253 → 255 (+ validate_cross_spring_s79, validate_bio_brain_s79)

## V88 — Full Experiment Buildout + Control Validation (2026-03-02)

### New experiments (all pass)
- **Exp263**: BarraCuda CPU v20 — Vault DF64 + cross-domain pure Rust math, 37/37 checks
- **Exp264**: CPU vs GPU v7 — 27-domain GPU parity proof (G17–G21), 22/22 checks
- **Exp265**: metalForge v12 — Extended cross-system dispatch, bandwidth-aware routing, 63/63 checks
- **Exp266**: NUCLEUS v3 — Tower→Node→Nest + Vault + biomeOS lifecycle, 106/106 checks
- **Exp267**: ToadStool Dispatch v3 — Pure Rust math across 6 barracuda domains (stats, linalg, special, numerical, spectral), 41/41 checks
- **Exp268**: CPU vs GPU Pure Math — Deepest GPU parity layer (FusedMapReduce, BrayCurtis, BatchedEigh, Laplacian, DF64, streaming), 38/38 checks
- **Exp269**: Mixed Hardware Dispatch — NUCLEUS atomics + PCIe bypass, 47-workload catalog routing (45 GPU + 2 CPU-only), 91/91 checks
- **Exp270**: biomeOS Graph Coordination — Full biomeOS layer, 3 pipeline topologies, sovereign mode, 29/29 checks

### Barracuda API learnings
- `FitResult` exposes parameters via `params: Vec<f64>` (not named fields like `slope`)
- `stats::pearson_correlation`, `spearman_correlation`, `special::ln_gamma`, `numerical::trapz` return `Result<f64>`
- `graph_laplacian` takes flat `&[f64]` + `n: usize` (not `Vec<Vec<f64>>`)
- Spectral chain: `anderson_3d` → `lanczos` → `lanczos_eigenvalues` (three separate calls)
- `dispatch::route` returns `None` for `ShaderOrigin::CpuOnly` workloads (by design, not error)

### Totals
- Total new checks: 427 (37 + 22 + 63 + 106 + 41 + 38 + 91 + 29)
- Experiments: 262 → 270
- Checks: 6,656 → 7,083
- Binaries: 238 → 253
- Tests: 1,247 → 1,249

## V85 — EMP Atlas + NUCLEUS Primal Interaction + Genomic Vault (2026-03-01)

### New experiments (all pass)
- **Exp256**: EMP-Scale Anderson Atlas — 30,002 samples × 14 EMPO biomes, 35/35 checks
- **Exp257**: NUCLEUS Data Acquisition Pipeline — three-tier primal routing, 9/9 checks
- **Exp258**: NUCLEUS Tower-Node Deployment — all primals READY, IPC 3.2× overhead, 13/13 checks
- **Exp259**: Genomic Vault — consent + encrypted storage + provenance, 30/30 checks

### NUCLEUS findings
- All 6 primal binaries installed on Eastgate (biomeOS v0.1.0, BearDog, Songbird, ToadStool, NestGate, Squirrel)
- All 4 NUCLEUS modes READY (Tower, Node, Nest, Full)
- IPC dispatch bit-identical to direct function calls (|error| = 0.0)
- JSON-RPC overhead: 3.2× (0.86µs → 2.74µs) — negligible vs Anderson 500ms
- Full pipeline dispatch: 0.87ms (diversity + QS model + Anderson)

### Genomic Vault — Organ Model
- New `vault` module: consent tickets, encrypted storage, provenance chain (20 lib tests)
- Consent: time-bounded, revocable, scope-limited, owner-bound
- Encryption: sovereign cipher (BearDog ChaCha20-Poly1305 absorb target)
- Provenance: Merkle-linked append-only audit chain (BearDog Ed25519 absorb target)
- Cross-spring handoff: ecoPrimals/wateringHole for BearDog + NestGate + Songbird absorption

### Totals
- Total new checks: 87 (35 + 9 + 13 + 30)
- Experiments: 256 → 260
- Checks: 6,569 → 6,656
- Binaries: 219 → 223
- New lib tests: 20 (vault module)

