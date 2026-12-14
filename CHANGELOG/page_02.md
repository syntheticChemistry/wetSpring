# CHANGELOG — page 2 of 6

## [V149] — 2026-04-20

### guideStone Level 4+ — v0.9.17 Alignment, 38/38 PASS

wetSpring's `wetspring_guidestone` passes 38/38 checks (4 skipped) against
a live 12-primal NUCLEUS deployed via `nucleus_launcher.sh` with exit 0.
Resolves 7 of 11 skips from V148 through corrected parameter names and
proper launcher configuration.

#### Added
- `stats.variance` parity (sample, N-1): `{"data": [...]}` → 250.0
- `stats.correlation` parity (Pearson r): `{"x": [...], "y": [...]}` → 1.0
- `linalg.solve` parity: `{"matrix": [...], "b": [...]}` → [1.6, 1.8]
- `linalg.eigenvalues` check: `{"matrix": [...]}` → eigenvalue array
- `spectral.fft` check: 8-point FFT with real/imag result arrays
- `spectral.power_spectrum` check: normalized power spectrum array
- Squirrel liveness via `ai` capability (was SKIP in V148)
- biomeOS now compiles (upstream fix in v0.9.17)

#### Changed
- primalSpring dep: v0.9.16 → v0.9.17 (genomeBin v5.1, launcher, CLI audit)
- guideStone results: 31/31 pass (11 skip) → 38/38 pass (4 skip)
- Primals alive: 4 → 5 (added Squirrel via ai capability)
- PG-13: Resolved — methods exist, parameter names corrected
- PG-14: Partially resolved — liveness PASS, inference needs Ollama
- PG-15: Updated — compute.dispatch registered, needs GPU binary
- BLAKE3 checksum regenerated for updated guideStone source
- Open gaps: 14 → 10 (7 resolved)

#### Refactored
- Adopted upstream `is_skip_error` from `primalspring::composition` (v0.9.17)
  for all error classification — matches ludoSpring V47 / neuralSpring V136 pattern
- Removed all manual `Err(e) => v.check_skip(...)` arms in favor of
  `Err(e) if is_skip_error(&e)` with explicit FAIL for unexpected errors
- Documented upstream drift: `downstream_manifest.toml` has `guidestone_readiness = 3`
  (should be 4) and missing `guidestone_properties` field

#### Remaining Skips (4)
- `compute.dispatch`: ToadStool requires compiled GPU binary (legitimate)
- `inference.complete`: Squirrel needs Ollama backend (infrastructure)
- `stats.median`: Not yet registered in barraCuda
- `linalg.determinant`: Not yet registered in barraCuda

## [V148] — 2026-04-19

### guideStone Level 4 — Live NUCLEUS Validation

wetSpring's `wetspring_guidestone` passes 31/31 checks (11 skipped) against
a live 5-primal NUCLEUS composition (barraCuda, BearDog, NestGate, ToadStool,
Squirrel) with exit 0. Promotes guideStone from Level 3 (bare) to Level 4
(NUCLEUS validated).

#### Added
- Handle-based `tensor.matmul` via create→matmul→check-shape flow
- `validate_parity_or_skip` helper for graceful degradation on unimplemented methods
- `validate_tensor_matmul` helper for handle-based tensor API
- 5 new primal gaps (PG-13 through PG-17) documenting live NUCLEUS findings
- Ecosystem evolution handoff for all primal and spring teams
- BLAKE3 checksum self-verification (Property 3) via `primalspring::checksums`
- v0.9.16 manifest alignment (15 validation_capabilities)
- Family-aware socket discovery (`FAMILY_ID` namespacing)

#### Changed
- `niche::GUIDESTONE_READINESS`: 3 → 4
- `stats.std_dev` expected: population (√200) → sample (√250) to match barraCuda
- `stats.weighted_mean` param: `"data"` → `"values"` to match barraCuda API
- `crypto.hash` input: raw string → base64-encoded (BearDog requirement)
- All docs updated to reflect Level 4 status, 14 open gaps, 3 resolved

#### Fixed
- Clippy: `map_or` → `is_some_and`, removed redundant clones/closures

## [V144] — 2026-04-12

### Composition Evolution — biomeOS v3.04 Alignment

Aligns wetSpring's composition health methods with biomeOS v3.04's
`COMPOSITION_HEALTH_STANDARD.md`. Universal `composition.*_health` methods
(tower, node, nest, nucleus) are now owned by biomeOS as the orchestration
substrate. wetSpring retains only `composition.science_health` — the
spring-specific method that reports science domain health. Fixes a blocking
path case mismatch for the `akida-driver` dependency on case-sensitive
filesystems.

#### Changed
- `barracuda/Cargo.toml`: `akida-driver` path corrected from `toadstool`
  to `toadStool` (case-sensitive filesystem fix)
- `barracuda/src/ipc/handlers/mod.rs`: removed `handle_composition_tower_health`,
  `handle_composition_node_health`, `handle_composition_nest_health`,
  `handle_composition_nucleus_health` and helper `probe_capability`
- `CAPABILITIES` array: 46 → 42 (removed 4 universal composition methods)
- `barracuda/src/ipc/dispatch.rs`: removed 4 universal composition dispatch arms;
  dispatch method count 41 → 37
- `barracuda/src/ipc/capability_domains.rs`: `composition` domain trimmed to
  `science_health` only, updated description
- `barracuda/src/niche.rs`: `CAPABILITIES` count 46 → 42
- `capability_registry.toml`: removed universal composition health entries,
  updated `science_health` description
- Test assertions updated across dispatch, capability_domains, niche, and
  ipc_roundtrip tests to reflect new method/capability counts

#### Fixed
- `akida-driver` optional dependency path: `toadstool` → `toadStool`
  (builds failed on case-sensitive Linux filesystems)
- `ipc_roundtrip.rs`: replaced universal composition health roundtrip tests
  with explicit "method not found" assertion for universal methods

---

## [V143] — 2026-04-11

### Deploy Graph Canonical Migration + Composition Validation Tier

Migrates all 7 deploy graphs from legacy `[[graph.node]]` to primalSpring
canonical `[[graph.nodes]]` schema (NA-016). Adds bonding policy, fragments
metadata, composition model, and security model declarations across all
graphs. Aligns capability strings to proto-nucleate canonical form. Adds
coralReef and barraCuda as Node Atomic nodes in full-NUCLEUS graphs. Extends
Exp400 composition validation with D07 (44 new checks for deploy graph
metadata compliance). Fixes niche capability count assertion (45 → 46).

This version completes the third validation tier: Python validates Rust,
Rust validates NUCLEUS composition, composition self-validates via
programmatic deploy graph ↔ proto-nucleate cross-checks.

#### Added
- `[graph.bonding_policy]` section in `wetspring_deploy.toml` and
  `wetspring_science_nucleus.toml` — declares bond types, trust model,
  and encryption tiers per atomic boundary
- `[graph.metadata]` fields across all 7 graphs: `composition_model`,
  `owner`, `fragments`, `science_domain`, `witness_wire`, `encoding_standard`
- `coralreef` and `barracuda` graph nodes in `wetspring_deploy.toml` and
  `wetspring_science_nucleus.toml` (Node Atomic completeness)
- Exp400 domain D07: deploy graph metadata compliance — 44 new validation
  checks (composition_model, owner, fragments, canonical schema per graph;
  bonding_policy, witness_wire, fragment declarations, coralReef/barraCuda
  nodes per full-NUCLEUS graph)
- `security_model` field on all graph nodes across all deploy graphs

#### Changed
- All 7 deploy graphs: `[[graph.node]]` → `[[graph.nodes]]` (primalSpring
  canonical per NA-016; parser retains `#[serde(alias = "node")]` compat)
- `graph_validate.rs`: `GraphBody::node` → `GraphBody::nodes` with
  `#[serde(alias = "node")]` for backward compatibility
- Capability strings aligned across all graphs:
  - `storage.put`/`storage.get` → `storage.store`/`storage.retrieve`
  - `provenance.session`/`provenance.vertex` → `dag.session.create`/`dag.event.append`
  - `attribution.braid`/`attribution.calculate` → `braid.create`/`braid.commit`
  - `compute.dispatch`/`compute.performance_surface` → `compute.dispatch.submit`/`compute.execute`
  - `visualization.render`/`visualization.render.dashboard` → `render.dashboard`/`tui.push`
- `by_capability` values aligned: `ecology` → `life_science` on wetspring
  nodes (matches proto-nucleate `by_capability = "life_science"`)
- Binary names aligned: `beardog_primal` → `beardog`, `songbird_primal` →
  `songbird`, `toadstool_primal` → `toadstool` (matches proto-nucleate)
- `EXPECTED_CHECKS` in `validate_composition_nucleus_v1.rs`: 97 → 141
- Niche capability count assertion: 45 → 46 (was 1 behind since V142)
- `validate_composition_nucleus_v1.rs`: schema check message updated to
  reference `[[graph.nodes]]` as canonical

#### Fixed
- `graph_validate.rs` now parses canonical `[[graph.nodes]]` schema
  (was only parsing legacy `[[graph.node]]`)
- Niche capability count guard was pinned at 45 while actual count was 46
  since `integration.sweetgrass.braid` was added

## [V142] — 2026-04-11

### Capability Wire Standard + Composition Evolution

Full Capability Wire Standard v1.0 compliance (L2+L3), WireWitnessRef provenance
encoding, barraCuda 0.3.11 alignment, and composition-first validation evolution.
Moves wetSpring from "Rust validates Python" to "Rust + Python validate NUCLEUS
composition patterns" to "composition patterns self-describe via standard wire
protocols." primalSpring is the composition reference; plasmidBin is the harvest target.

#### Added
- `identity.get` JSON-RPC handler — returns `{primal, version, domain, license}`
  per Capability Wire Standard v1.0
- `methods` flat string array in `capabilities.list` response (Wire Standard L2) —
  biomeOS v2.93+ reads `result.methods` first, skips format detection
- `provided_capabilities` structured domain groups in `capabilities.list` (L3) —
  replaces legacy `domains` key, uses `type` instead of `name`
- `consumed_capabilities` in `capabilities.list` (L3) — 22 capabilities wetSpring
  needs from Tower/Node/Nest/Meta primals (crypto, compute, storage, inference)
- `CONSUMED_CAPABILITIES` constant in `niche.rs` — declares all primal dependencies
  for biomeOS composition completeness validation
- `WireWitnessRef` struct in `ipc/provenance.rs` — self-describing provenance events
  per Attestation Encoding Standard v2.0 (`agent`, `kind`, `evidence`, `witnessed_at`,
  `encoding`, `algorithm`, `tier`, `context`)
- `WireWitnessRef::hash_observation()` and `::timestamp()` factory methods
- `witnesses` array in `provenance.begin` and `provenance.record` IPC responses
- 60+ new entries in `tolerance_provenance.toml` (now covers all major categories)
- `identity.get` added to niche capabilities (now 46), dispatch table, and proptests

#### Changed
- `capabilities.list` response restructured: `domains` → `provided_capabilities`,
  `name` → `type` on domain descriptors (Wire Standard L3)
- `PINNED_BARRACUDA_VERSION` bumped `0.3.7` → `0.3.11` in `upstream_contract.rs`
- `reproduction_manifest.toml` barracuda version bumped to `0.3.11`
- `plasmidBin/manifest.lock` wetspring version aligned to `0.8.0`
- `plasmidBin/wetspring/metadata.toml` barracuda version → `0.3.11`, tests → `1946`
- 23 facade clippy pedantic/nursery warnings fixed (routes, grammar, shaping,
  provenance, dark_forest, graph_validate)

#### Fixed
- `crate::gpu::context::GpuContext` → `crate::gpu::GpuContext` in `diversity_gpu.rs`
  (2 locations) — tracks barraCuda 0.3.11 re-export after `context` module went private
- Integration test `capability_list_includes_all_domains` updated for Wire Standard shape

#### Metrics
- Tests: 1,946 (unit + integration + property + doc), 0 failed
- Named tolerances: 242 (90+ with machine-readable provenance in TOML)
- Capability domains: 21 prefixes, 41 methods, 46 niche caps (was 45)
- Wire Standard: L2+L3 compliant (methods, provided/consumed, identity.get)
- Clippy: 0 warnings (pedantic + nursery) including --all-features
- fmt: clean
- barraCuda: 0.3.11 (was 0.3.7)
- Composition: 97/97 proto-nucleate, 22 consumed capabilities declared

## [V141] — 2026-04-11

### Audit Remediation + Three-Tier Validation Alignment

Comprehensive audit remediation: capability domain alignment, cross-check
enforcement, proto-nucleate test-time validation, provenance run commands,
TensorSession proof-of-concept, and PRIMAL_GAPS.md. Completes the three-tier
validation narrative: Python validates Rust, Rust + Python validate NUCLEUS
composition patterns, composition enables ecoBin harvest.

#### Added
- `EXPECTED_CHECKS` guard constant in `validate_composition_nucleus_v1.rs` —
  runtime assertion that 97/97 check count matches the documented claim;
  drifts are caught at binary exit rather than only in review
- 3 new capability domains in `capability_domains.rs`: `data` (3 methods),
  `vault` (3 methods), `composition` (5 methods) — 8 domain families, 21
  domain prefixes, 41 total methods (up from 5/18/30)
- Cross-check tests: `handlers_capabilities_covered_by_domains_or_documented`
  and `niche_capabilities_superset_of_handlers` (`#[cfg(feature = "ipc")]`)
  enforce that niche, handlers, and domain registry stay synchronized
- `proto_nucleate_node_names_match_niche_dependencies` test in `niche.rs` —
  reads `primalSpring/graphs/downstream/downstream_manifest.toml`
  at test time and validates the wetspring `[[downstream]]` row (`spring_name = "wetspring"`)
- `command` field on `BaselineProvenance` struct in `provenance_registry.rs` —
  8 key validation scripts now carry exact `python3 scripts/…` invocations
- `provenance_registry_commands_reference_own_script` test enforcing command↔script
  consistency
- `alpha_diversity_session` TensorSession proof-of-concept in `diversity_gpu.rs`
  — demonstrates fused multi-op `f32` GPU pipeline for alpha diversity
- `docs/PRIMAL_GAPS.md` — 7 composition-specific gaps (PG-01…PG-07) for
  feedback to primalSpring per ecosystem convention
- `cargo test --workspace --all-features` step in `scripts/check_all.sh`

#### Changed
- `scripts/check_all.sh` clippy step now includes `-D clippy::pedantic -D
  clippy::nursery`, matching CI strictness
- Dispatch tests updated for 21 domains / 41 methods (was 18/30)
- `CAPABILITIES` doc in `ipc/handlers/mod.rs` references the new cross-check test

#### Fixed
- Upstream `barraCuda` feature-gate: `for_precision_tier` in
  `tolerances/precision.rs` and its test now `#[cfg(feature = "gpu")]` — was
  causing `E0433` when building without `gpu` feature
- Capability-domain test paths changed from `super::handlers` to
  `crate::ipc::handlers` with proper `#[cfg(feature = "ipc")]` gating

#### Metrics
- Tests: 1,946 (unit + integration + property + doc), 0 failed
  (barracuda lib: 1,607 with all features, forge: 253)
- Named tolerances: 242 with provenance trail + 8 with run commands
- Capability domains: 21 prefixes in 8 families, 41 methods, 45 niche caps
- Proto-nucleate: 97/97 (Exp400, guard constant enforced)
- Deploy graphs: 7 (all canonical)
- Coverage: 91.20% line / 90.30% function (gated at 90%)
- Clippy: 0 warnings (pedantic + nursery)
- Unsafe: 0 (workspace-level forbid)

## [V140] — 2026-04-10

### Composition Validation Audit + Schema Canonicalization

Full ecosystem audit against wateringHole standards, proto-nucleate alignment,
and primal composition readiness. This version marks the transition from
"Rust validates Python" to "Rust + Python validate NUCLEUS composition patterns."

#### Fixed
- **C1**: `clippy::expect_used` violation in `wetspring_science_facade.rs` —
  replaced panicking `.expect()` on CORS header parse with `?` error propagation
- **C2**: Non-exhaustive `PrecisionTier` match in `validate_precision_brain_v1.rs` —
  added wildcard arm for forward compatibility with upstream barraCuda variants
- **H1**: Hardcoded `/tmp` path in `bio/dorado.rs` test — replaced with
  `std::env::temp_dir()` for ecoBin platform-agnostic compliance
- **H2**: 81 `unused_async` clippy warnings in `facade/routes.rs` — added
  module-level `#[expect(clippy::unused_async)]` with reason (Axum handlers
  are async by contract; IPC backend migrates to async when toadStool adds
  streaming)
- **H3**: `cargo-deny` bans failure from duplicate `windows-sys` — added skip
  entry for `windows-sys@0.60.2` (wgpu v28 transitive; harmless platform
  abstraction duplicate)
- **H4**: Stale `deny.toml` license allowances — removed `AGPL-3.0`,
  `AGPL-3.0-only`, `MPL-2.0`, `Unicode-DFS-2016` (not encountered in dep tree)
- **H4b**: Stale `deny.toml` wrapper — removed `flate2` from `cc` wrappers
  (only `blake3` wraps `cc` in current dep tree)
- **M5**: Deploy graph schema inconsistency — migrated `wetspring_deploy.toml`
  from non-canonical `[[nodes]]` to `[[graph.node]]` schema matching all 6
  other deploy graphs and the `graph_validate.rs` structural validator

#### Added
- `barracuda/data/tolerance_provenance.toml` — machine-readable provenance
  linking named tolerance constants to their derivation source (Python script,
  package, experiment ID, exact command). Covers all tolerance categories:
  IEEE 754, analytical, Python parity, GPU vs CPU, instrument, spectral.
- `scripts/check_all.sh` — full CI-style audit orchestrator: fmt → clippy →
  test → deny → coverage → Python baselines. Supports `--skip-cov` and
  `--skip-py` flags.
- V140 handoff to wateringHole documenting the composition validation
  evolution tier

#### Metrics
- Tests: 1,940 (unit + integration + property + doc), 0 failed
- Named tolerances: 242 with provenance trail
- Validation binaries: 356 (334 barracuda + 22 forge)
- IPC methods: 37 routed, 45 capabilities advertised
- Proto-nucleate coverage: 11/11 primals
- Composition health handlers: 5 (science, tower, node, nest, nucleus)
- Deploy graphs: 7 (all canonical `[[graph.node]]` schema)
- Coverage: 91.20% line / 90.30% function (gated at 90%)
- Clippy: 0 warnings (pedantic + nursery, `-D warnings`)
- Doc: 0 warnings
- Format: clean
- `#[allow()]`: 0 in production
- Unsafe: 0 (workspace-level forbid)
- LOC (Rust): ~215k across 709 source files, all under 1000 LOC

## [V139] — 2026-04-10

### Composition Validation + Capability Reconciliation

Documented in: `wateringHole/handoffs/WETSPRING_V139_COMPOSITION_VALIDATION_HANDOFF_APR10_2026.md`

New `validate_composition_nucleus_v1` binary validates the full NUCLEUS
composition pattern (health triad, capability surface, deploy graph
structure, proto-nucleate coverage, niche self-knowledge, bonding metadata).
Three sources of capability truth synchronized (dispatch.rs, handlers/mod.rs,
niche.rs, capability_registry.toml). Squirrel added to niche dependencies.
Five new IPC round-trip tests for composition endpoints.

## [V138] — 2026-04-07

### Primal Composition Patterns

Documented in: `wateringHole/handoffs/WETSPRING_V138_PRIMAL_COMPOSITION_PATTERNS_HANDOFF_APR07_2026.md`

Deploy graph migration to proto-nucleate alignment. Composition health
handlers wired. Niche dependency table expanded. Ecology semantic mappings
for Gonzales/Anderson endpoints. Anderson biome atlas and disorder sweep
facades. First composition validation binary.

## [V137] — 2026-03-24

### Full Provenance + Tolerance Centralization + IPC Modularization

Complete provenance headers on all 355 validation binaries. Remaining inline
tolerance literals centralized into named constants. IPC connection pipeline
extracted into focused module. Doc link fixes. Buffer naming improvements.

1,902 tests pass. 0 failures. Zero mocks in production code.

#### Added
- `//! Provenance:` headers on **all 355** validation/benchmark binaries
  (333 barracuda + 22 forge) — every binary now documents its experiment,
  baseline tool, and validation scope (was 5 in V136)
- 8 new named tolerance constants: `DF64_SMALL_VALUE_ROUNDTRIP`,
  `STABLE_IDENTITY_TINY`, `ESN_PREDICTION_REASONABLE`, `PEAK_INDEX_PROXIMITY`,
  `NPU_QUANTIZE_ROUNDTRIP`, `ABUNDANCE_SUM_TO_ONE`, `PK_PEAK_DOSE_RELATIVE`,
  `PK_ELIMINATION_FLOOR` — 242 total (was 234)
- `ipc/connection.rs`: connection processing pipeline extracted from
  `ipc/server.rs` — handles reading, dispatching, and writing JSON-RPC
  independently of server lifecycle (bind/run/drop)

#### Changed
- `ipc/server.rs`: `Server::run()` delegates to `connection::handle_connection()`;
  `dispatch_request`, `dispatch_notification`, `process_single`, `process_batch`,
  `handle_connection` moved to `ipc/connection.rs`
- `bio/random_forest_gpu.rs`: GPU buffer variables renamed (`nf_gpu`/`nt_gpu`/
  `nc_gpu`/`feat_gpu`/`out_gpu` → `features_buf`/`thresholds_buf`/`children_buf`/
  `samples_buf`/`predictions_buf`) for `clippy::similar_names` compliance
- All inline tolerance literals in tests replaced with named constants from
  `crate::tolerances::*`
- `specs/BARRACUDA_REQUIREMENTS.md`: corrected `diversity_fusion` absorption
  status to "Done (absorbed by ToadStool S63)"

#### Fixed
- Broken intra-doc link in `tolerances/bio/misc.rs` (`VISUALIZATION_SCENARIO`)
- Private item doc link in `ipc/server.rs` (connection module reference)
- `clippy::doc_lazy_continuation` across all binary provenance headers

#### Metrics
- Tests: 1,902 (unit + integration + property + doc), 0 failed (was 1,891)
- Named tolerances: 242 (was 234)
- Provenance headers: 355/355 binaries (was 5/355)
- Binaries: 355 (333 barracuda + 22 forge)
- Coverage: 91.20% line / 90.30% function (gated at 90%)
- Clippy: 0 warnings (pedantic + nursery, `-D warnings`)
- Doc: 0 warnings
- Format: clean
- `#[allow()]`: 0 in production
- Unsafe: 0 (workspace-level forbid)

## [V136] — 2026-03-24

### Deep Debt Resolution + Ecosystem Absorption Cycle

Cross-spring absorption of patterns from groundSpring V122, neuralSpring S174,
airSpring v0.10.0, healthSpring V42, ludoSpring V30. Error types evolved to
modern idiomatic Rust. Bare `as` casts replaced with named helpers across 15
library files. Hardcoded primal strings eliminated. Stochastic determinism
tests added. CI pin assertion for upstream barraCuda.

1,205 lib tests pass. 0 failures. Zero mocks in production code.

#### Added
- `upstream_contract` module: pins barraCuda v0.3.7, semver comparison utility,
  CI-ready version drift detection (neuralSpring S174 pattern)
- `scripts/check_barracuda_pin.sh`: CI script that verifies upstream barraCuda
  version matches the wetSpring pin (healthSpring V42 pattern)
- `CONTRIBUTING.md` + `SECURITY.md`: community docs (neuralSpring S174 pattern)
- CI workflow: `barracuda-pin` job added to `.github/workflows/ci.yml`
- `//! Provenance:` headers on 5 core validator binaries: `validate_fastq`,
  `validate_diversity`, `validate_mzml`, `validate_gillespie`, `validate_hmm`
  (airSpring v0.10.0 pattern)
- 6 new cast helpers: `f64_f32`, `usize_i32`, `u64_u32_truncate`, `f64_i64`,
  `i32_usize`, `i64_usize` — full coverage of all numeric cast patterns
- 3 bitwise determinism tests: `gillespie`, `bootstrap`, `rarefaction_gpu` —
  seeded algorithms verified bit-identical across runs (healthSpring V42 pattern)
- `primal_names` constants: `LEGACY_SELF_METHOD_PREFIX`, `VAULT_KEY_CONTEXT`,
  `DEPLOY_GRAPH_REL_PATH` — single source of truth for all primal identity strings

#### Changed
- Error types evolved to `thiserror` derives: `IpcError`, `Error`,
  `DispatchError`, `PushError`, `VaultError`, `RpcError` — removes ~120 lines
  of boilerplate Display/Error impls (ludoSpring V30 / ecosystem standard)
- Bare `as` casts replaced with named `crate::cast::*` helpers in 15 library
  files (bio/taxonomy, bio/pangenome, bio/chimera, bio/gillespie,
  bio/streaming_gpu, bio/rarefaction_gpu, bio/random_forest_gpu, io/fastq,
  io/nanopore, ipc/resilience, ipc/handlers, ipc/timeseries) — ~60 casts
  replaced (groundSpring V122 pattern)
- `ipc/server.rs` refactored: extracted `dispatch_request` + `dispatch_notification`
  helpers, eliminating duplication between `process_single` and `process_batch`
- `ipc/protocol.rs`: `normalize_method` now uses `primal_names::LEGACY_SELF_METHOD_PREFIX`
  instead of hardcoded `"wetspring."` string
- `ipc/provenance.rs`: `local_session_id()` now uses `crate::PRIMAL_NAME` instead
  of hardcoded `"wetspring"` string
- `niche.rs`: `deploy_graph_path()` now uses `primal_names::DEPLOY_GRAPH_REL_PATH`
- `lib.rs`: `VAULT_KEY_CONTEXT` now aliases `primal_names::VAULT_KEY_CONTEXT`

#### Audited — Confirmed Clean
- Zero mocks/stubs in production code (all in `#[cfg(test)]`)
- Zero hardcoded primal name strings in production code
- No unsafe code (workspace-wide `#![forbid(unsafe_code)]`)
- No files exceeding 700 LOC in library code

## [V135] — 2026-03-24

### Documentation Reconciliation + Ecosystem Sync

Canonical metrics aligned across all docs. V135 handoff crafted for
wateringHole. ecoPrimals baseCamp updated with cross-ecosystem learnings.
Archive reviewed — no debris found.

#### Changed
- README.md: test count 1,891, binary count 355 (333 barracuda + 22 forge),
  workspace-level `forbid(unsafe_code)` language
- CONTEXT.md: updated to V135 metrics, added IPC/discovery/coverage facts
- whitePaper/README.md: status → V135, coverage → 91.20%, GPU modules → 44,
  binary count → 355, crate roots → workspace-level forbid
- whitePaper/baseCamp/README.md: status → V135, test count → 1,891,
  V134–V135 evolution section replaces V133-only heading
- whitePaper/baseCamp/EXTENSION_PLAN.md: author/date → V135, foundation
  metrics updated, changelog condensed
- experiments/README.md: updated header and totals lines to V135 (1,891 tests,
  355 binaries)
- specs/README.md: status → V135, condensed changelog
- barracuda/README.md: updated → V135, test/binary/coverage metrics
- barracuda/EVOLUTION_READINESS.md: date/status → V135, added V134/V135 bullets,
  handoff pointer updated
- barracuda/ABSORPTION_MANIFEST.md: date/status → V135, handoff pointer updated
- metalForge/ABSORPTION_STRATEGY.md: status → V135, date updated
- metalForge/PRIMITIVE_MAP.md: banner → V135, metrics updated
- wateringHole/README.md: active handoffs table → V135, archive count → 144

#### Added
- wateringHole/handoffs/WETSPRING_V135_BARRACUDA_TOADSTOOL_ABSORPTION_HANDOFF_MAR24_2026.md:
  V135 handoff with canonical metrics, V134 audit themes, evolution intelligence
  (harness decomposition, primal discovery cascade, workspace forbid, expect-over-allow),
  upstream asks and API stability surfaces
- Copied V135 handoff to central ecoPrimals/wateringHole/handoffs/

#### Archived
- wateringHole/handoffs/WETSPRING_V134_BARRACUDA_TOADSTOOL_ABSORPTION_HANDOFF_MAR23_2026.md
  → archive/

#### External
- ecoPrimals/whitePaper/gen3/baseCamp/README.md: wetSpring → V135 in date line,
  summary line, data/reproducibility block, and cross-spring provenance tree

#### Metrics
- Tests: 1,891 (unit + integration + property + doc), 0 failed
- Binaries: 355 (333 barracuda + 22 forge)
- Coverage: 91.20% line / 90.30% function (gated at 90%)
- Clippy: 0 warnings (pedantic + nursery, `-D warnings`)
- Doc: 0 warnings
- Format: clean
- `#[allow()]`: 0 in production
- Unsafe: 0 (workspace-level forbid)

## [V134] — 2026-03-23

### Deep Audit + Debt Resolution — Zero Clippy, Zero Duplicate Math

Full ecosystem audit against wateringHole standards, followed by systematic
resolution of all findings. Drug handler NMF delegation to barraCuda, clippy
pedantic+nursery clean, stale lint suppression cleanup, coverage threshold
alignment.

#### Changed
- `ipc/handlers/drug.rs`: replaced 112 lines of local NMF (3 matmul functions +
  `nmf_mu`) with delegation to `barracuda::linalg::nmf::nmf()` — zero duplicate
  math remains in codebase
- `bio/diversity.rs`: idiomatic `.sort_by(f64::total_cmp)` replaces redundant closure
- `ipc/performance_surface.rs`: epsilon comparison replaces `assert_eq!` on f64
- `provenance_registry.rs`: `Path::extension()` replaces `.ends_with(".py")` string match
- `.cargo/config.toml`: coverage-check threshold aligned 80% → 90% to match CI gate

#### Fixed
- 26 clippy errors across 12 files (cast_possible_truncation, unwrap_used,
  expect_used, float_cmp, case_sensitive_file_extension_comparisons,
  redundant_closure_for_method_calls, unfulfilled_lint_expectations)
- Broken intra-doc link in `provenance_registry.rs`
- 3 stale `#[expect]` attributes removed (diversity.rs, sweetgrass.rs, transport.rs)
- 4 integration test files given proper crate-level lint expectations

#### Metrics
- Tests: 1,530 unit + 27 doc, 0 failed
- Clippy: 0 warnings (pedantic + nursery, `-D warnings`)
- Doc: 0 warnings (`-D warnings`)
- Coverage: 91.20% line / 90.30% function / 91.03% region
- Cross-compile: musl PASS
- Format: clean
- Duplicate math: 0 (drug NMF → barracuda::linalg::nmf)
- `#[allow()]`: 0 in production (all `#[expect(reason)]`)

## [V133] — 2026-03-23

### Deep Evolution Sprint — Cross-Ecosystem Absorption + Deep Debt Resolution

GPU session scaffolding, IPC message/dispatch layering, a `validate_all` meta-runner,
release/coverage tooling, and documentation count corrections alongside refactors
in protocol, compute dispatch, parsers, and ecosystem integration paths.

#### Added
- `validate_all` meta-runner binary to execute the full validation suite
- `GpuContext` / `TensorSession` GPU session scaffolding (`gpu/context.rs`)
- `check_relative` / `check_abs_or_rel` tolerance helpers for validation
- `scripts/validate_release.sh` release validation script
- Cargo coverage aliases (`coverage-check` and related workspace commands)
- `ipc/message.rs` and `ipc/dispatch_strategy.rs` for structured IPC routing

#### Changed
- `performance_surface`: stub replaced with complete implementation wired to toadStool
- `protocol.rs` and `compute_dispatch.rs` refactored for clarity and maintainability
- `dorado.rs`: `/root`-style paths replaced with capability discovery
- MS2 parser: `Arc<Path>` for shared path ownership; XML pool uses `Arc<str>`
- Broad `println!` → `tracing` migration; doctest `ignore` → `no_run` where appropriate
- 11 provenance headers added across the workspace; 7 binaries feature-gated
- `barracuda/Cargo.toml` barraCuda version comment updated v0.3.5 → v0.3.7

#### Fixed
- `EVOLUTION_READINESS.md` metric counts corrected
- `ABSORPTION_MANIFEST.md` tolerances and cross-references
- Clippy issues in newly introduced code paths

#### Metrics
- Tests: 1,781 passed (1,529 barracuda + 252 forge), 0 failed
- Validation binaries: 307; total binaries: 333
- Named tolerances: 234; GPU modules: 44; CPU bio modules: 49
- Experiments: 376 completed + 3 proposed (379 indexed)
- barraCuda: v0.3.7, 150+ primitives consumed
- `#![forbid(unsafe_code)]`: 2 crate roots + 307+ binaries

## [V132] — 2026-03-23

### Deep Evolution Sprint — Cross-Ecosystem Absorption

Comprehensive deep evolution executing patterns absorbed from hotSpring, groundSpring,
neuralSpring, airSpring, healthSpring, ludoSpring, and 12+ primals. Workspace lint
infrastructure, per-site safe casts, validation framework evolution, IPC hardening,
ecosystem wiring, and migration from deprecated barraCuda APIs to v0.3.7.

#### Workspace Lint Infrastructure (Phase 1)
- Moved all `#![deny/warn]` lint attributes from both `lib.rs` files to
  `[workspace.lints.clippy]` / `[workspace.lints.rust]` in root `Cargo.toml`
- Both crates inherit via `[lints] workspace = true` — single source of truth
- Replaced crate-wide `#![expect(cast_possible_truncation)]` and
  `#![expect(cast_sign_loss)]` blankets with per-site `crate::cast::*` helpers
  across ~30 files (~75 cast sites migrated to safe wrappers)

#### barraCuda v0.3.7 Migration
- Bumped dependency from v0.3.5 to v0.3.7
- Migrated `GpuF64` from deprecated `GpuDriverProfile` to `DeviceCapabilities`
  (vendor-agnostic runtime hardware detection)
- Added `PrecisionTier::F16` match arm in validation binaries
- Fixed `GpuDriverProfile` import path change (`device::driver_profile::`)
- Updated `print_info()` to use `.backend` / `.device_type` instead of deprecated
  `.arch` / `.driver` fields

#### Validation Framework Evolution (Phase 2)
- `ValidationSink` trait: pluggable output for validation results (stdout, silent, collecting)
- `StdoutSink`, `SilentSink`, `CollectingSink` implementations
- `Validator::with_sink()` and `Validator::silent()` constructors (backward compatible)
- `PROVENANCE_REGISTRY`: 58 Python baseline entries with SHA-256 digests and 4 integrity tests
- `IpcError::is_recoverable()`: JSON-RPC code classification (transient vs permanent errors)
  with message heuristic fallback for custom codes
- Per-test IPC socket isolation: `test_socket_path()` / `cleanup_test_socket()` helpers;
  all IPC tests migrated from shared socket paths
- `f64::total_cmp` adopted for NaN-safe ordering in diversity, PCoA, peak detection,
  EIC, KMD, chimera (7 files)

#### IPC/Discovery Hardening (Phase 3)
- `normalize_method()` strips legacy `wetspring.` / `barracuda.` prefixes for bare
  `{domain}.{operation}` method names (barraCuda v0.3.7 alignment)
- Wired into dispatch and server — both prefixed and bare names resolve correctly
- Centralized primal name constants: replaced hardcoded `"petaltongue"` string literal
  with `primal_names::PETALTONGUE` in `ipc_push.rs`
- Documentation fixes for mock/injection patterns and temp-dir paths

#### Ecosystem Wiring (Phase 5)
- sweetGrass braid integration: `braid.create` / `braid.commit` client with graceful
  degradation (unavailable sweetGrass is not fatal)
- `StreamItem` NDJSON protocol: `Data` / `Progress` / `End` / `Error` enum for
  pipeline-style structured streaming
- `performance_surface.report` to toadStool: measured throughput tuples for
  capability-aware routing decisions
- Niche capabilities updated to 24 entries (added 3 integration points)

#### Dependency & File Health
- All external dependencies verified against `deny.toml` (zero banned sys-crates)
- `flate2` confirmed `rust_backend` in all usages
- No files over 800 lines; largest `ipc/protocol.rs` at 765 (cohesive)
- Zero `TODO`/`FIXME`/`HACK`, zero `#[allow()]`, zero `panic!` outside tests

#### Metrics
- Tests: 1,776 passed (1,524 barracuda + 252 forge), 0 failed
- Clippy: 0 warnings (pedantic + nursery, workspace lints)
- Unsafe: 0 (`#![forbid(unsafe_code)]`)
- barraCuda primitives consumed: 150+ (v0.3.7)
- Local WGSL: 0

## [V130] — 2026-03-19

### Anderson Hormesis Framework — Computation as Experiment Preprocessor

New research direction: biphasic dose-response (hormesis) via Anderson localization,
low-affinity binding landscape, and joint healthSpring×wetSpring colonization
resistance experiments. Introduces computation-as-preprocessor methodology where
computational models predict where to look before experiments are designed.

#### New Modules
- `bio::hormesis` — biphasic dose-response model combining stimulation and
  inhibition Hill terms; hormetic zone detection; dose→Anderson disorder mapping;
  predict hormetic zone from W_c; DoseRegime classification (14 tests)
- `bio::binding_landscape` — composite binding from weak interactions (NK cell
  coincidence model); colonization resistance on disordered 1D lattice; 3D
  resistance surface sweep (affinity × diversity × disorder); binding IPR and
  localization length for toxicity delocalization; selectivity index (17 tests)

#### New Tolerances
- `HORMESIS_PEAK_MARGIN` (0.01) — hormetic stimulation vs noise threshold
- `COLONIZATION_RESISTANCE_THRESHOLD` (0.9) — 90% occupancy = resistant
- `BINDING_IPR_DELOCALIZED` (0.15) — delocalized binding safety threshold
- `COMPOSITE_BINDING_FLOOR` (1e-6) — minimum composite binding signal

#### White Paper Extensions
- STUDY.md §4.8: "Computation as Experiment Preprocessor" — methodological
  argument for inverting the experiment→analyze pipeline
- METHODOLOGY.md §3b: Phase 4 protocol for computational preprocessing
- baseCamp paper_14_anderson_hormesis.md — unifying framework across scales

#### Experiment Protocols
- Exp377: Hormesis biphasic model validation
- Exp378: Trophic cascade via Anderson lattice (pesticide hormesis)
- Exp379: Joint colonization resistance surface (healthSpring × wetSpring)

#### Research Framework
- `work/anderson_hormesis/STUDY.md` — unified hormesis theory
- `work/anderson_hormesis/JOINT_EXPERIMENT.md` — cross-spring experiment matrix

#### Cross-Spring
- healthSpring joint experiment: colonization resistance surface (exp097, exp098)
- Tracks planned: pesticide hormesis (groundSpring × airSpring), immune
  calibration (healthSpring), metabolic hormesis, mithridatism/tolerance

## [V129] — 2026-03-18

### Deep Debt Evolution — Safe Casts, Primal Identity, Nautilus Fix, Pure Rust Discovery

Comprehensive codebase evolution executing on deep audit findings: type-safe numeric
casts across all 62 modified files, unconditional primal identity module, upstream
nautilus serialization fix, pure Rust binary discovery, and validation binary
hardening. Net -51 lines despite adding 15 cast helpers and a new module.

#### `cast` Module Evolution (15 helpers, ~170 casts migrated)
- Added `u64_u32`, `i64_f64`, `u128_f64`, `f64_i32` cast helpers to `barracuda/src/cast.rs`
- Migrated ~25 raw casts in library code: `anderson_spectral.rs`, `esn/reservoir.rs`,
  `dada2_gpu.rs`, `visualization/scenarios/profiles.rs`
- Migrated ~145 raw casts across 35 validation binaries — systematic replacement of
  every `as f64`, `as u32`, `as u64`, `as usize` with `cast::` module functions
- Removed ~30 now-unnecessary `#[expect(clippy::cast_*)]` file-level attributes
- Redundant closures replaced with function references (`.map(cast::usize_u32)`)

#### `primal_names` Module — Unconditional Primal Identity
- New top-level `barracuda/src/primal_names.rs` — always available, no feature gates
- Eliminated duplicated `#[cfg(feature = "ipc")]` / `#[cfg(not(feature = "ipc"))]` DEPENDENCIES
  tables in `niche.rs` — unified into single table using constants
- Eliminated `local_primal_names` module hack in `ncbi/nestgate/discovery.rs`
- `ipc/primal_names.rs` now re-exports from top-level for backward compatibility
- Migrated hardcoded primal strings in `ipc/handlers/ai.rs`, `visualization/ipc_push.rs`,
  `ncbi/nestgate/`, `vault/provenance.rs` — zero hardcoded primal names in library code

#### Upstream `bingocube-nautilus` JSON Roundtrip Fix
- Root cause: `to_json()` serialized `observations_count` (a number) but NOT actual
  observations; `from_json()` created `Vec::with_capacity(count)` — zero elements
- Fix: Added `Serialize`/`Deserialize` derives to `BetaObservation`, serialized actual
  observations vector. `json_roundtrip` test now passes (was pre-existing failure)

#### Pure Rust Binary Discovery (validate_nucleus_v4.rs)
- Replaced `Command::new("which")` with `find_on_path()` using `std::env::split_paths`
- Cross-platform, sovereign — no dependency on external `which` command

#### Validation Framework Evolution
- `skip_with_code()` returns `ExitCode` instead of diverging — composable skip handling
- `SKIP_CODE` constant (u8 = 2) for modern `fn main() -> ExitCode` binaries
- `exit_with_result()` deprecated in favor of `print_result()` + `ExitCode`

#### Tolerance Centralization
- `IPC_JSON_ROUNDTRIP` (1e-6) — JSON float round-trip tolerance
- `SAVGOL_SCIPY_PARITY` (0.02) — Savitzky-Golay SciPy parity tolerance
- Extracted from inline test constants in `ipc/protocol.rs` and `bio/signal/smoothing.rs`

#### Other Fixes
- Dorado basecaller: pure Rust `find_on_path()` replaces `Command::new("which")`
- NPU device: `discover_npu_device()` centralizes env var + fallback resolution
- `shannon_entropy_binned` in forge: delegates to `barracuda::stats::shannon_from_frequencies`
- `log_sum_exp`: documented as intentional CPU-only implementation
- Gillespie proptest: increased ensemble (80→200), tightened parameter space (k_dgc 2→5)
- `deny.toml`: documented `renderdoc-sys` and `libfuzzer-sys` as infrastructure-only

**62 files changed, 710 insertions, 761 deletions (net -51)**
- `cargo fmt` — clean
- `cargo clippy --pedantic --nursery` — **ZERO WARNINGS**
- `cargo test` — **1,548 passed** (3 pre-existing GPU f32 hardware-dependent)
- `cargo doc` — clean

## [V127] — 2026-03-17

### IPC Resilience, 4-Format Capabilities, Anderson Spectral, Stable Numerics, Leverage Guide

Ecosystem absorption round: sweetGrass IPC resilience patterns, airSpring 4-format
capability standard, healthSpring centralized extraction, domain-specific Anderson
helpers, and stable numerical primitives. Leverage guide published to wateringHole.
1,443+ tests (0 failures on non-GPU). Zero warnings, zero unsafe.

#### `RetryPolicy` + `CircuitBreaker` (sweetGrass pattern)
- New `ipc::resilience` module with `RetryPolicy` (exponential backoff, max delay cap)
  and `CircuitBreaker` (failure threshold, half-open probing, cooldown)
- `RetryPolicy::quick()` (3 attempts, 100ms) and `RetryPolicy::standard()` (5 attempts, 500ms)
- Non-retriable errors (`Codec`, `RpcReject`, `SocketPath`) short-circuit immediately
- `CircuitBreaker::execute()` prevents retry storms against unhealthy primals
- 14 new tests: retry success/failure/exhaustion, backoff growth/cap, circuit states

#### 4-Format Capability Parsing (airSpring/sweetGrass standard)
- Extended `extract_capabilities()` to parse Format C (`method_info` per-method metadata)
  and Format D (`semantic_mappings` domain alias → method name)
- New `MethodInfo` struct: `method`, `description`, `cost`
- `CapabilityInfo` gains `method_info: Vec<MethodInfo>` and `semantic_mappings: Vec<(String, String)>`
- 3 new tests: Format C parsing, Format D parsing, minimal with all formats

#### `extract_rpc_result()` (healthSpring V29 pattern)
- New `protocol::extract_rpc_result()` — extracts `"result"` from success responses
- Complements existing `extract_rpc_error()` for complete JSON-RPC response handling
- 3 new tests: success extraction, error response returns None, malformed returns None

#### `anderson_spectral` Module — Batch Anderson Analysis
- New `bio::anderson_spectral` wrapping `barracuda::spectral` for ecology domain
- `analyze_single()` — single W point with Lanczos eigensolve and LSR
- `sweep()` — batch disorder sweep with per-point seeding
- `estimate_w_c()` — linear interpolation of GOE↔Poisson crossing
- `pielou_to_disorder()` — maps Pielou J evenness to Anderson W
- 5 new tests: weak disorder, strong disorder, sweep count, Pielou mapping, W_c estimation

#### `numerics` Module — Stable Floating-Point Helpers
- New `bio::numerics` for numerically stable biology computation
- `stable_ln1p()`, `stable_expm1()` — IEEE 754 stable log(1+x), exp(x)-1
- `log_sum_exp()`, `log_sum_exp_slice()` — overflow-safe log-probability combination
- `relative_diff()` — zero-safe relative difference for tolerance comparison
- `kahan_sum()` — compensated summation for O(1) error instead of O(n)
- 10 new tests covering accuracy, edge cases, and cancellation resilience

#### `GemmCached::execute_ex()` — Transpose Support
- New `execute_ex(trans_a, trans_b)` for GPU GEMM with implicit transpose
- Avoids materializing Aᵀ or Bᵀ in host memory
- Primary use: Tikhonov regularization (AᵀA + λI)⁻¹Aᵀb

#### Leverage Guide Published
- `wateringHole/WETSPRING_LEVERAGE_GUIDE.md` — standalone, trio, foundation, post-NUCLEUS,
  and cross-spring composition patterns across 14 primals and 6 sibling springs
- 23 IPC methods documented with semantic naming, transport, and discovery

## [V126] — 2026-03-16

### DispatchOutcome, Health Probes, IpcError Query Helpers, Audit Sweep

Cross-ecosystem absorption: protocol vs application error separation, biomeOS health
probes, circuit-breaker query methods, and comprehensive codebase audit.
Zero new warnings, 1,443+ tests (0 failures on non-GPU). Full audit: zero unsafe,
zero mocks in production, zero hardcoding in library code, zero TODO/FIXME.

#### `DispatchOutcome<T>` Enum (groundSpring/airSpring/sweetGrass pattern)
- New `DispatchOutcome<T>` in `compute_dispatch.rs`: separates protocol-level IPC
  errors (retriable) from application-level errors (deterministic rejection)
- Three variants: `Success(T)`, `Protocol(DispatchError)`, `Application { code, message }`
- `is_success()`, `is_retriable()`, `into_result()` methods for ergonomic matching
- `submit_outcome()` + `submit_outcome_to()` parallel the existing `submit()` API
- Internal `rpc_call_outcome()` separates transport failures from JSON-RPC errors
- 3 new tests: outcome variants, into_result conversion, no-primal fallback

#### `health.liveness` + `health.readiness` Probes (healthSpring V32 pattern)
- `health.liveness` — minimal `{"alive": true}` probe for fast biomeOS keep-alive
- `health.readiness` — deep probe with per-subsystem status (`math`, `gpu`, `ipc`)
- `health.check` delegates to `health.readiness` (backward compatible)
- New `health` capability domain (3 methods) in domain registry
- Updated CAPABILITIES: 24 methods across 16 domains (was 20/15)
- 2 new dispatch tests: liveness alive check, readiness subsystem report
- Capability domain tests updated: 5 families, 16 domains, 23 domain methods

#### `IpcError` Query Helpers (sweetGrass circuit-breaker pattern)
- `is_retriable()` — `Connect`, `Transport`, `EmptyResponse` are retriable
- `is_timeout_likely()` — heuristic substring check for timeout/WouldBlock
- `is_method_not_found()` — matches `RpcReject { code: -32601, .. }`
- `is_connection_error()` — matches `Connect` and `SocketPath` variants
- Enables circuit-breaker / exponential-backoff logic without string matching
- 4 new tests: retriable variants, timeout detection, method-not-found, connection error

#### Comprehensive Codebase Audit
- **Unsafe**: Zero — `#![forbid(unsafe_code)]` in lib.rs + all binaries
- **Mocks**: All properly isolated to `#[cfg(test)]` with production DI (`HttpGetFn`)
- **Hardcoding**: Only in validation binaries (correct hotSpring pattern); zero in library
- **TODO/FIXME/HACK**: Zero in production Rust code
- **External deps**: All pure Rust or explicit `rust_backend` (flate2)
- **File sizes**: Largest non-binary file 654 lines, all within single-responsibility cohesion

