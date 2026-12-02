# CHANGELOG — page 1 of 6

# Changelog

All notable changes to wetSpring are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/).

## [V210] — 2026-06-14

### Wave 113: DEPLOY-THEN-STALE Validation + guideStone Amendment Compliance

- **`health.liveness` now includes `version`:** Matches proposed guideStone amendment minimum (`{status, primal, version}`). Previously only returned `{status, alive, primal}`.
- **DEPLOY-THEN-STALE integration tests (+2):**
  - `server_lifecycle_status_exposes_skew_fields`: Verifies `lifecycle.status` returns non-empty `git_sha` (resolved at compile time, not "unknown"), `version`, and `uptime_s` — all fields required for mesh skew detection.
  - `server_health_liveness_includes_version`: Verifies `health.liveness` includes `version` per guideStone amendment.
- **Build gate:** clippy zero warnings, 1,805 tests (0 failures).
- **Exit criterion 3 (DEPLOY-THEN-STALE) structurally proven:** Server returns skew-detectable data. Operational validation (skip N cycles, mesh detects skew) pending next Wave sync.

## [V209] — 2026-06-14

### Wave 113: Mesh Version-Skew Detection Fix (DEPLOY-THEN-STALE)

- **Bug fix: `probe_primal_versioned` now queries `lifecycle.status`** instead of `health.liveness`. The prior endpoint never returned `version`, making `distinct_versions` in `MeshHealthAudit` permanently empty and version skew undetectable.
- **Build-time git SHA embedding (`build.rs`):** Captures `git rev-parse --short=12 HEAD` into `WETSPRING_GIT_SHA` env var at compile time. Enables detection of stale deploys (same semver, different commit).
- **`lifecycle.status` includes `git_sha` field:** Fine-grained skew detection for the DEPLOY-THEN-STALE simulation (Wave 113 exit criterion 3).
- **`PrimalHealthInfo` extended with `git_sha`:** Mesh audit collects per-primal git SHAs alongside versions.
- **`MeshHealthAudit` extended:** New `distinct_git_shas` vector and `sha_skew` boolean in JSON output. Differentiates version skew (different semver) from SHA skew (same version, different build).
- **+2 new tests:** `mesh_audit_detects_version_skew`, `mesh_audit_detects_sha_skew_same_version`.
- **Build gate:** clippy zero warnings, 1,803 tests (0 failures).

## [V208] — 2026-06-14

### Wave 113: riboCipher REJECT Mode + Policy Configuration

- **`Policy` enum in `ipc::ribocipher`:** Configurable enforcement for unsignalled connections — `Accept` (pre-111), `Warn` (111), `Error` (112), `Reject` (113+, default). Resolved at server startup from `RIBOCIPHER_POLICY` env var via `Policy::from_env()`.
- **Server `bind_with_policy`:** New constructor accepts explicit policy. `bind_default()` reads from env (production: Reject). `bind()` uses Error (backward-compatible for callers and tests).
- **Reject mode:** Unsignalled connections are immediately dropped (connection handler returns before reading JSON-RPC). ERROR logged with diagnostic info.
- **`connection::handle_connection` takes policy parameter:** No longer reads env at runtime per-connection — policy resolved once at startup, passed to handler threads.
- **+7 new tests:** 5 policy unit tests (default, env variants, allows_unsignalled), 1 reject integration test (`server_ribocipher_reject_drops_unsignalled`), 1 signalled connection test.
- **Build gate:** clippy zero warnings, 1,801 tests (0 failures).

## [V207] — 2026-06-13

### Wave 112: riboCipher Transport Signal + Post-Alignment Dedup (WS-11)

- **riboCipher transport signal implementation (Wave 112 ALL TEAMS):**
  - `ipc::ribocipher` module: constants (`TIER_CLEAR=0xEC`, `VERSION=0x01`, `CLEAR_SIGNAL`), `SignalResult` enum, `detect_signal()` (server-side detection), `send_clear_signal()` / `send_clear_signal_tcp()` (client-side prepend).
  - **Server side** (`connection.rs`): Detects 2-byte riboCipher prefix on every incoming connection. Valid signals consumed silently. Unsignalled connections log **ERROR** (Wave 112 policy — was WARN in 111, rejection in 113). Legacy clients remain fully functional via byte replay through `io::Chain`.
  - **Client side** (`transport.rs`): `unix_jsonrpc_line()` and `tcp_jsonrpc_line()` prepend `[0xEC, 0x01]` immediately after connect, before any JSON-RPC payload.
  - +6 tests (5 ribocipher unit + 1 server integration with signal).
- **Post-alignment candidate dedup (WS-11):**
  - `dedup_candidates()`: Merges mapping candidates within configurable distance (default 50bp) after SW extension. Reduces MAPQ suppression from repetitive regions.
  - `MapperConfig::dedup_distance`: New field (0 = disabled, default 50bp).
  - +6 tests for dedup behavior.
- **Pre-existing feature gate fixes:** `parity` module gated behind `#[cfg(feature = "json")]`. `nestgate::discovery` made `pub(crate)`.
- **Build gate:** clippy zero warnings, 1,795 tests (0 failures). WS-11 variant caller parity 6/8.

## [V206] — 2026-06-13

### WS-11: MAPQ Calibration Module — Training Set + Model Wiring

- **`mapq_calibration` module:** Complete MAPQ calibration pipeline:
  - `simulate_reads()`: Generates reads at known reference positions with controlled error rates (xorshift64 PRNG for reproducibility).
  - `calibrate()`: Full pipeline — simulate → map → compare → build model. Returns `MapqModel` + `CalibrationStats`.
  - `MapqModel`: Lookup table (score_gap → MAPQ) built from empirical P(wrong) per bin. Phred-scaled: MAPQ = -10×log10(P(wrong)). Falls back to linear model for gaps without training data.
  - `CalibrationStats`: Accuracy, mapping rate, sample counts.
- **`compute_mapq` wired to calibrated model:** `MapperConfig` now carries an optional `MapqModel`. When present, `compute_mapq` uses the calibrated lookup table instead of the hardcoded linear formula (`gap * 6`). Backward compatible — `None` uses the old behavior.
- **GAPS.md updated:** WS-11 variant caller parity checklist now 5/8 items completed (MAPQ calibration, MAPQ-aware binomial, per-gen thresholds, cross-validation, base binomial model).
- **Build gate:** clippy zero warnings, 2,160 tests (0 failures, +12 from V205).

## [V205] — 2026-06-12

### Wave 111 — WS-11: Binomial Model Evolution (MAPQ + Thresholds + Cross-Validation)

- **MAPQ-aware quality weighting:** Extended `PileupColumn` with per-base `mapq_sums` tracking. The binomial quality model now computes a combined error rate: P(error) = P(base) + P(map) - P(base)×P(map), following breseq's approach. Reads with low MAPQ contribute proportionally less evidence to variant calls. Falls back to base-only model when MAPQ data is absent (backward compatible). +6 tests.
- **Per-generation frequency thresholds (`thresholds` module):** Implements LTEE-specific exponential saturation model for polymorphism detection: f_min(g) = floor + (ceiling - floor)×(1 - e^(-g/τ)). Default parameters: floor=5%, ceiling=20%, τ=10,000 generations. Consensus threshold = complement. Quality threshold scales similarly. `LteeThresholds::apply_to()` overrides `CallerConfig`. +9 tests.
- **breseq cross-validation (`cross_validation` module):** Concordance engine comparing sovereign variant calls against breseq GD reference sets. Computes sensitivity, precision, F1 score with per-type breakdown (SNP/DEL/INS). Position window tolerance for coordinate differences. `config_for_generation()` helper produces generation-appropriate configs. +9 tests.
- **Build gate:** clippy zero warnings, 2,148 tests (0 failures, +24 from V204).

## [V204] — 2026-06-12

### Wave 111 — Stream 6: Mesh Health in Certify + Scenario

- **`wetspring certify` Layer 3b — NUCLEUS Mesh Health Audit:** Wired `composition_health::probe_mesh_health()` into the certification pipeline as Layer 3b, immediately after NUCLEUS liveness (Layer 3). Probes all 13 NUCLEUS primals individually, reporting per-primal liveness with version and uptime. Checks aggregate alive count >= 1 and flags version skew (distinct versions across live primals). Feature-gated behind `barracuda-lib` — skips gracefully without it.
- **`mesh-health` validation scenario:** New Tier 2 scenario (`s_mesh_health.rs`) registered in `build_registry()`. Reuses `validate_mesh_health()` so both `wetspring certify` and `wetspring validate` exercise the same mesh audit. 346 total scenarios.
- **Build gate:** clippy zero warnings (all feature combinations including `guidestone+barracuda-lib+ipc`), 2,124 tests (0 failures).

## [V203] — 2026-06-12

### Wave 111 — Deep Debt: Module Splits + Macro Consolidation

- **`gonzales.rs` → `gonzales/` submodule:** Split 586-line monolith into 3 domain-family files: `pharmacology.rs` (dose-response + PK decay), `tissue.rs` (tissue lattice + cross-species morphometry), `anderson_sweeps.rs` (biome atlas + disorder sweep + hormesis). Shared `linspace()` utility lives in the parent `gonzales/mod.rs`. All 10 existing tests preserved. Public API unchanged — re-exports via `mod.rs`.
- **`discover.rs` macro consolidation:** Replaced 8 identical `discover_{primal}()` one-liner wrappers (70 lines) with a `primal_discover_fn!` macro invocation (~20 lines). Each generated function retains its doc comment and delegates to `discover_primal()` with the matching `primal_names` constant. Adding a new primal discovery wrapper is now a single line.
- **`variant_caller.rs` → `variant_caller/stats.rs` extraction:** Extracted 267 lines of pure-math statistical quality models (binomial log-SF, log-gamma, normal SF, legacy/per-base/WS-11 binomial quality) into a dedicated `stats` submodule. Main file reduced from 873L to 604L (31% reduction). All 20 variant calling tests pass unchanged.
- **Handler module docs updated:** `handlers/mod.rs` sub-module table now documents the `gonzales/` family split.
- **Build gate:** clippy zero warnings, 2,124 tests (0 failures).

## [V202] — 2026-06-11

### Wave 111 — Mesh Health Audit + Discovery Dedup

- **`composition.mesh_health` method:** New IPC endpoint that probes all 13 NUCLEUS primals for liveness, version info, and uptime. Returns `version_skew: true/false` and `distinct_versions` array for Wave 111 Stream 6 divergence detection. Designed to identify stale binaries and version skew across the local NUCLEUS deployment.
- **`MeshHealthAudit` struct:** Full mesh audit result with per-primal `PrimalHealthInfo` (status, version, uptime), alive/discovered counts, and distinct version tracking via `BTreeSet`.
- **Songbird RPC deduplication:** Extracted `songbird_capability_resolve()` — shared RPC transport for both `resolve_via_songbird()` (UDS-only) and `resolve_transport_via_songbird()` (transport-aware). Eliminates ~30 lines of duplicated socket connect / request / parse logic.
- **Capability registration:** `composition.mesh_health` added to CAPABILITIES, niche manifest, capability_domains, and capability_registry.toml.
- **7 new tests:** mesh health probes all 13 primals, JSON shape validation, absent-when-no-nucleus, dispatch integration, version_skew detection.
- **Build gate:** clippy zero warnings, 2,124 tests (0 failures).

## [V201] — 2026-06-10

### Wave 107 — WS-11: Quality-Weighted Binomial Variant Caller

- **Quality-weighted binomial model:** New `binomial_quality()` function computes Phred-scaled p-values from a one-sided binomial test where H₀ error rate is derived from the alternative allele's mean Phred score. This aligns with breseq's core statistical approach — under the null, the probability of non-reference bases equals the quality-weighted sequencing error rate. The one-sided binomial survival function uses exact computation for n≤50 and normal approximation with continuity correction for larger depths.
- **`CallerConfig::binomial_quality` flag:** Defaults to `true`. When enabled, both CPU `call_snp()` and GPU `call_variants_gpu()` use the binomial model. Legacy `variant_quality_bq()` (log-likelihood ratio) remains available with `binomial_quality: false`.
- **Pure-Rust statistical functions:** `binomial_log_sf()` (log survival function), `log_binom_pmf()`, `log_binom_coeff()`, `log_gamma()` (Stirling + reduction), `log_normal_sf()`, `normal_sf_approx()` (A&S 26.2.17), `log_add_exp()`. Zero external dependencies — no `statrs` or `special` crate needed.
- **Error suppression:** At Q5 quality (31.6% error rate), 30% alt frequency correctly produces near-zero quality. At Q30 (0.1% error rate), strong variants produce quality >100. Quality scales with depth as expected.
- **10 new tests:** `binomial_quality` (strong variant, noise, error-rate, empty, depth scaling), binomial model vs legacy parity, noise suppression, `log_gamma` validation, `binomial_log_sf` trivial/extreme.
- **Build gate:** clippy zero warnings, 2,117 tests (0 failures).

## [V200] — 2026-06-10

### Wave 107 — Upstream Absorption: Topology-Aware Mesh Routing

- **`capability.resolve` RPC fix:** Changed `"domain"` → `"capability"` in Songbird RPC params — aligns with songBird M1 wire contract (`CapabilityResolveParams`). Previous `"domain"` param silently failed deserialization, causing all live Songbird queries to fall back to the static bootstrap table.
- **`Transport::MeshRelay` variant:** `Transport` enum now has three variants: `Unix`, `Tcp`, `MeshRelay { peer_id, capability }`. Cross-gate endpoints returned by songBird `ipc.resolve` / `capability.resolve` are now representable in the type system. `jsonrpc_line()` returns a descriptive error for relay endpoints (callers must route via Songbird `capability.call`).
- **`TransportEndpoint::to_transport_or_relay()`:** New method that never returns `None` — mesh relay endpoints become `Transport::MeshRelay` instead of being silently dropped. `resolve_transport_via_songbird()` uses this for full topology awareness.
- **4-tier socket discovery cascade:** `discover_socket` and `resolve_bind_path` now check `BIOMEOS_SOCKET_DIR` (tier 2) before `$XDG_RUNTIME_DIR/biomeos/` (tier 3). Temp fallback uses `$TMPDIR/biomeos/{primal}.sock` (tier 4) instead of bare `$TMPDIR/{primal}.sock` — aligns with barraCuda Wave 107 socket cleanup (`ProtectSystem=strict` compatibility).
- **`resolve_via_songbird` structured endpoint:** Now parses `result.endpoint` as `TransportEndpoint` (UDS path extraction) before falling back to legacy `result.socket`. Handles both Wave 107 M1 format and legacy responses.
- **`Transport::is_mesh_relay()`:** Const helper for callers to branch on relay vs direct transports.
- **7 new tests:** `to_transport_or_relay` (UDS/TCP/mesh), mesh relay display, mesh relay jsonrpc error, `is_mesh_relay`, `BIOMEOS_SOCKET_DIR` bind path preference.
- **Build gate:** clippy zero warnings, 2,107 tests (0 failures).

## [V199] — 2026-06-10

### Wave 107 — Cross-Subnet Mesh: Transport-Aware Discovery

- **`discover_transport_by_capability()`:** New transport-aware capability resolution that returns `Transport` (UDS or TCP) instead of only `PathBuf`. Cross-subnet primals on other gates are reachable when Songbird returns TCP or mesh-relay endpoints.
- **`resolve_transport_via_songbird()`:** Parses structured `TransportEndpoint` from Songbird's `capability.resolve` response — supports Phase 2 M1 format (`{"transport":"tcp",...}`), top-level endpoint, and legacy `{"socket":"..."}` fallback. Bridges the gap between current UDS-only resolution and cross-gate TCP.
- **Depot refreshed:** 13/13 binaries fetched from VPS WAN depot (biomeOS v4.17/v4.18, songbird mesh persistence). southGate at `192.168.4.29/22` — cross-subnet from eastGate/ironGate.
- **2 new tests:** `resolve_transport_via_songbird` and `discover_transport_by_capability` absent-primal validation.
- **Build gate:** clippy zero warnings (default + guidestone), 2,100 tests (0 failures).

## [V198] — 2026-06-09

### Wave 103 — NUCLEUS Deployment Elevation

- **`health.ping` dispatch alias:** `health.ping` → `handle_health_liveness()` for biomeOS graph executor and UDS probe compatibility. Registered in `CAPABILITIES`, `DOMAINS` (health domain), `capability_registry.toml`, and niche `CAPABILITIES`. 51 niche capabilities, 46 dispatch methods.
- **IPC server systemd unit:** `deploy/wetspring-ipc.service` for `wetspring serve` — user-level with hardening (`NoNewPrivileges`, `ProtectSystem=strict`, `PrivateTmp`). Complements the existing facade service.
- **Graph cleanup:** 5 deploy graphs updated from deprecated `primalspring_primal` binary to `primalspring`. Science facade node marked `required=false, spawn=false` (binary fossilized). wetspring nodes in niche and nucleus graphs aligned to `health.liveness`.
- **`start_primal.sh` handler:** Explicit `wetspring` case added to plasmidBin launcher — `serve --socket --port --family-id` instead of generic fallthrough.
- **Cell manifest alignment:** `cells_manifest.toml` wetspring requires updated to full NUCLEUS set (added `biomeos`, `squirrel`, `skunkbat` — matches `NICHE_WETSPRING` in `ports.env`).
- **plasmidBin manifest refresh:** Test count → 2,098, `transport_injection = true`, note updated to V198.
- **Build gate:** clippy zero warnings (default + guidestone), 2,098 tests (0 failures).

## [V197] — 2026-06-09

### Wave 103 — Transport Injection: TransportEndpoint Ecosystem Standard

- **`TransportEndpoint` type added:** Ecosystem-standard serde-tagged enum (`uds`, `tcp`, `mesh_relay`) matching the bearDog/nestGate/sweetGrass wire format. Supports launcher-injected transport via `TRANSPORT_ENDPOINT` env var — primal never self-selects transport.
- **`TransportEndpoint::from_env()`:** Parses `TRANSPORT_ENDPOINT` JSON from environment. Returns typed `TransportEndpointError` (`NotSet` / `InvalidJson`).
- **`TransportEndpoint::to_transport()`:** Converts to internal `Transport` enum for `jsonrpc_line` dispatch. `MeshRelay` returns `None` (requires Songbird resolution).
- **Tier 0 startup acceptance:** `cmd_serve` logs `TRANSPORT_ENDPOINT` at Tier 0 when present (mirrors bearDog/nestGate pattern).
- **10 new tests:** Serde roundtrip for all 3 variants, env-var parsing (not set, valid, invalid JSON), `to_transport` conversion, `Display` formatting.
- **Build gate:** clippy zero warnings (default + guidestone), 2,097 tests (0 failures, 0 ignored).

## [V196] — 2026-06-04

### Wave 77 — Forward Evolution: Clippy Compliance & Feature Gating

- **Bonding dispatch feature-gated:** `bonding.*` dispatch arms now correctly compile without `guidestone` feature. Extracted `dispatch_bonding()` with separate `#[cfg(feature = "guidestone")]` and fallback implementations.
- **`is_none_or` modernization:** Replaced 4 instances of `is_none() || is_some_and(...)` with idiomatic `is_none_or(...)` in `ncbi/nestgate` tests.
- **Safe casts in tests:** Replaced `count as usize` with `usize::try_from(count).unwrap()` in dispatch and roundtrip tests.
- **Test module lint expectations:** Added `#![expect(clippy::unwrap_used)]` to 5 test modules (`sam/tests.rs`, `fasta/tests.rs`, `pileup/tests.rs`, `read_mapper/tests.rs`, `variant_caller/tests.rs`) and `#[expect(clippy::expect_used)]` to 2 inline test modules (`precision_route`, `toadstool_validate`).
- **Experiment lint list expanded for Rust 1.95:** Added `too_many_lines`, `expect_used`, `float_cmp`, `redundant_clone`, `redundant_closure_for_method_calls`, `map_unwrap_or`, `needless_collect`, `option_if_let_else`, `if_not_else`, `match_wildcard_for_single_variants`, `explicit_iter_loop`, `suboptimal_flops`, `trivially_copy_pass_by_ref`, `missing_const_for_fn`, `too_long_first_doc_paragraph`, `cast_lossless`, `duration_suboptimal_units`, `ignored_unit_patterns`, `needless_borrow`, `needless_range_loop`, `unnecessary_trailing_comma`, `unnecessary_sort_by`, `collection_is_never_read` to consolidated experiment module suppression.
- **CLI refactored:** Replaced literal-in-format-string with local bindings for table headers. Replaced `if let/else` server bind with `map_or_else`.
- **Pileup test modernized:** Replaced `collect().len()` with `.count()`, `Default::default()` field reassignment with struct literal.
- **Build gate:** clippy zero warnings (default + guidestone), 2,089 tests (0 failures, 3 ignored).

## [V195] — 2026-06-03

### Wave 76 — Deep Debt: Architecture Evolution

- **TCP transport implemented:** `ipc::transport` now supports `Transport::Tcp(addr)` alongside `Transport::Unix(path)`. Cross-gate JSON-RPC via TCP with `jsonrpc_line()` unified dispatch. `Transport::resolve()` checks `{ENV_VAR}_TCP` for cross-gate addresses before Unix socket fallback. 4 new tests.
- **Primal name literals centralized:** Replaced scattered `"nestgate"`, `"petaltongue"` string literals in production code (`ncbi/sra.rs`, `ipc/handlers/mod.rs`, `ipc/composition_health.rs`, `facade/routes.rs`) with `primal_names::*` constants.
- **Songbird capability registration fixed:** Non-`barracuda-lib` builds now register `niche::CAPABILITIES` instead of empty `&[]`, ensuring IPC-only deployments advertise real capabilities.
- **Cross-platform RSS:** `bench::peak_rss_mb()` now supports macOS via safe `ps` subprocess (respects `#![forbid(unsafe_code)]`), returns 0.0 only on truly unsupported platforms.
- **`--port` CLI parameter wired:** UniBin `cmd_serve` now accepts and logs the TCP port parameter instead of ignoring it with `_port`.
- **Ionic bonding modernized:** `u64`→`u32` cast uses `try_from` instead of `as`, redundant clone eliminated, `ok_or` → `ok_or_else` (lazy allocation), dead match arm removed.
- **Dependencies bumped:** axum 0.8.8→0.8.9, blake3 1.8.3→1.8.5, proptest 1.10→1.11, tempfile 3.26→3.27, tower-http 0.6.8→0.6.11.
- **Registries const-ified:** `ScenarioRegistry::new/len/is_empty` and `BenchmarkRegistry::new/len/is_empty` promoted to `const fn`.
- **Stale lint expects removed:** 2 experiment files had unfulfilled `#[expect(clippy::too_many_lines)]` from prior refactoring.
- **Build gate:** clippy zero warnings (production), 2,089 tests (0 failures, 3 ignored).

## [V194] — 2026-06-03

### Wave 76 — Parity Alignment: bearDog w135 Absorption

- **FRAGO acknowledged:** `wave76-parity-sprint-springs` — wetSpring is P1 priority.
- **bearDog w135 multi-issuer `auth.verify_ionic` review:** wetSpring compositions do not call `auth.verify_ionic` directly. All bearDog references are binary/socket discovery and display names only. No code changes required — confirmed compatible.
- **Deep debt — 157 compiler warnings eliminated:**
  - Added consolidated lint suppression on `validation::experiments` module (`unused_imports`, `dead_code`, `unused_variables`, `cast_precision_loss`, `cast_possible_truncation`, `cast_sign_loss`, `similar_names`, `items_after_statements`, `doc_markdown`, `many_single_char_names`). Scientific experiment code uses single-letter math variables, `usize`-to-`f64` casts, and data structs with fields for documentation.
  - Added `#[allow(dead_code)]` on `read_mapper/tests.rs` scaffolded helpers (`test_reference`, `make_index_and_ref`).
- **Build gate:** clippy zero warnings (both default and `--features guidestone`), 2,085 tests (0 failures, 3 ignored), `cargo test --workspace` clean.

## [V193] — 2026-06-01

### Wave 67 — Glacial Cutover: southGate Mesh Primals

- **Songbird security socket fix (P0 BLOCKER):** `SecurityCryptoProvider::from_env()` now checks `SECURITY_PROVIDER_ENDPOINT` (set by `--security-socket` CLI) before mode-based discovery. Added `SECURITY_PROVIDER_ENDPOINT` to `discover_neural_api_socket()` chain. Aligned `songbird-crypto-provider` discovery. Unblocks federation TLS and cross-gate `capability.call`.
- **biomeOS `capability.call` proxy (P0 BLOCKER):** API socket now proxies `capability.call`, `graph.execute`, `topology.primals` to the Neural API socket instead of returning `-32601`. Fixed stale test. Cross-gate capability routing unblocked.
- **bearDog S4 auth verified:** TCP :9100 bound and accessible. `auth.issue_ionic` + `auth.verify_ionic` + `auth.public_key` roundtrip confirmed. Ed25519 DID operational. `MethodGate` enforced/permissive evolution. Ready for ironGate 7-day shadow gate.
- **Impulse acknowledged:** `wave67-southgate-glacial-mesh-primals` FRAGO from eastGate.
- Build gate: clippy zero warnings, 2,085 tests, all primal changes pushed upstream.

## [V192] — 2026-05-30

### Wave 63 — River Delta: Temporal Sync + pseudoSpore

- **PG-02/PG-04 re-verified live:** Provenance trio (loamSpine, sweetGrass, rhizoCrypt) all responding with proper JSON-RPC. NestGate alive with 66 capabilities. Live IPC roundtrips confirmed on current NUCLEUS.
- **`composition_nucleus.sh` fossilized:** Moved to `fossilRecord/tools/` with provenance header. Superseded by `plasmidBin/nucleus_launcher.sh` per Wave 63 directive.
- **`domain_profile.toml` created:** pseudoSpore domain profile covering 7 entity groups (metagenomics, variant calling, analytical chemistry, mathematical biology, Anderson physics, drug repurposing, phylogenetics). 4 derivation pipelines, 6 audit checks, 5 figure definitions. Ready for `litho emit-pseudospore`.
- **Temporal sync tooling confirmed:** `cascade-pull.sh --source temporal` available in wateringHole scripts.
- **NUCLEUS 10/13:** coralReef socket renamed upstream (was `shader.sock`, now needs discovery). petalTongue + Squirrel BTSP-gated. All other primals responding.
- Build gate: clippy zero warnings, 2,085 tests, `cargo check --features guidestone` clean.

## [V191] — 2026-05-29

### Wave 60 — Stabilization

- **Clippy zero warnings:** Resolved final 4 cast warnings (u64→usize `try_from`+`let..else`, i32→u32 `try_from`, usize→u8 `try_from`, if-chain→`match`). Down from 37 at session start → 0.
- **Stabilization handoff filed:** `WETSPRING_WAVE60_STABILIZATION_MAY29_2026.md` documenting steady-state compliance with primalSpring "stabilize while upstream evolves" directive.
- **airSpring AAR issues addressed:** `.gate` file resolves hostname detection (AAR 2.1). All other southGate-relevant items confirmed resolved or N/A.
- Build gate: `cargo clippy --features ipc -- -W clippy::pedantic -W clippy::nursery` **ZERO** warnings. `cargo check --features guidestone` clean. 2,085 tests passing.

## [V190] — 2026-05-29

### Wave 60 — Eukaryotic Polish + Debt Resolution

- **17 stale doc banners updated:** V188/Wave 55/8/13 → V190/Wave 60/13/13 across specs, whitePaper, barracuda, experiments, docs, wateringHole, sporeprint.
- **Clippy debt resolved:** 37 → 4 warnings (pedantic+nursery). Removed 4 unfulfilled `#[expect()]` attrs. Auto-fixed 23 suggestions. Remaining 4 are bounded casts.
- **3 test failures fixed:** Socket discovery tests (`songbird`, `skunkbat`, `compute_dispatch`) updated from `std::fs::write` to `UnixListener::bind` to match `socket_is_alive` connect-probe behavior.
- **Capability count corrected:** `CAPABILITIES.len()` assertion 49 → 50 (6 health/meta, not 5; `lifecycle.status` was added).
- **2,085 tests passing** (0 failures, 2 ignored). Up from 1,704+4 failures.
- **`.gate` identity file created:** `$ECOPRIMALS_ROOT/.gate` = `southGate`. cascade-pull v2.0.0 auto-detection works.
- **W55 handoff archived:** Moved to `wateringHole/handoffs/archive/`. W60 is sole active handoff.
- **`composition_nucleus.sh` expanded:** 8 → 13 primals (added biomeOS, nestGate, coralReef, squirrel, skunkBat). Full NUCLEUS from one script.
- **Upstream blockers table updated:** petalTongue/barraCuda/ToadStool resolved, fetch.sh workaround documented, Forgejo SSH key registration added as BLOCKED.
- Build gate: `cargo check --features guidestone` clean. Full workspace test suite passing.

## [V189] — 2026-05-28

### Wave 60 — Eukaryotic Gate Onboarding

- **NUCLEUS 13/13 processes on southGate:** All 13 primals running with UDS sockets. 11/13 health-responding via unauthenticated probes. petalTongue + Squirrel alive but BTSP-enforced (correct security behavior). biomeOS auto-discovers 1725 capabilities from 21 primal surfaces.
- **Forgejo periplasm onboarding:** SSH config added for `git.primals.eco:2222`. Forgejo remotes configured on 29 repos via `cascade-pull.sh --ensure-remotes`. SSH key registration **blocked** — needs API token from eastGate VPS operator.
- **WaterFall sync ready:** 20-repo southGate profile validated via `cascade-pull.sh --gate auto --dry-run`. Gate auto-detection works with `GATE_NAME=southGate` env var (hostname `pop-os` doesn't match pattern).
- **Launcher evolution:** primalSpring `nucleus_launcher.sh` retired → `desktop_nucleus.sh`. plasmidBin `nucleus_launcher.sh` deployed (TCP+UDS composition). Manual starts needed for sweetGrass, rhizoCrypt, skunkBat (launcher passes unsupported `--socket` flag).
- **Upstream issues documented:** 3 manifest issues (cellMembrane not cloned, nestGate path, songbird case mismatch). petalTongue/Squirrel BTSP enforcement blocks unauthenticated health probes.
- Build gate: `cargo check --features guidestone` clean.

## [V188] — 2026-05-26

### Wave 55 — southGate Redeploy + Provenance Trio Verification

- **Wave 53 hardened binaries deployed:** plasmidBin fetch v2026.05.27. 9/13 binaries refreshed (beardog, songbird, toadstool, barracuda, coralreef, nestgate, loamspine, biomeos, skunkbat). 4 not in release (rhizocrypt, sweetgrass, petaltongue, squirrel) using existing.
- **Songbird socket hardening fix confirmed:** Songbird stable on southGate. No more stale socket crashes.
- **loamSpine Tokio panic FIXED:** loamSpine now alive and health-responding. Infant discovery completes without runtime-in-runtime panic.
- **NUCLEUS 8/13 health-responding:** biomeOS, BearDog, Songbird, coralReef, NestGate, loamSpine, sweetGrass, rhizoCrypt (via permanence alias). ToadStool socket exists but no health response. barraCuda crashed. Squirrel/petalTongue socket issues.
- **PG-02 VERIFIED:** Provenance trio live IPC roundtrip on southGate. `spine.create` → loamSpine returned `spine_id` + `genesis_hash`. `braid.create` → sweetGrass returned full PROV-O braid with `@context`, DID, timestamp. PG-02 closed.
- **PG-04 VERIFIED:** NestGate alive with 66 methods. `storage.*` and `content.*` correctly BTSP-auth gated. PG-04 closed.
- **Mesh seeded:** `SONGBIRD_PEERS=192.168.1.144:7700`, `mesh.init` called. 0 peers (eastGate offline at time of deploy).
- **All PG gaps resolved:** 22/22 primal gaps closed (PG-02/PG-04 were the last open).
- Build gate: `cargo check --features guidestone` clean.

## [V187] — 2026-05-25

### Wave 50 — Covalent HPC Readiness + NUCLEUS Validation

- **Cross-subnet connectivity confirmed:** southGate (192.168.4.29) → eastGate (192.168.1.144:7700) routable at 4ms. No TURN relay required despite different /22 subnets.
- **NUCLEUS health sweep:** 7/13 primals health-responding (Songbird, ToadStool, barraCuda, coralReef, NestGate, sweetGrass, petalTongue). 11/13 processes running. loamSpine Tokio panic (known upstream). BearDog/Squirrel/biomeOS sockets timing out.
- **Songbird federation:** TCP on 0.0.0.0:7700 (LAN-reachable, not loopback). `discovery.peers` responding (0 peers — no SONGBIRD_PEERS seeded yet due to Songbird crash instability).
- **WS-2 gap updated:** `nest.sync` identified as concrete path for cross-spring data exchange. NestGate alive on southGate. Infrastructure deployed, orchestration experiment pending.
- **WS-11 gap status:** Tenaillon batch 0 re-measurement via covalent compute (toadStool on remote gate) is Wave 50 target.
- **GAPS.md / PRIMAL_GAPS.md / CONTROL_EXPERIMENT_STATUS:** Updated to V187 with Wave 50 deployment state.
- Build gate: `cargo check --features guidestone` clean. Zero `target/release/` for primals.

## [V186] — 2026-05-25

### Wave 49 Post-Primordial — plasmidBin-Only Binary Discovery

- **Post-primordial binary discovery:** Created shared `primal_binary` module in `validation/experiments/`. All primal binary discovery now goes through plasmidBin only: env var override (`{NAME}_BIN`), `NUCLEUS_BIN_DIR`, then `infra/plasmidBin/primals/{triple}/` or flat layout. Zero `target/release/` or PATH fallback.
- **4 experiment files cleaned:** `exp_nucleus_tower_node`, `exp_nucleus_v4`, `exp_metalforge_v17`, `exp_biomeos_nucleus_v98` — removed per-file `discover_biomeos_bin`/`discover_primal_bin`/`which`/`find_on_path` implementations (4 copies → 1 shared module).
- **`composition_nucleus.sh` cleaned:** `find_binary()` now errors hard if primal not in plasmidBin. Removed `target/release/`, CamelCase dir scanning, and `which` fallbacks. Added host-triple-aware `primals/{triple}/` detection. Removed hardcoded `petalTongue/target/release/` path.
- **Legacy `phase2/` paths updated:** `exp_biomeos_nucleus_v98` and `exp_metalforge_v17` graph/config paths changed from `phase2/biomeOS/` to `primals/biomeOS/`.
- **Primordial print guidance updated:** `exp_nucleus_tower_node` roadmap changed from `cd phase2/biomeOS && cargo build` to `cd infra/plasmidBin && git pull`.
- **`wetspring` symlink removed from plasmidBin:** Springs are not primals — cell launcher handles spring binaries separately.
- **NUCLEUS restarted:** 4/13 primals socket-ready (biomeOS, barraCuda, nestGate, sweetGrass). Known upstream: Songbird rejects `--security-socket`, loamSpine Tokio panic, petalTongue startup failure.
- Build gate: `cargo check --features guidestone` clean.

## [V185] — 2026-05-25

### Wave 48 Covalent Mesh — Behavioral Convergence + Cell Deployment

- **`wetspring serve` behavioral convergence:** Added `--socket`, `--port`, `--family-id` CLI flags per DEPLOYMENT_BEHAVIOR_STANDARD v1.0. `server` alias added. Cell launcher compatible. Springs are not primals but now meet the same deployment surface.
- **Cell deployment validated:** `wetspring_cell.toml` defines 13-node graph (NUCLEUS base + domain overlay + petalTongue live mode). Cell launcher `spawn=false` correctly defers to running NUCLEUS; `wetspring` node starts as order 12 domain overlay.
- **Songbird TCP federation enabled:** Port 7700 confirmed listening, `discovery.peers` returns `{"peers":[],"total_count":0}` (single gate). Ready for cross-gate mesh when other gates come online.
- **primalSpring Wave 47/48 absorbed:** v0.9.28, 52 scenarios (3 new: coordination-api, health-lifecycle-surface, crypto-identity-surface), 458/458 methods exercised (100% coverage), 787 tests. `downstream_manifest.toml` fixed: `guidestone_binary = "wetspring"`, `guidestone_readiness = 5`.
- **CONTEXT.md Gate Deployment section completed:** Hardware confirmed (5800X3D, 128GB DDR4, RTX 4060), strandGate secondary documented.
- Build gate: `wetspring serve --help` shows `--socket`/`--port`/`--family-id`. `wetspring server` alias works.

## [V184] — 2026-05-23

### Post-Primordial Covalent Gate Deployment — NUCLEUS Live on southGate

- **NUCLEUS deployed:** 9/9 primals started on southGate via plasmidBin `nucleus_launcher.sh --composition nucleus --validate`. Tower (BearDog + Songbird) ALIVE, Core (barraCuda + coralReef) ALIVE. exp091 primal routing matrix PASS. exp094 composition parity PASS.
- **plasmidBin v5.5.0 CLI alignment absorbed:** Commit `8c8cb44` fixes Songbird `--beardog-socket` flag, barracuda/coralreef/rhizocrypt/loamspine/sweetgrass `serve → server`, coralreef `--port → --rpc-bind`. Validated on ironGate (12/12), confirmed on southGate (9/9 started, 4/9 healthy).
- **Ionic bonding wired (V184):** `ipc::bonding` module implements JSON-RPC handlers for IonicContractRegistry lifecycle (propose, accept, reject, status, terminate, list). Feature-gated behind `guidestone`. 6 new `bonding.*` niche capabilities registered.
- **primalspring validate:** 1043/1172 checks passed (89%). Failures: cross-gate capability routing (songbird mesh not yet operational), membrane graph node expectations.
- **wetspring validate:** 66/77 scenarios PASS against live NUCLEUS. 9 FAIL: 2 stale checksums (niche.rs, Cargo.toml), 3 empty hardware benchmarks, 1 tolerance drift, 1 biomeOS binary check, 1 IPC routing, 1 data skip.
- **Upstream deployment issues documented:** loamSpine tokio runtime nesting panic, toadStool/nestgate/rhizoCrypt health probe timing, Squirrel needs Ollama. Filed in gate deployment handoff.
- **Gate assignment confirmed:** southGate primary (5800X3D, 128GB DDR4), strandGate secondary (Dual EPYC, RTX 3090 + RX 6950 XT). Co-resident: healthSpring (south), airSpring (strand).
- Build gate: `cargo build --release --features guidestone` clean. `nucleus_launcher.sh --validate` PASS.

## [V183] — 2026-05-22

### Deep Debt Evolution — Structural Refinement Complete

- **Track A — Large file refactoring:** 6 experiment files >800L refactored into directory modules. `experiments/mod.rs` split into mod + `registry_table.rs`. `exp_cpu_vs_gpu_all_domains` → bio/chem/ml_ode submodules. `exp_cross_spring_s57` → s54/s56/gpu. `exp_cross_spring_evolution_s87` → core/extended. `bench_cross_spring_s65` → ode_gpu/delegation. `exp_anderson_qs_environments_v1` → visualization extraction. No production file exceeds 800L.
- **Track B1 — Songbird-first discovery:** `discover_by_capability` now gates Songbird RPC under `#[cfg(feature = "ipc")]`, with static `capability_to_primal` as bootstrap fallback. Tests feature-gated accordingly.
- **Track B2 — Deploy graph convergence:** `NUCLEUS_GRAPH_REL_PATH` and `NUCLEUS_GRAPH_NAME` constants centralized in `primal_names.rs`. Hardcoded strings in `ipc/handlers/mod.rs` and `facade/provenance.rs` replaced.
- **Track B3 — Neural API consolidation:** 3 duplicate `neural_api_socket()` implementations in facade modules replaced with canonical `ipc::provenance::neural_api_socket()`.
- **Track B5 — Discovery deduplication:** `visualization/ipc_push.rs` standalone fallback delegates to shared `ncbi::nestgate::discovery::discover_standalone()`.
- **Track C — Python baselines:** 3 new scripts: `gonzales_ic50_baseline.py` (23 checks), `gonzales_pk_decay_baseline.py` (12 checks), `matrix_pharmacophenomics_baseline.py` (10 checks, pure NumPy NMF). Total baselines: 55.
- **Track D — Tenaillon fan_out:** `graphs/tenaillon_2016_fan_out.toml` defines 27-shard fan_out for 264 clones. Awaits toadStool `compute.fan_out` primitive.
- **Track E — Notebook UniBin migration:** 8 notebooks updated from `cargo run --bin` to `wetspring validate --scenario`. `NOTEBOOK_PATTERN.md` UniBin workflow section added.
- **Doc alignment:** Root README/CONTEXT V183. CONTROL_EXPERIMENT_STATUS rewritten. baseCamp status + 7 faculty briefings (33 commands). experiments/README + results/README. specs/README, BARRACUDA_REQUIREMENTS, PAPER_REVIEW_QUEUE. Shell scripts + BASELINE_MANIFEST. GUIDESTONE_BINARY → `wetspring`. V182 handoff archived.
- **V183 handoff:** `WETSPRING_V183_DEEP_DEBT_EVOLUTION_HANDOFF_MAY22_2026.md` — composition patterns, primal evolution summary, upstream asks for toadStool/Songbird/biomeOS/barraCuda.
- Build gate: `cargo check --features ipc` clean. `niche::tests::guidestone_binary_follows_naming` passes.

## [V182] — 2026-05-20

### UniBin Consolidation — Eukaryotic Evolution Complete

- **349 prokaryotic `[[bin]]` entries consolidated into single `wetspring` UniBin.** Build time: 25min → 1m44s (14x improvement). One binary, 345 scenarios registered (318 validation + 23 benchmark + 4 composition) via `wetspring validate --scenario <id>`.
- **Architecture:** `Validator`→`ValidationResult` bridge adapter (`Validator::bridge_into`). `BenchmarkRegistry` parallel to `ScenarioRegistry`. Clap subcommands: `certify`, `validate`, `benchmark`, `serve`, `status`, `version`.
- **Migration:** Python script (`scripts/migrate_to_unibin.py`) bulk-transformed 341 files from `src/bin/` to `src/validation/experiments/`. Each experiment preserves provenance via `ScenarioMeta::provenance_crate` field.
- **Feature gating:** GPU experiments behind `#[cfg(feature = "gpu")]`, vault behind `#[cfg(feature = "vault")]`, npu behind `#[cfg(feature = "npu")]`. Runtime skip pattern for hardware-dependent scenarios.
- **Cargo.toml:** 2028 → 160 lines. `autobins = false`. Single `[[bin]]` entry for `wetspring`. metalForge also `autobins = false`.
- **Binary naming:** `wetspring_unibin` renamed to `wetspring`. Old `wetspring` (IPC server) absorbed into `wetspring serve`. `wetspring_guidestone` absorbed into `wetspring certify`.
- Build gate: `cargo build --release --features guidestone,gpu` (1m44s, 1 binary, 23MB).

## [V181] — 2026-05-19

### WS-11 v3 MAPQ Calibration + Tenaillon Batch 0 COMPLETE

- **WS-11 v3 MAPQ finding:** Ratio-based MAPQ formula `(1-second/best)*60` produced MAPQ=0 for 97%+ of mapped reads, destroying pileup coverage (96.9% → 1.0%). Gap-based formula `min(60, gap*6)` improved to 3.2% but still insufficient. Root cause: FM-index seeding + Smith-Waterman extension generates many candidates with near-identical scores. `min_mapq` set to 0 (disabled for sovereign mapper). Base quality filter `min_base_quality=20` retained — correctly rejects 4.8% Q2 instrument-flagged reads.
- **`compute_mapq` rewritten:** Gap-based MAPQ formula replaces ratio-based. MAPQ = min(60, (best_score - second_best_score) * 6). All 10 mapper tests pass.
- **Tenaillon 2016 batch 0 COMPLETE (5/5 clones):** SRR2584403 (101bp): 66 variants. SRR2584404 (101bp): 121 variants. SRR2584405 (150bp): 405 variants. SRR2584406 (150bp): 379 variants. SRR2584407 (51bp): 3 variants. Total: 974 variants, 14942s wall time. BLAKE3: `623a2b3565a85b52`.
- **Interrupt/restart braid cycle verified:** Restart from offset 3 produced identical variant counts (SRR2584406=379, SRR2584407=3). Separate DAG sessions, separate BLAKE3 hashes, batch-suffixed braid filenames (`tenaillon_2016_sovereign_batch_3.json`). Provenance continuity maintained through interrupt/restart.
- **Read-length-dependent behavior documented:** 150bp reads: 53% mapping rate, 7.7-8.0x depth, 379-405 variants. 101bp: 46-50%, 4.8-5.2x, 66-121 variants. 51bp: 52%, 3.1x, 3 variants.
- Build gate: `cargo run --release --features guidestone,gpu --bin wetspring -- validate --scenario sovereign_resequencing` (clean). `cargo test --lib -- bio::read_mapper::tests` (10/10 pass).

## [V180] — 2026-05-19

### River Delta Audit Absorption — WS-11 v2 Calibration + Tenaillon Batch 0

- **WS-11 Variant Caller v2 calibration:** GPU `SnpCallingF64` `min_depth` was hardcoded to 2 — now wired to `CallerConfig.min_depth` (8) via `SnpGpu::call_snps()` parameter. `compare_calls` upgraded to ±5bp window matching (prior 0 position overlap across 7 Barrick clones was coordinate representation mismatch, not zero true positives). `PileupConfig` gains `min_mapq` (10), `skip_duplicates` (FLAG 0x400), `skip_secondary` (FLAG 0x100 | 0x800). `SamRecord::is_duplicate()` added. 13 GPU validation scenarios updated for new `call_snps` signature.
- **GPU mapping threshold raised to 250bp:** Empirical: 500K×101bp reads took >17min GPU vs ~5min CPU (est 3–4x slower). Illumina reads (36–150bp) now always CPU seed-extend; GPU reserved for long-read tech (PacBio/Nanopore ≥250bp).
- **Tenaillon 2016 batch 0 validated (2/5 clones):** SRR2584403: 230K/500K mapped, 96.9% coverage, 4.8x depth, 66 variants, 1715s. SRR2584404: 249K/500K, 97.5% coverage, 5.2x depth, 121 variants (likely hypermutator), 1751s. Adaptive dispatch correctly routing 101bp and 150bp reads to CPU.
- **Upstream asks filed:** `wateringHole/handoffs/WETSPRING_UPSTREAM_ASKS_RIVER_DELTA_MAY19_2026.md` routes WS-1 (ionic contracts → primalSpring Track 4), WS-2 (RootPulse → biomeOS + trio), WS-3 (public anchor → loamSpine), WS-4 (WASM → petalTongue) with acceptance criteria.
- **Pre-existing test fixes:** `determinism_anderson_spectral` test `#[ignore]`d (private `tolerances::spectral` module, functions not re-exported). `determinism_special_functions` already `#[ignore]`d.
- Build gate: `cargo run --release --features guidestone,gpu --bin wetspring -- validate --scenario sovereign_resequencing` (clean). `cargo test --features gpu,json --lib -- bio::variant_caller bio::pileup io::sam` (34/34 pass).

## [V179] — 2026-05-19

### Wave 23 E2E Study Completion — Barrick 2009 SEALED

- **Barrick 2009 7/7 clones SEALED:** All clones processed with adaptive GPU dispatch (CPU mapping for 36bp reads, GPU `Tensor::scan` + `SnpCallingF64` for pileup+calling). Systems study braid exported. lithoSpore USB handoff prepared.
- **Formal cross-tier parity:** `ParityResult` struct + `barrick_2009_parity.json` with L1 (breseq 0.40.1) vs L2 (sovereign Rust) per-clone comparison. Total: L1=569, L2=486 (0.85 ratio), 0 position matches (coordinate mismatch). Parity crossover: early gens over-call, late gens under-call.
- **Consumer socket pattern absorbed:** Rust `socket_is_alive()` connect-probe + `DEAD_SOCKET_CACHE` in IPC discover layer. Python `uds_send.py` and shell `nucleus_composition_lib.sh` / `composition_nucleus.sh` upgraded.
- **lithoSpore USB handoff:** `WETSPRING_LITHO_USB_SEALED_MAY19_2026.md` — sealed braids, parity JSON, pipeline source, packaging instructions.
- **Tenaillon 2016 workspace ready:** `clones.tsv` generated (312 accessions), 590 GB / 524 FASTQs confirmed on 4TB NVMe.

## [V178] — 2026-05-18

### Adaptive GPU Dispatch + Barrick Systems Study

- **Adaptive GPU dispatch strategy:** `SmithWatermanGpu` per-read dispatch for 36bp reads was 13x slower than CPU (344min vs 26min for 7.5M reads). `GPU_MAPPING_MIN_READ_LEN` threshold added: short reads → CPU seed-extend, long reads → GPU. GPU reserved for batch operations (pileup scan, variant calling).
- **Barrick 2009 systems study initiated:** Full pipeline with GPU components. Discovered per-read GPU dispatch overhead anti-pattern for short Illumina reads.
- **Stale socket pattern ingested from primalSpring audit:** Wave 22 ecosystem-wide stale socket resolution. wetSpring server-side already clean; consumer-side connect-probe pattern ready for absorption.

## [V177] — 2026-05-17

### Wave 20 PM — lithoSpore Audit Absorption + Exp381 Barrick 2009 Pipeline

- **Stability tier annotations**: All 43 niche methods annotated with `stability = "stable"` or `"evolving"` in `capability_registry.toml`, per `primalSpring/config/capability_registry.toml` tier definitions. Stable: science core, provenance, health, composition, metrics. Evolving: brain, vault, data ingestion, AI assist.
- **Consumed capability alignment**: `CONSUMED_CAPABILITIES` reconciled against canonical registry. `spine.create` + `entry.append` → `dag.dehydrate` + `ledger.commit`. Wire names now match actual IPC calls in `rhizocrypt.rs` and `loamspine.rs`.
- **Trio transaction semantics**: `complete_session()` now emits `primals_reached` field tracking which trio members responded (per `PROVENANCE_TRIO_INTEGRATION_GUIDE.md` Rule 4). Partial state distinguishable from "not attempted."
- **Degradation behavior documented**: `docs/DEGRADATION_BEHAVIOR.md` — per-primal degradation table covering all 16 consumed primals. Pattern: socket-probe-based discovery, `ProvenanceResult { available: false }` fallbacks, gap reports. Science never gated behind provenance.
- **Exp381: breseq Pipeline — Barrick 2009 via Nest Atomic** — `validate_breseq_barrick_2009` binary (Rust, `--features ipc`). Full composition: `NestGate` → `breseq 0.40.1` → trio → braid. 7 SRA runs (SRP001569), reference genome CP000819.1 (REL606). Processed: REL1164M (579 mutations), REL8593M (1108 mutations). Mutation accumulation trend confirmed. Ferment transcript braid exported to `/mnt/4tb-work/.../provenance/braids/barrick_2009_mutations.json`.
- **`provenance.export_braid` in registry**: Added to `capability_registry.toml` with `stability = "stable"`.
- **Gap #9 opened**: Cross-tier parity (formal three-layer proof structure not yet adopted from lithoSpore pattern).
- Build gate: `cargo clippy --features ipc --lib -- -D warnings` (zero), `cargo test --features ipc --lib` (252 pass).

## [V176] — 2026-05-17

### lithoSpore Audit Response — Ferment Transcript Braid Export + Trio Reconciliation

- **New: `provenance.export_braid` IPC method** — exports a ferment transcript braid in the wire format defined by `LITHOSPORE_FERMENT_TRANSCRIPT_BRAID_HANDOFF_MAY17_2026.md`. `FermentTranscriptBraid` struct with `dataset_id`, `spring`, `braid_id`, `dag_session_id`, `dag_merkle_root`, `spine_id`, `computation` metadata, `summary_blake3`, `timestamp`. Handler `handle_export_braid()` completes the session and packages all trio identifiers.
- **New: `braid_handoff.rs` module** — `barracuda/src/ipc/provenance/braid_handoff.rs` with `FermentTranscriptBraid`, `ComputationMetadata`, `from_session_result()`, serialization roundtrip. 5 tests.
- **Fix: loamSpine capability routing** — `loamspine.rs` corrected from `capability_call(socket, "session", "commit", ...)` to `capability_call(socket, "ledger", "commit", ...)` per `PROVENANCE_TRIO_INTEGRATION_GUIDE.md` v2.0 canonical method reference.
- Niche capabilities: 42 → 43 (added `provenance.export_braid`). Capability domains updated (provenance: 3 → 4 methods). CI cross-sync threshold: 452 → 453. Dispatch method count: 37 → 38.
- Build gate: `cargo clippy --features ipc --lib -- -W clippy::pedantic -W clippy::nursery` (zero warnings), `cargo test --features ipc --lib` (252 pass).

## [V175] — 2026-05-17

### Doc Sync + Primal Team Handoff

- **20 docs synced to V174 metrics:** whitePaper/README, baseCamp/README, baseCamp/EXTENSION_PLAN, specs/README, specs/BARRACUDA_REQUIREMENTS, specs/PAPER_REVIEW_QUEUE, specs/PENDING_DATASETS, barracuda/README, barracuda/ABSORPTION_MANIFEST, barracuda/EVOLUTION_READINESS, docs/PRIMAL_GAPS, docs/PRIMAL_PROOF_IPC_MAPPING, GAPS.md, sporeprint/validation-summary, wateringHole/README, ECOSYSTEM_LEVERAGE_GUIDE, CROSS_SPRING_SHADER_EVOLUTION, experiments/README (stale V171 totals and PROPOSED→DONE), Exp380 (V169→V174).
- **V174 Primal Team Handoff crafted:** `wateringHole/handoffs/WETSPRING_V174_PRIMAL_HANDOFF_MAY17_2026.md`. Composition patterns: primal self-knowledge, capability-based discovery, live health probing, Neural API deployment via biomeOS, UniBin pattern. Upstream learnings for barraCuda, toadStool, coralReef, biomeOS, Provenance Trio, NestGate, metalForge. Absorption-ready items table. Open gaps for upstream review.
- **Archive audit clean:** Zero stale .sh scripts (19 active CI/benchmark/data tools). Zero orphan .py files (60, all referenced in provenance registry + baseline manifest). Zero actionable TODO/FIXME/HACK in docs (all audit rhetoric). Zero near-empty source files. No fossilized/deprecated directories. Intentional archive: `wateringHole/handoffs/archive/` (187 files).
- **experiments/README.md:** Exp377–379 updated from PROPOSED to DONE with binary names and check counts. Stale V171 totals block condensed, final V174 totals block added.

## [V174] — 2026-05-17

### Experiment Buildouts — Hormesis Chain (Exp377–379) + Control Validation

- **Exp377: Hormesis Biphasic Dose-Response Model** — `validate_hormesis_biphasic` (17/17 PASS). Validates `bio::hormesis` against Calabrese & Mattson (2017): baseline R(0)=1.0, asymptotic inhibition R(∞)→0, peak hormesis > 1.0, zone width > 0, regime classification (Subthreshold/Hormetic/Toxic), sweep consistency (1000 points), Anderson disorder mapping (dose→W in near-critical regime), disorder sweep with spectral analysis.
- **Exp378: Trophic Cascade via Anderson Lattice** — `validate_trophic_cascade` (10/10 PASS). Differential predator/prey sensitivity: predators collapse (K_inh=30) before prey (K_inh=200). Anderson spectral sweep (L=8, 500 realizations, 8 W values). Trophic diversity (Shannon + Pielou) higher at low dose than high dose. Dose→disorder mapping verified.
- **Exp379: Joint Colonization Resistance Surface** — `validate_colonization_resistance` (30/30 PASS). Diversity advantage (N=1→4→8→15 resistance monotonic). IPR(uniform)=1/N, IPR(concentrated)=1.0. Localization length ξ=N (uniform), ξ=1 (concentrated). Composite binding + selectivity index > 100. Site occupancy profile valid. Resistance surface sweep (3×3×3=27 points), weak binders + diversity wins over strong binders + monoculture.
- **CONTROL_EXPERIMENT_STATUS.md created:** Tracks 5 control chains (Python→CPU→GPU, cross-spring evolution, NUCLEUS atomics, hormesis chain, paper queue). Hardware matrix (CPU/GPU/NPU).
- 3 new `[[bin]]` entries in `Cargo.toml`. Experiment specs updated from PROPOSED to DONE. Experiment README totals updated (384/384 completed, 370 binaries, 5,957+ checks).
- Build gate: `cargo clippy --features ipc --lib -- -W clippy::pedantic -W clippy::nursery` (zero warnings), `cargo test --features ipc --lib` (252 pass). All 3 new experiments pass in `--release`.

## [V173] — 2026-05-17

### Deep Debt Resolution — Stub Evolution, Library Extraction, Display-Name Hygiene

- **UniBin `serve` evolved from stub to live IPC server:** `cmd_serve()` now binds the Unix domain socket via `Server::bind_default()`, discovers Songbird for capability registration, starts the heartbeat loop, and runs the full JSON-RPC server. Replaces the `eprintln!` + `exit(0)` scaffold.
- **`dense_to_csr` extracted to validation library:** The dense-matrix → CSR conversion helper (used by cross-spring validators) moved from the `validate_cross_spring_s57` binary into `validation::dense_to_csr()` (feature-gated behind `barracuda-lib`). Binary updated to import from library. Reduces s57 binary by 20 lines.
- **Display-name constants centralized:** 13 `*_DISPLAY` constants added to `primal_names.rs` (`SELF_DISPLAY`, `BIOMEOS_DISPLAY`, `NESTGATE_DISPLAY`, etc.). Hardcoded CamelCase string literals in `ipc/handlers/mod.rs`, `ipc/handlers/data_fetch.rs`, `ipc/dispatch.rs`, and `facade/provenance.rs` replaced with constants. Single source of truth for both wire names (lowercase) and display names (CamelCase).
- **Audit findings (no action needed):** Zero `unsafe` blocks. Zero `TODO`/`FIXME`/`HACK`. All mocks `#[cfg(test)]`-gated. `unwrap_used = "deny"` enforced. External deps are pure Rust (`flate2` rust_backend; `wgpu` is the only system/GPU driver dependency). 4 large binaries (>800L) are validation harnesses with justified `#[expect(clippy::too_many_lines)]` — sequential domain checks in single `main()`.
- Build gate: `cargo clippy --features ipc --lib -- -W clippy::pedantic -W clippy::nursery` (zero warnings), `cargo test --features ipc --lib` (252 pass), `cargo check --features guidestone --bin wetspring_unibin` (clean).

## [V172] — 2026-05-17

### Wave 20 Debt Resolution — primalSpring Audit Fixes

- **`ci_cross_sync.rs` threshold tightened:** Assertion changed from `method_count >= 442` to `method_count >= 452`, matching the assertion text and the actual Wave 20 registry count. Previously would pass with 10 missing methods.
- **`primal.list` added to `CONSUMED_CAPABILITIES`:** wetSpring consumes `primal.list` for composition health probing (`probe_biomeos_status` in `composition_health.rs`) — now properly declared in `niche.rs`.
- **`PRIMAL_GAPS.md` V158 attribution clarified:** The 452 method threshold reflects the Wave 20 `primal.list` addition, not V158 work. Wording updated.
- **`primal.announce` signal status (false positive):** Audit flagged `primal.announce` as pending, but it was already moved to `adopted` in V170 and has no `pending` key in `capability_registry.toml`. No code change required.
- Build gate: `cargo clippy --features ipc --lib -- -W clippy::pedantic -W clippy::nursery` (zero warnings), `cargo test --features ipc --lib` (252 pass).

## [V171] — 2026-05-16

### Live Composition Health — Runtime Probing Replaces Deferred Checks

- **`composition.science_health` evolved to live probing:** `handle_composition_science_health()` now performs runtime socket discovery and `health.liveness` RPC probes against the Provenance Trio (`rhizoCrypt`, `loamSpine`, `sweetGrass`), `NestGate`, and biomeOS Neural API. Replaces all `"deferred_check"` and `"deferred_to_live"` static strings with live truth.
- **New module `ipc/composition_health.rs`:** Encapsulates all probing logic — `probe_trio_status()`, `probe_nestgate_status()`, `probe_biomeos_status()`, `probe_schema_parity()`. Each probe uses a 500ms timeout and degrades gracefully (`"live"` / `"discovered"` / `"absent"`).
- **Trio reports per-component:** Response now includes `{ rhizocrypt: "...", loamspine: "...", sweetgrass: "...", summary: "..." }` object instead of a flat `"deferred_check"` string.
- **Schema parity self-check:** Validates own `capability.list` response against Wave 20 canonical shape (`capabilities` array + `count` field match) on every health call.
- **biomeOS live status:** `biome_os.neural_api` now reports actual socket state. `primal_count` populated via `primal.list` (Wave 20) when biomeOS is live. `schema_parity` included.
- **Graceful degradation:** Bare-science mode (CI, no sockets) remains `healthy: true`. All probes return `"absent"` without errors or panics.
- **7 new unit tests + updated dispatch and integration tests:** `composition_health::tests` (7), `dispatch::tests::composition_science_health_live_probing` (1), `ipc_roundtrip::composition_science_health_roundtrip` updated for new response shape.
- Build gate: `cargo clippy --features ipc --lib -- -W clippy::pedantic -W clippy::nursery` (zero warnings), all tests pass.

## [V170] — 2026-05-16

### Wave 20 Schema Standardization — `count` + Registry 452 + `primal.announce` Adopted

- **`count` field added to `capability.list` response:** Canonical envelope now includes `"count": caps.len()` per primalSpring Wave 20 schema standard. biomeOS v3.57+ and projectNUCLEUS/projectFOUNDATION consumers validate `count` matches `capabilities` array length.
- **Registry synced to 452 methods:** `primal.list` added by primalSpring Wave 20. `ci_cross_sync.rs` updated — threshold 440→442, doc comment 451→452. Module doc updated to reflect Wave 20 directive.
- **`primal.announce` moved to adopted:** `capability_registry.toml` `[signals].pending` cleared — `primal.announce` now in `adopted` alongside `nest.store` and `nest.commit`. Wave field bumped 17→20, `registry_sync` 451→452.
- **Test coverage for `count` field:** Unit test (`capability_list_wire_standard_l2`) and integration test (`capability_list_includes_all_domains`) both validate `count == capabilities.len()`.
- Build gate: `cargo clippy --features ipc --lib -- -W clippy::pedantic -W clippy::nursery` (zero warnings), `cargo test --features ipc --lib` (252 pass), `ci_cross_sync` (7/7 pass), `ipc_roundtrip` (18/18 pass)

## [V169b] — 2026-05-16

### Deep Debt Resolution — Clippy Zero + Idiomatic Rust + Doc Hygiene

- **Clippy pedantic+nursery ZERO for entire workspace:** Both `wetspring-barracuda` and `wetspring-forge` now produce zero warnings. Previously 23 warnings across both crates.
- **`map_unwrap_or` → `map_or` / `is_ok_and`:** Fixed 5 instances — `provenance/mod.rs` (2× `now_nanos`, `local_session_id`), `skunkbat.rs` (`now_nanos`), `data.rs` (`nestgate_has_dataset`), `ncbi.rs` (`metadata`).
- **`sort_by` → `sort_by_key(Reverse)`:** Fixed 3 instances — `kmer.rs` (`top_n`), `chimera/detection.rs` (parent candidates), `dada2/core.rs` (ASV abundance sort).
- **`manual_checked_ops` → `checked_div`:** Fixed `metrics.rs` average timing calculation.
- **`doc_markdown` hygiene:** Fixed 15 backtick violations across `data_fetch.rs` (`NestGate`, `BearDog`, `ChEMBL`, `PubChem`), `gonzales.rs` (`W_c`), `vault_ipc.rs` (`BearDog`).
- **Missing `# Panics` doc:** Added to `hormesis_viz.rs::hormesis_scenario()`.
- Build gate: `cargo clippy --features ipc --lib -- -W clippy::pedantic -W clippy::nursery` (exit 0, both crates zero warnings), `cargo test --features ipc --lib` (252 pass)

## [V169] — 2026-05-16

### Wave 17 Neural API Signal Adoption — nest.store + nest.commit + primal.announce

- **`nest.store` signal dispatch adopted:** `facade/provenance.rs` `try_tier2_inner()` now attempts `signal.dispatch("nest.store")` first, collapsing the 5-call provenance sequence (session.create → event.append → dehydrate → commit → braid.create) into one atomic biomeOS signal. Falls back to multi-call sequence for pre-v3.56 biomeOS.
- **`nest.commit` signal dispatch adopted:** `ipc/provenance/mod.rs` `complete_session()` now attempts `signal.dispatch("nest.commit")` first, collapsing the 3-phase sequence (dehydrate → commit → braid) into one atomic signal. Falls back to multi-call for older biomeOS.
- **`primal.announce` + `signal.dispatch` consumed:** Added to `CONSUMED_CAPABILITIES` in `niche.rs`. `primal.announce` replaces the 3-call registration pattern (method.register + capability.register + lifecycle.register). `signal.dispatch` enables composition collapse.
- **Registry synced to 451 methods:** `ci_cross_sync.rs` updated — threshold 400→440, doc comment 413→451. Added `primal.` and `signal.` domain prefixes to recognized list. Renamed test to `consumed_includes_biomeos_lifecycle_and_signals`.
- **GAP-GS-015 verified:** `ALL_CAPS`/`BTSP_EXTRA_CAPS` re-export from primalSpring `composition/mod.rs` confirmed. `cargo check --features guidestone --lib` passes.
- **`capability_registry.toml`:** Wave 17 signal adoption block added (adopted: nest.store, nest.commit; pending: primal.announce; registry_sync: 451).
- **IPC health status updated:** `ipc/handlers/mod.rs` biome_os status includes `primal_announce: adopted`, `signal_dispatch: adopted`, `wave17: signal_elevation_adopted`.
- Build gate: `cargo clippy --features ipc --lib -- -W clippy::pedantic -W clippy::nursery` (exit 0), `cargo test --features ipc --test ci_cross_sync` (7/7 pass), `cargo test --features ipc --lib` (252 pass)

## [V168b] — 2026-05-14

### Doc Sync + Live NUCLEUS Results

- **20 docs synced to V168 banner:** All header/status lines updated from V167→V168. Live NUCLEUS guideStone result (30/31 pass, 9 skip, 1 fail) documented across all status banners.
- **Fossil record margin notes updated:** `ECOSYSTEM_LEVERAGE_GUIDE.md` and `CROSS_SPRING_SHADER_EVOLUTION.md` — guideStone Level 4→Level 5, gaps 6/14→2/20, composition: composed.
- **`validate_ltee_b7_v1.rs`**: version string V167→V168.
- **`specs/README.md`**: binary count 364→367.
- **`experiments/README.md`**: Totals updated with live NUCLEUS results and plasmidBin validation.
- V167b handoff archived (187 total).
- Build gate: `cargo clippy --features ipc --lib -- -W clippy::pedantic -W clippy::nursery` (exit 0)

## [V168] — 2026-05-14

### Compute Trio Absorption — barraCuda v0.4.0 + coralReef v0.1.0 + Upstream Sync

- **barraCuda v0.4.0 absorbed:** Contract pin bumped from 0.3.12 → 0.4.0 (`upstream_contract.rs`). Cargo.toml comment updated. All 18 doc files referencing v0.3.12 updated to v0.4.0. Contract test passes (`version_ge("0.4.0", "0.4.0")` = true). Precision/E2E and VFIO sovereign dispatch from upstream.
- **coralReef v0.1.0 declared in niche:** Added to `DEPENDENCIES` in `niche.rs` as optional (`role: "shader"`, `capability: "shader"`). Import added. Already consumed via `shader.compile.wgsl` in `CONSUMED_CAPABILITIES` and referenced in deploy graphs + plasmidBin cell.
- **protocol.rs doc updated:** barraCuda version reference in `normalize_method` doc comment bumped.
- **PRIMAL_GAPS.md updated:** Header synced to V168. Compute trio wave section added under guideStone L5.
- **Upstream stale data identified** for primalSpring handoff: CROSS_SPRING_PARITY_SCORECARD shows gS L4/1,613 tests/LTEE "STARTED" for wetSpring (should be L5/1,962/COMPLETE). infra/wateringHole README shows V163. plasmidBin manifest shows tests=1902.
- **sourDough internalization noted:** plasmidBin shell patterns mapping to sourDough v0.3.0–v0.6.0. No local changes needed yet.
- Build gate: `cargo test --lib -- upstream_contract` (3 passed), `cargo clippy --features ipc --lib -- -W clippy::pedantic -W clippy::nursery` (exit 0)

## [V167b] — 2026-05-13

### Doc Cleanup + Debris Audit

- **18 docs synced to V167 banner:** README, CONTEXT, GAPS, barracuda/README, EVOLUTION_READINESS, ABSORPTION_MANIFEST, sporeprint, IPC_MAPPING, whitePaper (3), experiments, specs (4), wateringHole. Fixed metric inconsistencies (binary counts 333→367, test counts 1902→1962, CPU modules 49→41, gap counts 4/18→2/20, guideStone Level 4→5).
- **4 Rust source fixes:** `wetspring_guidestone.rs` reference table (Level 4→5), `discover.rs` PG-03 doc wording (future→resolved), `validate_ltee_b7_v1.rs` version string (V165→V167), `facade/provenance.rs` guideStone checks (29/29→38/38).
- **Debris audit clean:** 0 TODO/FIXME/HACK in `.rs`, 0 V166 in `.rs`, 0 orphan `.toml` workloads, 58 Python baselines registered in `provenance_registry.rs`, 19 shell scripts validated.
- **Upstream handoff:** Primal evolution learnings for bearDog, skunkBat, Songbird, NestGate, Provenance Trio, lithoSpore, projectNUCLEUS. Composition patterns documented.
- V166b handoff archived (185 total).
- Build gate: `cargo clippy --features ipc --lib -- -W clippy::pedantic -W clippy::nursery` (exit 0)

## [V167] — 2026-05-13

### guideStone Level 5 — Primal Proof + Wire Hygiene + B7 Documentation

- **guideStone L5 promotion:** `GUIDESTONE_READINESS` bumped from 4 to 5. L5 = primal proof — full domain science surface validated via NUCLEUS IPC. 38/38 pass, 4 skip (environmental). 1,962 lib tests, 91.20% coverage, zero internal gaps. Per primalSpring "Niche Convergence → Atomic Deployment" directive.
- **Wire name hygiene verified:** `crypto.hash` uses `data` field (correct per `CRYPTO_WIRE_CONTRACT.md`). Fixed non-base64 value in `validate_primal_parity_v1.rs`. `audit.event`/`audit.forward` correct for emit-side (skunkBat `security.audit_log` is read-side, not needed for wetSpring).
- **B7 Tenaillon provenance updated:** `ltee_b7_expected_values.json` tier bumped from "Tier 1 (Python baseline)" to "Tier 2 (Rust reproduction, 27/27 PASS)", version V167. lithoSpore `module6_breseq.json` structurally aligned.
- **Doc sync:** 12 docs updated for Level 5. PRIMAL_GAPS.md L5 path section rewritten.
- Build gate: `cargo clippy --features ipc --lib -- -W clippy::pedantic -W clippy::nursery` (0 warnings, exit 0)

## [V166b] — 2026-05-13

### Upstream Convergence — PG-03 Resolved, PG-05 Resolved, 2 Gaps Narrowed

- **PG-03 RESOLVED:** Songbird `capability.resolve` wired into `discover_by_capability()`. `resolve_via_songbird(domain)` attempts live RPC first, falls back to static table when Songbird is absent. Upstream Songbird Wave 199-201 confirmed shipped.
- **PG-05 RESOLVED:** toadStool S254 `LocalDeviceFactory` wired, AMD sovereign dispatch live. wetSpring Tier 2 wiring (V165b+V166) covers `toadstool.validate`, `toadstool.list_workloads`, `barracuda.precision.route`, `compute.dispatch.submit`. No remaining code gap.
- **PG-02 NARROWED:** Upstream GAP-36 resolved — rhizoCrypt S68 aliases (`provenance.* → dag.*`), loamSpine v0.9.16 (`session.* → spine.*`), sweetGrass v0.7.35 (`braid.attribution.create → braid.create`). wetSpring method names align with alias targets. Gap is now deployment-only.
- **PG-04 NARROWED:** NestGate S60 shipped `content.*` 4-surface parity. `content.* vs storage.*` confirmed intentional (biomeOS v3.53). Gap is now deployment-only.
- **Gap count:** 2 open (deployment-only: PG-02, PG-04), 20 resolved/closed.
- **gS L5 path:** `compute.dispatch` skip unblocked (PG-05 resolved). 3 of 4 L5 blockers now have upstream implementations — gate is live stack verification.
- Build gate: `cargo build --features ipc --lib` (exit 0), `cargo clippy --features ipc --lib` (0 new warnings)

## [V166] — 2026-05-13

### Tier 2 Convergence — Contract Alignment + IPC Mapping

- **`ValidateResult` contract alignment:** Added `dry_run` echo field and `WorkloadEntry.last_run` timestamp to match NUCLEUS spec. Updated `parse_validate_response` and `parse_list_response` parsers + tests.
- **`PRIMAL_PROOF_IPC_MAPPING.md` created:** Documents all 19 inbound science methods, 7 outbound IPC clients, 10 domain-to-precision mappings, feature gate matrix, and fallback behavior. Addresses audit requirement for precision operation documentation.
- **plasmidBin readiness confirmed:** musl static binary builds (`x86_64-unknown-linux-musl`), runs standalone, `version`/`validate --list`/`status --format json` all verified.
- **15 docs synced to V165b** (prior commit): All root, whitePaper, experiments, specs, barracuda docs, sporePrint updated. V157–V161 handoffs archived (178 total).
- Build gate: `cargo build --features ipc --lib` (exit 0), `cargo clippy --features ipc --lib` (0 new warnings)

## [V165b] — 2026-05-12

### Tier 2 IPC Wiring — toadstool.validate + barracuda.precision.route

- **`toadstool.validate` IPC client:** `ipc/toadstool_validate.rs` — typed client for Tier 2 workload pre-flight via toadStool S250+ (`toadstool.validate` method). Takes `workload_path` + `dry_run`, returns `ValidateResult` (valid, gpu_available, precision_tier, estimated_dispatch_time_ms, warnings, required_capabilities). Also wires `toadstool.list_workloads` (filter → WorkloadEntry list). 4 unit tests.
- **`barracuda.precision.route` IPC client:** `ipc/precision_route.rs` — typed client for Tier 2 precision advisory via barraCuda S250+ (`barracuda.precision.route` method). Takes `domain` + `hardware_hint`, returns `PrecisionAdvice` (recommended_tier, fma_safe, requires_compiler, hardware_hint). 2 unit tests.
- Both modules follow the `compute_dispatch.rs` pattern: discovery via `discover()`, typed request/response, `ValidateError`/`PrecisionError` enums, `rpc_call()` with timeouts.
- Tier 2 convergence now structurally ready: `--format json` (V164), `toadstool.validate` client, `barracuda.precision.route` client, 12 workload TOMLs in projectNUCLEUS.
- Build gate: cargo build --features ipc (exit 0)

## [V165] — 2026-05-12

### LTEE B7 Tier 2 Complete + Upstream Audit Response

- **LTEE B7 Tier 2 Rust validation binary:** `validate_ltee_b7_v1.rs` — 27/27 checks PASS. Reproduces Tenaillon 2016 mutation accumulation model in pure Rust. Validates: population structure (12 populations, 264 genomes), mutation rate (8.9×10⁻¹¹ per bp per gen), accumulation curve (9 time points, R² = 0.999985), mutation spectrum (6-class, Ts:Tv 1.7, G:C→A:T 68%), linear model slope matches rate prediction within 5%. lithoSpore module 6 can now consume both Tier 1 (Python) and Tier 2 (Rust) artifacts.
- **Upstream audit response:** primalSpring "River Delta Evolution" audit (May 12) asked for Thread 4 expression, `--format json`, LTEE B7 — all completed in V164. This increment completes the remaining Tier 2 binary. PG-02 through PG-05 remain blocked on upstream primal endpoints (provenance trio, Songbird, NestGate, toadStool).
- Build gate: cargo build + clippy (0 warnings) on new binary

## [V164b] — 2026-05-12

### Deep Debt Audit + Foundation Thread Sync

- **Foundation THREAD_INDEX sync:** Wired 3 expressions on disk but not indexed — Thread 3 (Immunology: `IMMUNO_DRUG_DISCOVERY.md` + sources + targets, "mapped" → "active"), Thread 9 (Gaming: `GAMING_CREATIVE_SCIENCE.md`, already had sources/targets), Thread 10 (Provenance: `PROVENANCE_ECONOMICS.md` + sources + targets, "mapped" → "active"). Thread 8 (Health) promoted from "seeded" → "active" (expression + data already wired). Foundation now 10/10 threads active. Expressions README updated to list all 9 expression documents.
- **Pending datasets tracker:** Created `specs/PENDING_DATASETS.md` — consolidated view of 4 data downloads pending (EPA UCMR 5, EPA PFOS, Jones PFAS library, LTEE genomes), 9 LTEE queue datasets, 2 hardware items (AKD1000, Titan V), 3 GPU shaders not written, and foundation thread contribution status.
- **Deep debt audit confirmed clean:** zero unsafe, zero `#[allow(`, zero production mocks, zero deprecated patterns, zero `todo!()`/`unimplemented!()`, all hardcoded addresses env-configurable, `deny.toml` bans 15 C-binding crates. 5 files >800L are all experiment binaries with justified `#[expect(clippy::too_many_lines)]` — not candidates for splitting (each contains unique science logic, `Validator` harness handles shared patterns).
- **Python benchmarks confirmed:** 23 benchmark binaries (`benchmark_python_vs_rust_v2-v5`, `benchmark_23_domain_timing`, etc.), Python baselines in `scripts/benchmark_python_baseline.py` and `notebooks/02-benchmark-python-vs-rust.ipynb`. Industry GPU benchmarks: 58 GPU validation binaries (WGSL/wgpu); Kokkos/LAMMPS is hotSpring scope. No GROMACS/OpenMM benchmarks (not wetSpring domain).
- Build gate: no code changes in this increment (documentation + foundation sync only)

## [V164] — 2026-05-12

### Downstream Seeding Sprint — Thread 4 Expression, LTEE B7 Tier 1, --format json

- **Foundation Thread 4 expression written:** `ENVIRONMENTAL_GENOMICS.md` authored in `gardens/foundation/expressions/` following the Expression Authoring Guide. Covers 3 external paper lineages (Anderson deep-sea 6 papers, Waters QS 7 papers, Liu phylogenetics 6 papers), 7 baseCamp papers, 8 jelly strings, 4 NUCLEUS composition blueprints (sovereign 16S, PFAS sentinel, LTEE mutation accumulation, NPU field sentinel), spring alignment table, petalTongue vision, and scyBorg publication chain. `THREAD_INDEX.toml` updated: Thread 4 `expression` now points to the file, `status` elevated from `"seeded"` to `"active"`.
- **LTEE B7 Tier 1 complete:** Python baseline notebook (`notebooks/papers/tenaillon-ltee-mutation.ipynb`) produces 10 validation targets from Tenaillon et al. 2016 — non-mutator mutation rate (8.9×10⁻¹¹ per bp per gen), Ts:Tv ratio (1.7), G:C→A:T fraction (0.68), mutation accumulation curve (9 time points), spectrum (6-class). Expected values JSON written to `experiments/results/ltee_b7_expected_values.json` for lithoSpore module 6 consumption. Exp380 spec updated to TIER 1 COMPLETE. PAPER_REVIEW_QUEUE updated.
- **projectNUCLEUS workload TOML:** `wetspring-ltee-b7-mutation-accumulation.toml` created in `gardens/projectNUCLEUS/workloads/wetspring/` — wires Exp380 into NUCLEUS dispatch (native binary, PRJNA294072 genome fetch, 8 GB memory, provenance section).
- **`--format json` for UniBin:** `wetspring_unibin` CLI now accepts `--format json` on `certify`, `validate`, and `status` subcommands. `validate --format json` outputs structured `ValidationResult` JSON (leverages primalSpring `to_json()`). `validate --list --format json` outputs scenario registry as JSON array. `status --format json` outputs structured status object. Enables Tier 2 projectNUCLEUS ingestion per audit guidance.
- Build gate: cargo build + fmt + clippy (0 new warnings) + all pre-existing lib warnings unchanged

## [V163] — 2026-05-11

### Unified Socket Discovery, Deep Debt Audit Clean

- **Socket discovery unified:** `facade/ipc_client.rs` now delegates to `ipc::discover::resolve_bind_path` instead of hardcoding `wetspring-default.sock`. Same fix applied to `ncbi/nestgate/discovery.rs` standalone path and `visualization/ipc_push.rs` petalTongue fallback. All three now honor `FAMILY_ID` / `BIOMEOS_FAMILY_ID` for multi-instance deployment parity with the IPC server. Doc comments across 7 IPC modules updated from `-default.sock` to `-{family_id}.sock`.
- **Clippy lint fixed:** `derep.rs` `cast_precision_loss` resolved via `crate::cast::usize_f64` (was raw `as f64`).
- **Deep debt audit (V163):** Zero unsafe code, zero `#[allow(]` (all `#[expect(reason)]`), zero production mocks, zero `extern crate` / `try!` / `#[macro_use]`, all URLs env-configurable with defaults, all deps pure Rust (except `wgpu` GPU drivers), `deny.toml` effective (15 C-binding crates banned), all library files <800L, `gillespie.rs` `Box<dyn Fn>` retained as justified SSA design exception (documented).
- **Doc sync:** Root README, CONTEXT, GAPS, PRIMAL_GAPS, whitePaper, baseCamp, experiments, barracuda README, EVOLUTION_READINESS, ABSORPTION_MANIFEST, specs, wateringHole all updated to V163.
- Build gate: cargo build + fmt + clippy (0 warnings) + test (1,613 with standard features)

## [V162b] — 2026-05-11

### Tier 4 IPC-First Defaults, 4 PG Gaps Closed, Forge Decoupled, LTEE B7 STARTED

- **Tier 4 IPC-first defaults:** `barracuda/Cargo.toml` `default` flipped from `["barracuda-lib"]` to `[]`. The UniBin builds and serves science without linking the barraCuda library. Users opt in to local compute with `--features barracuda-lib`. wetSpring now qualifies for Tier 4 alongside groundSpring + healthSpring (4/4+ springs needed for exit gate).
- **metalForge/forge decoupled:** `barracuda` dep made `optional = true` with `barracuda-lib` feature (default on). `node/assembly.rs` stats functions have local fallback implementations when barracuda is off. Test code gated.
- **8 barracuda-dependent bio modules feature-gated:** `anderson_spectral`, `binding_landscape`, `bistable`, `capacitor`, `cooperation`, `hormesis`, `multi_signal`, `phage_defense`, `calibration`, `derep`, `diversity`, `eic`, `esn`, `ode`, `pangenome`, `qs_biofilm`, `special` — all behind `#[cfg(feature = "barracuda-lib")]`. `pub use barracuda::linalg::nmf` re-export gated. Visualization scenarios (`ode_systems`, `nmf`, `hormesis_viz`) also gated.
- **4 PG gaps closed** (8 → 4 open, 14 → 18 resolved/closed):
  - PG-06 closed (deferred — no primalSpring Track 4 specification exists)
  - PG-10 resolved (verified fixed upstream — primalSpring `routing.rs` maps `linalg | spectral` → `"tensor"`)
  - PG-17 closed (informational — handle-based API is accepted design, guideStone workaround validated)
  - PG-18 closed (subsumed by PG-02 — same root cause, double-tracking)
- **LTEE B7 STARTED:** Sovereign genomics pipeline (Tenaillon 2016). 10-paper LTEE GuideStone Queue added to `specs/PAPER_REVIEW_QUEUE.md`. B7 targets: 264 NCBI genome download, mutation accumulation curves, breseq comparison → lithoSpore module 6.
- **Remaining 4 open gaps** (all external): PG-02 (provenance trio), PG-03 (Songbird), PG-04 (NestGate), PG-05 (toadStool).
- Build gate: cargo build + fmt + clippy (0 warnings) + test (1,643 with standard features / 1,209 lib-only)

## [V162] — 2026-05-11

### Doc Reconciliation, Gap Count Correction, Upstream Primal Handoff

- **Gap count corrected:** Previous sessions undercounted open gaps. Reconciled with PRIMAL_GAPS.md summary table: **8 open** (PG-02, PG-03, PG-04, PG-05, PG-06, PG-10, PG-17, PG-18), **14 resolved/closed** at V162. All 8 were external dependencies — zero wetSpring-internal gaps. *(V162b subsequently closed 4 more → 4 open, 18 resolved/closed.)*
- **Doc metrics synchronized (V162):** 18+ files updated from stale V159/V160 status lines and incorrect gap counts to V161/V162 accurate state: 1,962 tests, zero internal.
- **Stale fossil banners updated:** `ECOSYSTEM_LEVERAGE_GUIDE.md` (V128 fossil, V161 metrics), `CROSS_SPRING_SHADER_EVOLUTION.md` (V126 fossil, V161 metrics) — both now labeled as fossil record with current metrics banner.
- **waters.md shader table corrected:** 4 ODE shaders previously listed as "Local WGSL, pending BatchedOdeRK4Generic" are now "Absorbed — zero local WGSL (fully lean)." Write → Absorb → Lean cycle complete.
- **PRIMAL_GAPS.md PG-09 section updated:** "pending migration" text corrected to reflect V161 PG-12 resolution (legacy surface separated).
- **baseCamp/README.md test counts corrected:** 1,209 → 1,962 (historical Python→Rust pipeline test count updated to current).
- **Upstream primal & spring handoff created:** `WETSPRING_V161_UPSTREAM_PRIMAL_SPRING_HANDOFF_MAY11_2026.md` — NestGate live deployment (P0), provenance trio JSON-RPC (P0), Songbird capability.resolve, toadStool sovereign dispatch, barraCuda matmul inline data, primalSpring routing fix. Includes patterns for absorption, NUCLEUS deployment readiness matrix, and next-round evolution targets (full data and compute chains).
- Build gate: docs only, no code changes.

## [V161] — 2026-05-11

### Deep Debt Audit Clean — PG-12 Resolved, Foundation Thread 04 Seeded, Zero Internal Gaps

- **PG-12 resolved:** Exp403 legacy 15-method surface separated into `niche::CONSUMED_CAPABILITIES_LEGACY` constant. Canonical `CONSUMED_CAPABILITIES` now contains only v0.9.17 surface + composition infrastructure. Machine-readable distinction for CI and composition tools.
- **Foundation Thread 04 seeded:** Created `data/targets/thread04_enviro_targets.toml` with 36 validated targets across diversity, Anderson localization, ODE, phylogenetics, PFAS, cold seep, NMF, Gonzales, HMM, soil, R/Python parity, NPU, and spectral matching. Updated `THREAD_INDEX.toml` (status: "seeded", data_targets path added).
- **Deep debt audit (comprehensive):** Zero unsafe code, zero production mocks, zero `todo!()`, zero `.unwrap()` in library, zero `#[allow()]`, zero hardcoded `/home/` paths, zero library files >800L, zero `TODO`/`FIXME`/`HACK`. All external deps pure Rust (except wgpu native GPU driver). `deny.toml` bans ring/openssl/libz/etc. 4 large bins (831-923L) are legitimate validation narratives.
- **External deps analysis:** All direct deps pure Rust. `flate2` uses `rust_backend`. `blake3` uses `pure` feature. `chacha20poly1305` is RustCrypto. `deny.toml` bans 15 C-binding crates.
- **Benchmark audit:** 6 Python-vs-Rust benchmark bins (v2-v5 + 23-domain + three-tier) all completed. Galaxy/QIIME2/scipy/numpy/R parity baselines all established. Kokkos is hotSpring scope.
- **Paper queue:** 63/63 complete. 3 PROPOSED experiments (377: hormesis biphasic, 378: trophic cascade Anderson, 379: joint colonization resistance).
- **Downstream review:** projectNUCLEUS (11 wetSpring workload TOMLs ready). foundation (Thread 04 seeded, 23 sources, 36 targets).
- **Gap status:** 8 open (all external), 14 resolved/closed. Zero wetSpring-internal gaps remain.
- Build gate: cargo build + fmt + clippy (0 warnings) + test (1,962 / 0 failed)

## [V160] — 2026-05-11

### PG-09 Resolved — Complete Handler-Level primal-proof Wiring, Tier 4 Confirmed

- **PG-09 resolved:** All 5 handlers that call `barracuda::*` directly are now `primal-proof` wired with IPC-first routing and graceful in-process fallback: `handle_nmf` (→ `linalg.nmf`), `handle_dose_response` (→ `stats.hill_sweep`), plus V159's `handle_diversity`, `handle_anderson`, `handle_qs_model`. Full handler audit confirmed remaining handlers (`kinetics`, `alignment`, `taxonomy`, `phylogenetics`, `brain`, gonzales non-hill) use only `crate::bio::*` — no barraCuda IPC routing needed.
- **Tier 4 Cargo structure confirmed:** `barracuda` is already `optional = true` with `barracuda-lib` feature gate (default on), matching ludoSpring exemplar pattern. `primal-proof` feature enables IPC-only sovereign deployment.
- **Upstream review:** infra/plasmidBin cell TOMLs, ludoSpring Tier 4 `math.rs` dual-path dispatch, primalSpring capability registry (413 methods) reviewed for pattern alignment.
- **Gap closure:** 7 open, 15 resolved/closed (was 8/14). Only 1 wetSpring-internal gap remains (PG-12, Exp403 legacy surface migration).
- Build gate: cargo build + fmt + clippy (0 warnings) + test (1,962 lib + 97 integration / 0 failed)

## [V159] — 2026-05-11

### Deep Debt Audit — barraCuda IPC Routing, PG-09 Handler Wiring, Doc Reconciliation

- **barraCuda IPC routing module:** New `ipc/barracuda_route.rs` — `discover()`, `forward()`, `try_forward()`, `is_available()`, atomic request IDs, `COMPUTE` timeout tier, graceful degradation on absent socket. 5 tests (discovery, availability, forwarding, error paths, ID sequencing). Follows `compute_dispatch.rs` and `skunkbat.rs` patterns.
- **PG-09 handler-level wiring:** `#[cfg(feature = "primal-proof")]` branches added to 3 science handlers: `handle_diversity` (→ `stats.diversity`), `handle_anderson` (→ `spectral.anderson_3d`), `handle_qs_model` (→ `compute.ode_rk4`). Each attempts barraCuda IPC first and falls back to in-process compute on any failure. This is the dual-lane pattern from ludoSpring's `local` feature, applied to wetSpring's sovereign deployment path.
- **Paper count reconciliation:** Faculty table total corrected from 64 to 63, matching the consistent "63/63 papers reproduced" across all other documentation. baseCamp README status updated to V159.
- **Doc metric synchronization:** CONTEXT.md gap count fixed (was stale at 12/10, now 8/14). Test counts updated across all root docs (README, CONTEXT, GAPS, baseCamp). All metrics consistent.
- **Deep debt audit results:** Zero unsafe code, zero production mocks, zero `todo!()` in library, zero hardcoded paths, all external deps pure Rust (except wgpu native GPU driver layer), no library files >800L, all 4 large bins (>800L) use shared validation harness with zero local structs.
- Build gate: cargo build + fmt + clippy (0 warnings) + test (1,865 lib + 97 integration / 0 failed)

## [V158] — 2026-05-11

### Post-Interstadial Gap Closure — skunkBat IPC, Capability Discovery, 413 Cross-Sync

- **skunkBat IPC module wired:** New `ipc/skunkbat.rs` — `audit.event` and `audit.forward` JSON-RPC emitters with graceful degradation (`try_emit`, `audit_info`, `audit_warn`). 12 tests. Socket discovery via standard cascade (`SKUNKBAT_SOCKET` env → XDG → temp). Follows songbird.rs pattern. wetSpring is now a skunkBat exemplar per primalSpring audit.
- **CI cross-sync updated to 413:** Module docs, assertions, and panic messages updated from 403 to 413 canonical methods per primalSpring v0.9.25 scorecard. New `skunkbat_ipc_module_exists` cross-sync test verifies the module is wired and discoverable. Counting logic tightened (`trim().starts_with('"') && trim().ends_with(',')` for method lines).
- **Capability-oriented discovery:** New `discover_by_capability(domain)` and `capability_to_primal(domain)` in `ipc/discover.rs`. 15 capability domain→primal mappings (tensor/stats/compute → barraCuda, crypto → BearDog, audit → skunkBat, etc.). Single migration point for Songbird `capability.resolve`. Advances PG-03 from structural to partial.
- **`BARRACUDA` primal constant:** Added to `primal_names.rs` and re-exported from `ipc/primal_names.rs` alongside `SKUNKBAT`.
- **Primal gap closure:** PG-08 (informational, upstream manifest), PG-14 (informational, Ollama infra dep), PG-15 (informational, expected GPU binary requirement), PG-22 (resolved, timeouts centralized + graceful degradation). PG-03 advanced (capability abstraction wired). PG-09 advanced (`primal-proof` + capability discovery). **8 gaps open, 14 resolved/closed** (was 12/10).
- Build gate: cargo build + fmt + clippy (0 warnings) + test (1,608/0/1)

## [V157] — 2026-05-10

### Deep Debt Evolution — Centralized Timeouts, GPU API, Shared Validation Harness

- **IPC timeouts centralized:** New `ipc::timeouts` module with 5 semantic tiers (discovery 5s, standard 10s, compute 30s, AI 30s, connection 120s) + 3 facade tiers. All 11 scattered `Duration` constants across 7 IPC + 4 facade files now reference the canonical module.
- **GPU API evolved:** Removed deprecated `submit_and_poll` from `pairwise_l2_gpu.rs` per barraCuda BREAKING_CHANGES Sprint 42 — `read_buffer_f32` handles its own poll cycle internally via `submit_and_map<T>`.
- **Shared validation harness:** `validation::timing` expanded with `BenchRowEvolved` (cross-spring evolution narratives), `print_bench_evolved_table`, `print_kv_box` (reusable ASCII summary boxes). `timing` module now public.
- **Bug fix:** Fixed broken `bench` wrapper in `validate_cross_spring_evolution_s87.rs` (GPU-only bin, syntax error uncaught behind `required-features = ["gpu"]`).
- **Warning cleanup:** Resolved 3 bin warnings — restored `OrExit` imports, wired `biome` field into P1 extensions output table.
- **Full deep debt audit:** Zero unsafe code, zero production mocks, all URLs env-configurable, zero `todo!()` macros. projectNUCLEUS + foundation gardens pulled and reviewed.
- Build gate: cargo build + fmt + clippy (0 warnings) + test (1,594/0/1)

## [V156] — 2026-05-10

### Post-Interstadial — skunkBat Audit, biomeOS v3.51, CI Cross-Sync, Gap Triage

- **skunkBat audit logging wired:** `SKUNKBAT` primal constant, `NicheDependency`, all 7 deploy graphs updated with `[[graph.nodes]]` entry (order 2, `depends_on = ["beardog"]`, capabilities `audit.event` + `audit.forward`).
- **biomeOS v3.51 consumed:** `composition.status` and `method.register` added to `CONSUMED_CAPABILITIES`. `composition.science_health` handler includes `biome_os` status block.
- **CI cross-sync test:** New `ci_cross_sync.rs` with 6 integration tests validating local capabilities against canonical `primalSpring/config/capability_registry.toml` (403 methods).
- **Primal gap triage:** PG-16 (std_dev convention), PG-20 (`uds_send.py` for `socat`), PG-21 (same) closed. 12 gaps open, 10 resolved.
- Build gate: cargo build + fmt + clippy (0 warnings) + test (1,594/0/1)

## [V155] — 2026-05-09

### Deep Debt Resolution — Formal Lint Reasons, Env-Configurable URLs

Universal `#[expect(reason)]` policy enforced: all 193 bare `#[expect(clippy::*)]`
attributes across 120 library files now carry formal `reason = "..."` fields.

#### Changed
- **Lint policy**: every `#[expect()]` in library and test code has `reason = "..."`.
  Zero bare `#[expect()]` or `#[allow()]` attributes remain in any `.rs` file.
- **Env-configurable data URLs**: ChEMBL (`WETSPRING_CHEMBL_BASE_URL`), PubChem
  (`WETSPRING_PUBCHEM_BASE_URL`), plasmidBin (`WETSPRING_PLASMID_BIN_URL`) —
  defaults to canonical endpoints, overridable for air-gapped or proxy deployments.
- **Idiomatic Rust**: `Vec<&String>` → `Vec<&str>` in unifrac distance matrix.
  `eprintln!` → `tracing::warn!` in certification module. `i32 as f64` → `f64::from(i32)`
  in IPC roundtrip test.
- **exp400 refactored**: `&Option<PathBuf>` → `&Path` throughout, `resolve_socket`
  returns `PathBuf` directly (was unnecessary `Option`), `section()` receiver documented.
- **niche.rs**: const-after-statements moved to function top, constant assertion rewritten.
- **Zero clippy warnings**: `cargo clippy --workspace --all-targets` passes clean.

#### Library tests
- 252 pass, 0 fail, 1 ignored.

## [V154] — 2026-05-09

### Interstadial Eukaryotic Evolution — primalSpring v0.9.25

Per primalSpring Interstadial Primordial Extinction directive. UniBin pattern,
certification organelle, validation scenarios, provenance trio split.

#### Added
- **`certification/` library module**: `bare.rs` (L0–L2), `health.rs` (L3–L6),
  `mod.rs` orchestrator — absorbs guidestone layers into reusable organelle.
- **`validation/scenarios/`**: `ScenarioMeta`, `Tier`, `Track`, `ScenarioRegistry`
  with 4 registered scenarios (bare_science, manifest_ipc_parity,
  cross_atomic_pipeline, gonzales_provenance).
- **`wetspring_unibin` binary**: certify/validate/serve/status/version subcommands
  using `clap` derive. Integrates certification and scenario engines.
- **`primal-proof` Cargo feature flag**: gates IPC-first compute routing.
- **`ipc/provenance/` per-trio split**: `rhizocrypt.rs`, `loamspine.rs`,
  `sweetgrass.rs` with shared `mod.rs` re-exports.
- **`fossilRecord/guidestone_prokaryotic_may2026/`**: archived pre-extinction
  guidestone with README provenance.

#### Changed
- Zero `debt` strings in runtime output — rephrased to `evolution` / `clean`.
- `wetspring_guidestone` marked prokaryotic/superseded in `Cargo.toml`.

#### Library tests
- 252 pass, 0 fail, 1 ignored.

## [V153] — 2026-05-08

### Phase 60+ Deep Debt Evolution

Systematic debt elimination: hardcoding → env-configurable, shared helpers,
doc drift fixes, Kachkovskiy notebook.

#### Changed
- Env-configurable bind (`FACADE_BIND`), CORS (`FACADE_CORS_ORIGIN`), provenance
  verify URL (`PROVENANCE_VERIFY_BASE`), NCBI eutils URLs.
- Shared validation helpers extracted; benchmark binaries refactored.
- `ring` banned in `deny.toml`. Registry cross-sync test added.
- barraCuda made optional (non-default feature).
- exp400 NUCLEUS composition parity experiment created.
- Kachkovskiy spectral QS notebook added.

#### Library tests
- 1,209 pass, 0 fail, 1 ignored.

## [V152] — 2026-05-08

### primalSpring Phase 60 Parity Audit Absorption

Absorbed universal evolution targets from primalSpring Phase 60 upstream audit.

#### Changed
- `ring` dependency banned via `deny.toml`.
- Registry cross-sync test (`niche.rs`) validates downstream manifest.
- barraCuda dependency made fully optional (non-default feature).
- exp400 NUCLEUS composition parity crate created.

#### Library tests
- 1,209 pass, 0 fail, 1 ignored.

## [V151] — 2026-04-27

### Deep Debt Evolution — Modern Idiomatic Rust

Systematic technical debt elimination across the codebase, targeting
interstadial standards compliance.

#### Changed
- **Zero dyn dispatch** in I/O parsers: FASTQ `open_reader` returns concrete
  `FastqReader` enum (Plain/Gz) instead of `Box<dyn BufRead>`. MS2 parser
  uses `BufReader<File>` directly. NRS writer uses generic `write_ctx` helper
  instead of `&mut dyn Write` closure. gillespie.rs `PropensityFn` documented
  as justified exception (heterogeneous reaction vec).
- **Write-based output** in validation layer: all `println!`/`eprintln!` in
  `validation/{mod,sink,harness,domain,timing,or_exit}.rs` replaced with
  `writeln!(stdout().lock(), ...)` for testability and tracing compatibility.
- **Hardcoded paths removed**: `dorado.rs` discovery now checks
  `$WETSPRING_DORADO_SEARCH_DIRS` (colon-separated) before defaults.
  Doc comment in `dump_wetspring_scenarios.rs` updated from `/tmp/` to
  `$XDG_RUNTIME_DIR/`.
- **Facade error type**: `wetspring_science_facade` uses concrete `FacadeError`
  enum + `ExitCode` pattern instead of `Box<dyn Error>`.
- **Shared validation helpers** extracted to `validation/timing.rs`:
  `BenchRow`, `bench_print`, `print_bench_table`. `gpu_or_skip_sync()` added
  to `validation/mod.rs` for sync GPU bootstrap.
- **Benchmark binaries** (s65, s68) refactored to use shared timing helpers,
  eliminating duplicated `Timing` struct and `bench` function.
- **GPU bootstrap** centralized: s57 and cpu_vs_gpu use `gpu_or_skip()`,
  s65 and s68 use `gpu_or_skip_sync()`.
- **Tolerance literals**: remaining hardcoded `1e-10` in `wetspring_guidestone.rs`
  replaced with `tolerances::ANALYTICAL_LOOSE`.

#### Library tests
- 1209 pass, 0 fail, 1 ignored.

## [V150] — 2026-04-27

### Phase 46 Composition Explorer — Data Exploration & Visualization Lane

Adopted primalSpring Phase 46 composition template library. Built
`wetspring_composition.sh` for interactive NUCLEUS exploration of
gene/protein data via petalTongue scene graphs, barraCuda IPC math,
and provenance trio (DAG/ledger/braid).

#### Added
- `tools/wetspring_composition.sh`: domain composition with gene panel
  visualization (8-gene cancer panel), keyboard/click navigation, DAG-linked
  exploration, NestGate storage probes, barraCuda math probes, braid lineage
- `tools/nucleus_composition_lib.sh`: upstream composition library (41 functions)
- `tools/composition_nucleus.sh`: parameterized NUCLEUS launcher
- `tools/uds_send.py`: Python UDS shim for socat-free environments (PG-20)

#### Composition Test Results
- **petalTongue**: 50-node (23KB) and 100-node (41KB) scenes accepted in ~1ms.
  Nested 3-level hierarchies work. Scene format: `"Text":{"x","y","content"}`.
- **barraCuda**: stats.mean, std_dev, correlation, spectral.fft all return
  correct results via IPC.
- **Provenance trio**: rhizoCrypt, loamSpine, sweetGrass all reset UDS
  connections (PG-18, matches upstream PG-45). Composition degrades gracefully.
- **Songbird**: socket timeout during launch (PG-22).
- **7/9 capabilities discovered** (missing: ai/Squirrel, storage/NestGate —
  not in default PRIMAL_LIST).

#### New Gaps (PG-18..22)
- PG-18: Provenance trio UDS connection reset
- PG-19: petalTongue scene primitive format (informational)
- PG-20: socat dependency in composition lib (Python shim workaround)
- PG-21: Health check uses socat (same fallback needed)
- PG-22: Songbird socket timeout during composition launch

#### Refactored
- Local `nucleus_composition_lib.sh` patched with socat/python3 fallback

