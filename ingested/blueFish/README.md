# blueFish

| | |
|---|---|
| **Version** | 0.1.0 (seed) |
| **Status** | Architectural draft — seed CLI only |
| **Rust files** | 1 (`src/main.rs`) |
| **MSRV** | 1.87 (edition 2024) |
| **License** | AGPL-3.0 |
| **Unsafe** | `#![forbid(unsafe_code)]` |
| **C deps** | Zero (ecoBin compliant) |
| **Bridge methods** | 0 designed, 6+ planned |
| **Primals consumed** | 10 domains planned (security, discovery, compute, math, storage, dag, lineage, attribution, viz, ai) |
| **Source spring** | wetSpring (Track 2 — PFAS analytical chemistry) |
| **Last validation** | wetSpring 40/40 checks (FindPFAS 17/17, EPA PFAS ML 14/14, MassBank 9/9) |

**A [sporeGarden](https://github.com/sporeGarden) project — sovereign PFAS analytical chemistry via composed primals.**

blueFish is not a spring. It is a standalone sporeGarden product that
composes deployed primals (genomeBins/ecoBins from `plasmidBin/`) into an
open, reproducible, provenance-tracked PFAS data pipeline via BYOB composition.
Its dual purpose:

1. **Build a real lab tool** — replace vendor-locked chromatography software
   (Chromeleon, MassHunter) with mzML → PFAS report processing, EPA 1633A QC,
   and visual peak review.
2. **Find every gap** — in chromatogram visualization, batch MS dispatch,
   regulatory provenance, and calibration curve fitting. Gaps feed back as
   evolution pressure on petalTongue, barraCuda, and the NUCLEUS composition
   patterns.

## Relationship to Siblings

| Product | Domain | Source Spring | Status |
|---------|--------|--------------|--------|
| **esotericWebb** | Narrative CRPG | ludoSpring | V6, 342 tests |
| **blueFish** | PFAS analytical chemistry | wetSpring | Seed (this) |
| **helixVision** | Genomics ETL | TBD | Planned |
| **initioChem** | Computational chemistry | hotSpring | Seed |

All sporeGarden products follow the same architectural pattern:
- Consume primals via JSON-RPC IPC (zero crate deps on springs)
- Discover capabilities via Songbird at runtime
- Degrade gracefully when primals are absent
- Feed gaps back into the ecosystem

## Architecture

blueFish sits atop the primal stack as a **PFAS analytical chemistry pipeline**.
It consumes primals via JSON-RPC IPC — zero Rust crate dependencies on any
spring. Primals are resolved from `plasmidBin/` or discovered via Songbird
at runtime.

```
Springs (science + experiments)  →  produce  →  primals (genomeBin/ecoBin)
                                                       ↓
                                               plasmidBin/ (deployment)
                                                       ↓
                                        blueFish discovers + composes via IPC
```

| Domain | Primal | Role | Status | IPC methods |
|--------|--------|------|--------|-------------|
| security | BearDog | Analytical report signing, data integrity | Planned | `crypto.sign`, `crypto.verify` |
| discovery | Songbird | Instrument-to-processing node routing | Planned | `capability.discover`, `capability.register` |
| compute | ToadStool | Batch MS feature extraction dispatch | Planned | `compute.dispatch.submit` |
| math | BarraCuda | Calibration curve fitting, statistics | Planned | `math.fit.calibration`, `math.stats` |
| storage | NestGate | Raw data + processed results archive | Planned | `storage.store`, `storage.retrieve` |
| dag | RhizoCrypt | Analysis session DAG | Planned | `dag.session.create`, `dag.event.append` |
| ledger | LoamSpine | Chain-of-custody certificates | Planned | `entry.append` |
| attribution | SweetGrass | Analyst attribution | Planned | `braid.create` |
| visualization | petalTongue | Chromatogram/spectrum QC overlays | Planned | `visualization.render.scene`, `interaction.poll` |
| ai | Squirrel | Compound identification assistance | Planned | `ai.query` |

## Science Domain

blueFish wraps wetSpring's validated PFAS pipeline:

- **FindPFAS detection:** 17/17 checks — PFAS identification from LC-MS/MS
- **EPA PFAS ML:** 14/14 checks — ML classification of PFAS compounds
- **MassBank spectral:** 9/9 checks — reference spectral library matching
- **Faculty contact:** A. Daniel Jones, PhD (MSU Biochemistry, Emeritus)
- **Key gap addressed:** EPA 1633A ion abundance ratio QC enforcement

The product binary orchestrates these — it does not re-implement instrument firmware.

## Graceful Degradation

| Tier | Requires | Capabilities |
|------|----------|-------------|
| 1 (standalone) | Nothing | mzML → PFAS report (text/CSV, local processing) |
| 2 (compute) | toadStool + barraCuda | GPU batch processing of large sample sets |
| 3 (storage) | + NestGate | Persistent archive, cross-session querying |
| 4 (provenance) | + trio | Full chain-of-custody (sample → analysis → report) |
| 5 (viz) | + petalTongue | Interactive chromatogram/spectrum QC overlays |
| 6 (full) | + Squirrel | AI compound identification, federation |

## Quick Start

```bash
cargo build --release
./target/release/bluefish status
./target/release/bluefish capabilities
./target/release/bluefish ingest path/to/sample.mzML

# Full NUCLEUS (future):
biomeos deploy --graph graphs/bluefish_full.toml
```

## Directory Structure

```
blueFish/
├── README.md              # This file
├── Cargo.toml             # Workspace definition
├── deny.toml              # ecoBin C-dep bans
├── LICENSE                # AGPL-3.0
├── domain/                # Faculty domain expertise
│   └── JONES_DOMAIN_EXPERTISE_MAY2026.md
├── graphs/                # biomeOS deploy graphs (6 tiers)
│   ├── bluefish_tower.toml
│   ├── bluefish_compute.toml
│   ├── bluefish_storage.toml
│   ├── bluefish_provenance.toml
│   ├── bluefish_viz.toml
│   └── bluefish_full.toml
├── niches/                # biomeOS niche YAML
│   └── bluefish.yaml
├── specs/                 # Product specifications
│   └── PRODUCT_SPEC.md   # Composition contract, evolution roadmap
└── src/                   # Product source
    ├── Cargo.toml
    └── main.rs
```

## Upstream Specification

The full product narrative lives in the gen4 whitepaper:
`infra/whitePaper/gen4/products/BLUEFISH.md`

The spring owns the science; the garden owns the product.

## References

- [sporeGarden org](https://github.com/sporeGarden)
- Remote: `git@github.com:sporeGarden/blueFish.git`
- Source spring: `ecoPrimals/springs/wetSpring/` (Track 2)
- Faculty expertise: `domain/JONES_DOMAIN_EXPERTISE_MAY2026.md`
- Product doc: `infra/whitePaper/gen4/products/BLUEFISH.md`
- initioChem (reference pattern): `gardens/initioChem/`
- esotericWebb (reference pattern): `gardens/esotericWebb/`
