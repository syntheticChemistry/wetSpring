# blueFish — Product Specification

**Version:** 0.1.0 (seed)
**Status:** Architectural draft — composition contract defined
**Pattern:** sporeGarden gen4 (BYOB, PrimalBridge, graceful degradation)
**Domain:** PFAS analytical chemistry — mass spectrometry ETL
**Remote:** git@github.com:sporeGarden/blueFish.git

---

## Product Identity

| Field | Value |
|-------|-------|
| **Name** | blueFish |
| **Org** | [sporeGarden](https://github.com/sporeGarden) |
| **Source spring** | wetSpring (Track 2 — PFAS detection) |
| **Domain** | Environmental/analytical chemistry, LC-MS/MS |
| **Audience** | Analytical chemists running PFAS analysis (EPA SOPs) |
| **Faculty contact** | A. Daniel Jones, PhD (MSU Biochemistry, Emeritus) |
| **Complements** | helixVision (genomics), initioChem (CompChem), esotericWebb (CRPG) |
| **Pattern analog** | helixVision : genomics :: blueFish : analytical chemistry ETL |

## What It Does

A sovereign PFAS data pipeline:

1. Ingest raw instrument data (mzML, CDF) without Chromeleon/MassHunter lock-in
2. Run MRM targeted analysis (~100 chromatograms per sample)
3. Integrate peaks with visual QC (the Progenesis QI gap — via petalTongue)
4. Enforce EPA 1633A QC (ion abundance ratios, LOQ, retention time)
5. Generate provenance-sealed analytical reports
6. Screen untargeted PFAS via NIST reference matching

## Why It Exists

The science is validated (wetSpring 40/40 checks).
Jones confirmed the open-source gap: MZmine/MS-DIAL/XCMS have unacceptable
failure rates; Progenesis QI had visual QC but is obsolete. No tool enforces
1633A ion abundance ratio checks. blueFish makes validated wetSpring science
deployable on sovereign lab hardware.

---

## Composition Contract

| Property | Value |
|----------|-------|
| **Particle profile** | neutron-heavy (data pipeline, I/O-dominated) |
| **Mixed atomic** | tower + compute node |
| **Bonding** | ionic lease (batch sessions) + covalent (provenance) |
| **Degradation** | 6 tiers (standalone → compute → storage → provenance → viz → full) |

## Deploy Graphs

Six tiered graphs in `graphs/`:

| Graph | Tier | What it enables |
|-------|------|-----------------|
| `bluefish_tower.toml` | 1 | Secure transport, signed analytical reports |
| `bluefish_compute.toml` | 2 | Batch MS processing, feature extraction |
| `bluefish_storage.toml` | 3 | Persistent raw data + results archive |
| `bluefish_provenance.toml` | 4 | Sample chain-of-custody (trio) |
| `bluefish_viz.toml` | 5 | Chromatogram/spectrum QC overlays |
| `bluefish_full.toml` | 6 | AI identification + full composition |

## Science Validation (wetSpring Track 2)

| Capability | Checks | Status |
|-----------|--------|--------|
| FindPFAS detection | 17/17 | PASS |
| EPA PFAS ML | 14/14 | PASS |
| MassBank spectral | 9/9 | PASS |
| **Total** | **40/40** | PASS |

## Jones Domain Gaps (Targets)

Documented in `domain/JONES_DOMAIN_EXPERTISE_MAY2026.md`:

1. **Ion abundance ratio QC** — EPA 1633A checks most labs skip
2. **LOQ reporting** — never report sub-LOQ as equal to LOQ
3. **Visual QC** — open tools lack data quality review UI
4. **Low failure rate** — replace MZmine/MS-DIAL/XCMS unacceptable rates

## Evolution Roadmap

| Phase | Target | Blocks On |
|-------|--------|-----------|
| 0.2 | mzML ingest + text PFAS report (standalone) | wetSpring algorithm port |
| 0.4 | MRM batch processing + peak integration | toadStool dispatch |
| 0.6 | EPA 1633A QC automation | 1633A ratio spec parse |
| 0.8 | Chromatogram QC overlays | petalTongue LinePlot/Spectrum |
| 1.0 | Provenance-sealed reports + federation | trio + biomeOS nucleus ingest |

## Upstream Dependencies

| What | Owner | Status |
|------|-------|--------|
| wetSpring Track 2 algorithms | wetSpring | 40/40 validated |
| petalTongue chromatogram channels | petalTongue | Specified in viz graph |
| barraCuda calibration fitting | barraCuda | Planned |
| biomeOS `nucleus ingest` CLI | biomeOS | NC-1 gate |

## References

- Product narrative: `infra/whitePaper/gen4/products/BLUEFISH.md`
- Faculty expertise: `domain/JONES_DOMAIN_EXPERTISE_MAY2026.md`
- initioChem pattern: `gardens/initioChem/`
- esotericWebb pattern: `gardens/esotericWebb/`
- Science source: `springs/wetSpring/` (Track 2)
