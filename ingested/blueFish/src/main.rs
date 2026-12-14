// SPDX-License-Identifier: AGPL-3.0-or-later

#![forbid(unsafe_code)]

use clap::Parser;
use std::io::{BufRead, BufReader};

#[derive(Parser)]
#[command(name = "bluefish", version, about = "Sovereign PFAS analytical chemistry pipeline")]
enum Cli {
    /// Display product version and composition status
    Status,
    /// List available capabilities at current degradation tier
    Capabilities,
    /// Import mzML from instrument export (Tier 1 — local read only)
    Ingest {
        /// Path to mzML file
        mzml_path: std::path::PathBuf,
    },
}

fn main() {
    tracing_subscriber::fmt::init();

    let cli = Cli::parse();

    match cli {
        Cli::Status => {
            println!("blueFish v{}", env!("CARGO_PKG_VERSION"));
            println!("Status: seed (pre-alpha)");
            println!("Tier: 1 (standalone — no primals discovered)");
            println!();
            println!("Source spring: wetSpring (Track 2)");
            println!("Validation: 40/40 PFAS checks (FindPFAS 17/17, EPA ML 14/14, MassBank 9/9)");
            println!("Faculty contact: A. Daniel Jones, PhD (MSU Biochemistry)");
            println!("Composition: not yet wired");
        }
        Cli::Capabilities => {
            println!("Tier 1 capabilities (standalone, no NUCLEUS):");
            println!("  pfas.sample.ingest     — import mzML/CDF from instrument export");
            println!("  pfas.mrm.process       — MRM targeted analysis (seed: path validation only)");
            println!("  pfas.peak.integrate    — automated peak detection + integration (planned)");
            println!("  pfas.qc.validate       — EPA 1633A QC compliance (planned)");
            println!("  pfas.report.generate   — consolidated report output (planned)");
            println!("  pfas.untargeted.screen — untargeted PFAS screening (planned)");
            println!();
            println!("Tier 2+ requires NUCLEUS primals (toadStool, barraCuda, petalTongue)");
            println!("Deploy: biomeos deploy --graph graphs/bluefish_full.toml");
        }
        Cli::Ingest { mzml_path } => {
            if !mzml_path.exists() {
                eprintln!("Error: mzML file not found: {}", mzml_path.display());
                std::process::exit(1);
            }
            let file = match std::fs::File::open(&mzml_path) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("Error: cannot open {}: {e}", mzml_path.display());
                    std::process::exit(1);
                }
            };
            let reader = BufReader::new(file);
            let first_line = reader.lines().next();
            match first_line {
                Some(Ok(line)) if line.trim_start().starts_with("<?xml") || line.contains("mzML") => {
                    let size = std::fs::metadata(&mzml_path).map(|m| m.len()).unwrap_or(0);
                    println!("mzML ingest (seed): {}", mzml_path.display());
                    println!("  format: XML/mzML header detected");
                    println!("  size_bytes: {size}");
                    println!("  status: accepted for future pipeline (composition not wired)");
                }
                Some(Ok(line)) => {
                    eprintln!("Warning: file may not be mzML (first line: {line:.80})");
                    println!("Path registered: {}", mzml_path.display());
                }
                Some(Err(e)) => {
                    eprintln!("Error reading file: {e}");
                    std::process::exit(1);
                }
                None => {
                    eprintln!("Error: empty file");
                    std::process::exit(1);
                }
            }
        }
    }
}
