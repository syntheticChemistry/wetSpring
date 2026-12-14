//! UC19 / UC20 — call wetSpring DADA2 denoise and UniFrac. No second implementation.
//!
//! ```text
//! cargo build --release --example uc19_uc20 --features barracuda-lib
//! uc19_uc20 <reads.fastq>
//! ```

use std::collections::HashMap;
use std::path::Path;
use std::process::ExitCode;

use wetspring_barracuda::bio::dada2::{Dada2Params, denoise};
use wetspring_barracuda::bio::derep::{DerepSort, dereplicate};
use wetspring_barracuda::bio::unifrac::{unifrac_distance_matrix, PhyloTree};
use wetspring_barracuda::io::fastq::{for_each_record, FastqRecord};

fn main() -> ExitCode {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("capability_unavailable: pass a FASTQ path");
        return ExitCode::from(2);
    };
    match prove(Path::new(&path)) {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("capability_unavailable: {e}");
            ExitCode::from(2)
        }
    }
}

fn prove(path: &Path) -> Result<String, String> {
    let mut records = Vec::new();
    for_each_record(path, |rec| {
        records.push(FastqRecord {
            id: rec.id.to_owned(),
            sequence: rec.sequence.to_vec(),
            quality: rec.quality.to_vec(),
        });
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    if records.is_empty() {
        return Err("FASTQ contained no records".to_owned());
    }

    let (uniques, _) = dereplicate(&records, DerepSort::Abundance, 1);
    let (asvs, stats) = denoise(&uniques, &Dada2Params::default());
    if stats.output_asvs == 0 || stats.output_reads != stats.input_reads {
        return Err(format!(
            "DADA2 did not conserve reads: asvs={} in={} out={}",
            stats.output_asvs, stats.input_reads, stats.output_reads
        ));
    }

    let tree = PhyloTree::from_newick("((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);");
    let pond = bucket(&asvs);
    let mut soil: HashMap<String, f64> = HashMap::new();
    soil.insert("D".to_owned(), 1.0);
    if pond.contains_key("D") && pond.len() == 1 {
        soil.insert("A".to_owned(), 1.0);
        soil.remove("D");
    }
    let mut samples = HashMap::new();
    samples.insert("pond".to_owned(), pond.clone());
    samples.insert("pond_copy".to_owned(), pond);
    samples.insert("soil".to_owned(), soil);
    let matrix = unifrac_distance_matrix(&tree, &samples, false);
    let identical = pair(&matrix.sample_ids, &matrix.condensed, "pond", "pond_copy")?;
    let disjoint = pair(&matrix.sample_ids, &matrix.condensed, "pond", "soil")?;
    if identical > 1e-9 || disjoint <= identical {
        return Err(format!("UniFrac identical={identical} disjoint={disjoint}"));
    }

    let shown = path.display().to_string().replace('\\', "/");
    Ok(format!(
        "{{\"ok\":true,\"engine\":\"wetspring-barracuda\",\"fixture\":\"{shown}\",\"uc19\":{{\"status\":\"covered\",\"input_reads\":{},\"output_asvs\":{},\"output_reads\":{},\"iterations\":{}}},\"uc20\":{{\"status\":\"covered\",\"identical\":{identical},\"disjoint\":{disjoint},\"weighted\":false}}}}",
        stats.input_reads,
        stats.output_asvs,
        stats.output_reads,
        stats.iterations
    ))
}

fn bucket(asvs: &[wetspring_barracuda::bio::dada2::Asv]) -> HashMap<String, f64> {
    let labels = ["A", "B", "C"];
    let mut out = HashMap::new();
    for (i, asv) in asvs.iter().enumerate() {
        let label = labels[i.min(labels.len() - 1)];
        *out.entry(label.to_owned()).or_insert(0.0) += asv.abundance as f64;
    }
    out
}

fn pair(ids: &[String], condensed: &[f64], a: &str, b: &str) -> Result<f64, String> {
    let ia = ids.iter().position(|s| s == a).ok_or_else(|| format!("missing {a}"))?;
    let ib = ids.iter().position(|s| s == b).ok_or_else(|| format!("missing {b}"))?;
    let (lo, hi) = if ia < ib { (ia, ib) } else { (ib, ia) };
    let mut idx = 0usize;
    for i in 1..ids.len() {
        for j in 0..i {
            if i == hi && j == lo {
                return condensed.get(idx).copied().ok_or_else(|| "condensed short".to_owned());
            }
            idx += 1;
        }
    }
    Err("pair not in matrix".to_owned())
}
