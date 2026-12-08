//! `data-beans mcp` driven over stdio, as an agent's client drives it: a
//! small backend is built, read through the tools, and derived from, and a
//! write onto an existing file is refused.

// The binary needs `tui`.
#![cfg(all(feature = "mcp", feature = "tui"))]

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const EXE: &str = env!("CARGO_BIN_EXE_data-beans");

struct Client {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next: u64,
}

impl Client {
    /// A server keeping no watch folder (none in the real runtime dir).
    fn start(dir: &Path) -> Self {
        Self::start_with(dir, &[("LEGUME_MCP_WATCH", Path::new("off"))])
    }

    fn start_with(dir: &Path, env: &[(&str, &Path)]) -> Self {
        let mut child = Command::new(EXE)
            .arg("mcp")
            .current_dir(dir)
            .envs(env.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
            next: 0,
        }
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.next += 1;
        let id = self.next;
        let msg = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        writeln!(self.stdin, "{msg}").unwrap();
        loop {
            let mut line = String::new();
            assert!(
                self.stdout.read_line(&mut line).unwrap() > 0,
                "server closed"
            );
            let v: Value = serde_json::from_str(&line).unwrap();
            if v["id"] == json!(id) {
                return v;
            }
        }
    }

    /// A tool's result: its structured content, or its error text.
    fn call(&mut self, name: &str, args: Value) -> Result<Value, String> {
        let r = self.request("tools/call", json!({ "name": name, "arguments": args }));
        let r = &r["result"];
        if r["isError"] == json!(true) {
            Err(r["content"][0]["text"].as_str().unwrap().to_string())
        } else {
            Ok(r["structuredContent"].clone())
        }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The backend `<out>.zarr.zip` in `dir`, of the MatrixMarket text `mtx`
/// with the row and column names given one a line.
fn from_mtx(dir: &Path, mtx: &str, rows: &str, cols: &str, out: &str) {
    std::fs::write(dir.join("m.mtx"), mtx).unwrap();
    std::fs::write(dir.join("rows.tsv"), rows).unwrap();
    std::fs::write(dir.join("cols.tsv"), cols).unwrap();
    let status = Command::new(EXE)
        .args([
            "from-mtx", "m.mtx", "-r", "rows.tsv", "-c", "cols.tsv", "-o", out,
        ])
        .current_dir(dir)
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert!(status.success());
}

/// A 6 x 4 backend `base.zarr.zip` in `dir`: rows MT-CO1, MT-ND1, G2..G5;
/// row i is non-zero in column (i mod 4), with count i + 1.
fn backend(dir: &Path) {
    let mut mtx = String::from("%%MatrixMarket matrix coordinate integer general\n6 4 6\n");
    for i in 0..6 {
        mtx += &format!("{} {} {}\n", i + 1, i % 4 + 1, i + 1);
    }
    from_mtx(
        dir,
        &mtx,
        "MT-CO1\nMT-ND1\nG2\nG3\nG4\nG5\n",
        "C0\nC1\nC2\nC3\n",
        "base",
    );
}

/// A 60 x 120 backend `peaks.zarr.zip` in `dir` whose cells per gene have
/// two peaks: genes 0..30 are in every cell, gene 30 + g in the three cells
/// from 4g on. Each cell holds 30 or 31 genes, one peak.
fn two_peaked_genes(dir: &Path) {
    let (common, rare, cells) = (30, 30, 120);
    let mut entries = String::new();
    for c in 0..cells {
        for g in 0..common {
            entries += &format!("{} {} 1\n", g + 1, c + 1);
        }
    }
    for g in 0..rare {
        for c in 4 * g..4 * g + 3 {
            entries += &format!("{} {} 1\n", common + g + 1, c + 1);
        }
    }
    let genes = common + rare;
    let nnz = common * cells + rare * 3;
    let mtx = format!(
        "%%MatrixMarket matrix coordinate integer general\n{genes} {cells} {nnz}\n{entries}"
    );
    let names = |n: usize, p: &str| (0..n).map(|i| format!("{p}{i}\n")).collect::<String>();
    from_mtx(dir, &mtx, &names(genes, "G"), &names(cells, "C"), "peaks");
}

/// A server in a fresh directory holding the `backend` fixture, past its
/// handshake.
fn setup() -> (tempfile::TempDir, Client) {
    let dir = tempfile::tempdir().unwrap();
    backend(dir.path());
    let mut c = Client::start(dir.path());
    c.request("initialize", json!({ "protocolVersion": "2025-06-18" }));
    (dir, c)
}

#[test]
fn tools_read_derive_and_refuse_to_replace() {
    let dir = tempfile::tempdir().unwrap();
    backend(dir.path());
    let mut c = Client::start(dir.path());

    let init = c.request("initialize", json!({ "protocolVersion": "2025-06-18" }));
    assert_eq!(init["result"]["serverInfo"]["name"], "data-beans");
    let tools = c.request("tools/list", json!({}));
    let names: Vec<&str> = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"statistics") && !names.contains(&"squeeze"));

    let info = c.call("info", json!({ "data": "base.zarr.zip" })).unwrap();
    assert_eq!(info["rows"], 6);
    assert_eq!(info["columns"], 4);
    assert_eq!(info["nonzeros"], 6);

    let mt = c
        .call(
            "names",
            json!({ "data": "base.zarr.zip", "axis": "rows", "pattern": "^mt-" }),
        )
        .unwrap();
    assert_eq!(mt["matched"], 2);
    assert_eq!(mt["names"][1], json!({ "index": 1, "name": "MT-ND1" }));

    // Row tot is i + 1: G5 (6) tops it, MT-CO1 (1) is last.
    let stat = c
        .call(
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "sort_by": "tot", "limit": 1 }),
        )
        .unwrap();
    assert_eq!(stat["count"], 6);
    assert_eq!(stat["top"][0]["name"], "G5");
    assert_eq!(stat["quantiles"]["tot"]["min"], 1.0);

    let vals = c
        .call(
            "values",
            json!({ "data": "base.zarr.zip", "axis": "rows", "names": ["G4"] }),
        )
        .unwrap();
    // G4 is row 4: count 5 in column C0, the only line kept.
    assert_eq!(vals["kept"], 1);
    assert_eq!(vals["values"][0], json!({ "column_name": "C0", "G4": 5.0 }));

    let sub = c
        .call(
            "subset",
            json!({ "data": "base.zarr.zip", "axis": "rows", "names": ["MT-CO1", "G2"], "out": "sub" }),
        )
        .unwrap();
    assert!(sub["written"].as_str().unwrap().ends_with("sub.zarr.zip"));
    assert_eq!(sub["info"]["rows"], 2);

    let again = c.call(
        "subset",
        json!({ "data": "base.zarr.zip", "axis": "rows", "names": ["G3"], "out": "sub" }),
    );
    assert!(again.unwrap_err().contains("not replacing"));

    let dirout = c
        .call(
            "convert",
            json!({ "data": "base.zarr.zip", "out": "copy.zarr" }),
        )
        .unwrap();
    assert!(dir.path().join("copy.zarr").is_dir());
    assert_eq!(dirout["info"]["nonzeros"], 6);

    let merged = c
        .call(
            "merge",
            json!({ "data": ["base.zarr.zip", "copy.zarr"], "out": "both" }),
        )
        .unwrap();
    assert!(dir.path().join("both.zarr.zip").exists());
    assert_eq!(merged["info"]["columns"], 8);
    let mismatched = c.call(
        "merge",
        json!({ "data": ["base.zarr.zip", "sub.zarr.zip"], "out": "x" }),
    );
    assert!(mismatched.unwrap_err().contains("other row names"));

    // `out` is the only way to name an output.
    let refused = c.call(
        "import",
        json!({ "command": "from-mtx", "input": "m.mtx", "out": "y", "options": ["--output=z"] }),
    );
    assert!(refused.unwrap_err().contains("not taken"));
    // Nor hidden in a cluster of short options.
    let refused = c.call(
        "import",
        json!({ "command": "from-mtx", "input": "m.mtx", "out": "y", "options": ["-Io"] }),
    );
    assert!(refused.unwrap_err().contains("apart from its value"));
    assert!(!dir.path().join("y.zarr.zip").exists());
}

#[test]
fn qc_figures_and_merge_on_common_rows() {
    let (dir, mut c) = setup();

    // C2 and C3 hold one entry each, under the near-empty floor of 2; C0
    // and C1 hold two, with MT-CO1 1 of 6 counts and MT-ND1 2 of 8.
    let dry = c.call("qc", json!({ "data": "base.zarr.zip" })).unwrap();
    assert_eq!(dry["cells"], 4);
    assert_eq!(dry["near_empty"], 2);
    assert_eq!(dry["cells_kept"], 2);
    // What it looked at, absolute, for the watcher's `o`.
    let looked = dry["data"].as_str().unwrap();
    assert!(
        Path::new(looked).is_absolute() && looked.ends_with("base.zarr.zip"),
        "{dry}"
    );
    assert!(dry.get("written").is_none());
    assert!(dry["mito_frac"]["median"].is_number());
    let kept = c
        .call(
            "qc",
            json!({ "data": "base.zarr.zip", "out": "kept", "report": "qc.tsv" }),
        )
        .unwrap();
    assert_eq!(kept["info"]["columns"], 2);
    assert!(dir.path().join("qc.tsv").exists());

    // The QC figure of a dry run, and the statistics figure, come back as
    // images and are kept where asked.
    for (tool, args, file) in [
        (
            "qc",
            json!({ "data": "base.zarr.zip", "figure": "qc.png" }),
            "qc.png",
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "figure": "genes.pdf" }),
            "genes.pdf",
        ),
    ] {
        let r = c.request("tools/call", json!({ "name": tool, "arguments": args }));
        let r = &r["result"];
        assert_eq!(r["isError"], false, "{r}");
        assert!(
            r["structuredContent"]["figure"]
                .as_str()
                .unwrap()
                .ends_with(file),
            "{r}"
        );
        assert!(dir.path().join(file).exists());
        let images: Vec<&Value> = r["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["type"] == "image")
            .collect();
        // A PDF is kept, not shown.
        assert_eq!(images.len(), usize::from(file.ends_with(".png")), "{r}");
        if let Some(image) = images.first() {
            assert_eq!(image["mimeType"], "image/png");
        }
    }

    let sub = c
        .call(
            "subset",
            json!({ "data": "base.zarr.zip", "axis": "rows", "names": ["G2", "MT-CO1"], "out": "sub" }),
        )
        .unwrap();
    assert_eq!(sub["info"]["rows"], 2);
    let merged = c
        .call(
            "merge",
            json!({ "data": ["base.zarr.zip", "sub.zarr.zip"], "out": "both", "common_rows": true }),
        )
        .unwrap();
    assert_eq!(merged["info"]["rows"], 2);
    assert_eq!(merged["info"]["columns"], 8);
    // Each batch keeps its two rows' entries: MT-CO1 (1) and G2 (3).
    assert_eq!(merged["info"]["nonzeros"], 4);
    assert!(merged["batches"]
        .as_str()
        .unwrap()
        .ends_with("both.batch.gz"));

    // qc pools the same two first, then decides on all eight cells; with
    // no floors, it keeps them all, labelled by batch.
    let pooled = c
        .call(
            "qc",
            json!({ "data": ["base.zarr.zip", "sub.zarr.zip"], "common_rows": true, "out": "pooled",
                    "min_cell_nnz": 0, "mad_on_genes": false, "mad_on_counts": false, "mito_pattern": "" }),
        )
        .unwrap();
    assert_eq!(pooled["cells"], 8, "{pooled}");
    assert_eq!(pooled["features"], 2, "{pooled}");
    let labels = dir.path().join("pooled.batch.gz");
    assert!(labels.exists(), "{pooled}");
}

/// `auto_cutoff` puts the gene rule at the trough of cells per gene; a
/// `feature_min_cells` of 0 given with it keeps every gene.
#[test]
fn auto_cutoff_sets_the_gene_rule_unless_one_is_given() {
    let (dir, mut c) = setup();
    two_peaked_genes(dir.path());
    // The cell rules are off, so the genes alone tell the two runs apart.
    let mut qc = |extra: Value| {
        let mut args = json!({
            "data": "peaks.zarr.zip", "auto_cutoff": true, "min_cell_nnz": 0,
            "mad_on_genes": false, "mad_on_counts": false, "mito_pattern": "",
        });
        args.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        c.call("qc", args).unwrap()
    };

    let at_trough = qc(json!({}));
    assert_eq!(at_trough["cells_kept"], 120, "{at_trough}");
    assert_eq!(at_trough["features"], 60, "{at_trough}");
    assert_eq!(at_trough["features_kept"], 30, "{at_trough}");

    let given = qc(json!({ "feature_min_cells": 0 }));
    assert_eq!(given["cells_kept"], 120, "{given}");
    assert_eq!(given["features_kept"], 60, "{given}");
}

#[test]
fn unnamed_outputs_go_to_the_results_folder_and_the_records() {
    let (dir, mut c) = setup();

    let imported = c
        .call(
            "import",
            json!({ "command": "from-mtx", "input": "m.mtx", "options": ["-r", "rows.tsv", "-c", "cols.tsv"], "source": "the test's fixture" }),
        )
        .unwrap();
    let path = imported["written"].as_str().unwrap();
    assert!(path.contains("/results/") && path.ends_with("m.imported.zarr.zip"));
    // A second unnamed output of the same kind takes the next free name.
    let first = c
        .call("subsample", json!({ "data": path, "cells": 2 }))
        .unwrap();
    let second = c
        .call("subsample", json!({ "data": path, "cells": 3 }))
        .unwrap();
    assert!(first["written"]
        .as_str()
        .unwrap()
        .ends_with("m.imported.subsample.zarr.zip"));
    assert!(second["written"]
        .as_str()
        .unwrap()
        .ends_with("m.imported.subsample-2.zarr.zip"));

    // A figure's number goes before its extension.
    for want in ["m.imported.qc.png", "m.imported.qc-2.png"] {
        let r = c
            .call("qc", json!({ "data": path, "figure": true }))
            .unwrap();
        assert!(r["figure"].as_str().unwrap().ends_with(want), "{r}");
    }

    let index = std::fs::read_to_string(dir.path().join("results/INDEX.tsv")).unwrap();
    assert!(index.contains("m.imported.subsample-2.zarr.zip"));
    let readme = std::fs::read_to_string(dir.path().join("data/README.md")).unwrap();
    assert!(readme.contains("the test's fixture"));
}

/// A server keeping no results folder shows the figure `true` asks for
/// without keeping it.
#[test]
fn a_figure_is_shown_where_no_results_folder_is_kept() {
    let dir = tempfile::tempdir().unwrap();
    backend(dir.path());
    let off = Path::new("off");
    let mut c = Client::start_with(
        dir.path(),
        &[("LEGUME_MCP_WATCH", off), ("LEGUME_MCP_RECORDS", off)],
    );
    c.request("initialize", json!({ "protocolVersion": "2025-06-18" }));
    for (tool, args) in [
        ("qc", json!({ "data": "base.zarr.zip", "figure": true })),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "figure": true }),
        ),
    ] {
        let r = c.request("tools/call", json!({ "name": tool, "arguments": args }));
        let r = &r["result"];
        assert_eq!(r["isError"], false, "{r}");
        assert!(r["structuredContent"].get("figure").is_none(), "{r}");
        let images = r["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["type"] == "image")
            .count();
        assert_eq!(images, 1, "{r}");
    }
    assert!(!dir.path().join("results").exists());
}

#[test]
fn a_write_in_the_background_returns_a_job_that_writes_it() {
    let (dir, mut c) = setup();
    let wait = |c: &mut Client, job: &Value| {
        let mut v = Value::Null;
        for _ in 0..10 {
            v = c
                .call("job_wait", json!({ "id": job, "seconds": 30 }))
                .unwrap();
            if v["state"] != "running" {
                break;
            }
        }
        assert_eq!(v["state"], "done", "{v}");
    };

    let started = c
        .call(
            "subset",
            json!({ "data": "base.zarr.zip", "axis": "rows", "pattern": "^G", "out": "genes", "background": true }),
        )
        .unwrap();
    assert!(
        started["job"].as_str().unwrap().starts_with("job-"),
        "{started}"
    );
    assert!(started.get("info").is_none());
    let written = started["written"].as_str().unwrap();
    assert!(written.ends_with("genes.zarr.zip"));
    wait(&mut c, &started["job"]);
    assert!(Path::new(written).exists());
    let info = c.call("info", json!({ "data": written })).unwrap();
    assert_eq!(info["rows"], 4, "{info}");

    // The names file outlives the call that wrote it.
    let named = c
        .call(
            "subset",
            json!({ "data": "base.zarr.zip", "axis": "rows", "names": ["G2", "G3"], "out": "named", "background": true }),
        )
        .unwrap();
    wait(&mut c, &named["job"]);
    let info = c.call("info", json!({ "data": named["written"] })).unwrap();
    assert_eq!(info["rows"], 2, "{info}");

    // Two jobs started together, unnamed, write two outputs.
    let jobs: Vec<Value> = ["^G", "^MT"]
        .map(|p| {
            c.call(
                "subset",
                json!({ "data": "base.zarr.zip", "axis": "rows", "pattern": p, "background": true }),
            )
            .unwrap()
        })
        .into();
    assert_ne!(jobs[0]["written"], jobs[1]["written"], "{jobs:?}");
    for j in &jobs {
        wait(&mut c, &j["job"]);
    }
    // And an output a job is writing is no one else's.
    let first = c
        .call(
            "subsample",
            json!({ "data": "base.zarr.zip", "cells": 2, "out": "drawn", "background": true }),
        )
        .unwrap();
    let again = c.call(
        "subsample",
        json!({ "data": "base.zarr.zip", "cells": 3, "out": "drawn" }),
    );
    wait(&mut c, &first["job"]);
    assert!(again.is_err(), "{again:?}");

    // Once a job has ended its name is no longer spoken for: what it wrote
    // names the next step, and an `out` named after it is free.
    let next = c
        .call(
            "subsample",
            json!({ "data": jobs[0]["written"], "cells": 2 }),
        )
        .unwrap();
    assert!(
        next["written"]
            .as_str()
            .unwrap()
            .ends_with("base.subset.subsample.zarr.zip"),
        "{next}"
    );
    let after = c
        .call(
            "subsample",
            json!({ "data": "base.zarr.zip", "cells": 2, "out": "genes.drawn" }),
        )
        .unwrap();
    assert_eq!(after["info"]["columns"], 2, "{after}");

    // Split's halves are named up front.
    let started = c
        .call(
            "split",
            json!({ "data": "base.zarr.zip", "test_frac": 0.5, "out": "cv", "background": true }),
        )
        .unwrap();
    let halves: Vec<&str> = started["written"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h.as_str().unwrap())
        .collect();
    assert_eq!(halves.len(), 2, "{started}");
    wait(&mut c, &started["job"]);
    assert!(halves.iter().all(|h| Path::new(h).exists()), "{halves:?}");

    // A job is a step of the session like any other.
    let day = std::fs::read_dir(dir.path().join("results"))
        .unwrap()
        .flatten()
        .find(|e| e.path().is_dir())
        .unwrap()
        .path();
    let script = std::fs::read_to_string(day.join("runall.sh")).unwrap();
    for made in ["genes.zarr.zip", "cv.train.zarr.zip"] {
        assert!(script.contains(&format!("-e {made} ]")), "{made}: {script}");
    }

    // A job has nothing to wait for: a dry run, or an import of nothing.
    let dry = c.call("qc", json!({ "data": "base.zarr.zip", "background": true }));
    assert!(dry.unwrap_err().contains("dry run"));
    // A dry run that writes its report runs as a job; what it printed (the
    // summary a call would return) is the job's output.
    let dry = c
        .call(
            "qc",
            json!({ "data": "base.zarr.zip", "report": "dry.tsv", "background": true }),
        )
        .unwrap();
    assert!(
        dry["written"][0].as_str().unwrap().ends_with("dry.tsv"),
        "{dry}"
    );
    assert!(
        dry["report"].as_str().unwrap().ends_with("dry.tsv"),
        "{dry}"
    );
    wait(&mut c, &dry["job"]);
    assert!(dir.path().join("dry.tsv").exists());

    // A quota per group, and the kept cells' labels beside the output.
    std::fs::write(dir.path().join("groups.batch"), "A\nA\nB\nB\n").unwrap();
    let drawn = c
        .call(
            "subsample",
            json!({ "data": "base.zarr.zip", "groups": "groups.batch", "per_group": 1, "out": "quota" }),
        )
        .unwrap();
    assert_eq!(drawn["info"]["columns"], 2, "{drawn}");
    assert!(
        drawn["batches"]
            .as_str()
            .unwrap()
            .ends_with("quota.batch.gz"),
        "{drawn}"
    );
    // Its own table is never replaced: here, named as the labels would be.
    let table = dir.path().join("again.batch.gz");
    {
        use std::io::Write;
        let mut gz = flate2::write::GzEncoder::new(
            std::fs::File::create(&table).unwrap(),
            flate2::Compression::default(),
        );
        gz.write_all(b"A\nA\nB\nB\n").unwrap();
        gz.finish().unwrap();
    }
    let before = std::fs::read(&table).unwrap();
    let r = c.call(
        "subsample",
        json!({ "data": "base.zarr.zip", "groups": "again.batch.gz", "per_group": 1, "out": "again" }),
    );
    let e = r.unwrap_err();
    assert!(e.contains("exists"), "{e}");
    assert_eq!(std::fs::read(&table).unwrap(), before);
    let r = c.call(
        "subsample",
        json!({ "data": "base.zarr.zip", "groups": "groups.batch", "cells": 2, "out": "both" }),
    );
    assert!(r.is_err(), "a pool-wide count and a quota: {r:?}");
    let missing = c.call(
        "import",
        json!({ "command": "from-mtx", "input": "missing.mtx", "source": "nowhere", "background": true }),
    );
    assert!(missing.unwrap_err().contains("does not exist"));
    assert!(!dir.path().join("data/README.md").exists());
}

/// What a call should come to.
enum Want {
    /// Not an error, and the check holds on its structured content.
    Ok(fn(&Value) -> bool),
    /// A tool error (not a protocol one) whose text has this in it.
    Refused(&'static str),
}

#[test]
fn every_tool_answers_or_refuses_as_it_should() {
    use Want::{Ok, Refused};
    let (dir, mut c) = setup();
    std::fs::write(dir.path().join("g.tsv"), "C0\tA\nC1\tA\nC2\tB\nC3\tB\n").unwrap();
    std::fs::write(dir.path().join("unnamed.tsv"), "X0\tA\n").unwrap();

    // Every schema is an object whose required keys are among its properties.
    let tools = c.request("tools/list", json!({}));
    for t in tools["result"]["tools"].as_array().unwrap() {
        let s = &t["inputSchema"];
        assert_eq!(s["type"], "object", "{}", t["name"]);
        for k in s["required"].as_array().into_iter().flatten() {
            assert!(
                s["properties"].get(k.as_str().unwrap()).is_some(),
                "{}: {k}",
                t["name"]
            );
        }
    }

    let cases: Vec<(&str, Value, Want)> = vec![
        (
            "info",
            json!({ "data": "missing.zarr.zip" }),
            Refused("failed"),
        ),
        ("info", json!({ "data": "-x" }), Refused("write it as ./-x")),
        (
            "list_contents",
            json!({ "file": "base.zarr.zip" }),
            Ok(|_| true),
        ),
        (
            "names",
            json!({ "data": "base.zarr.zip", "axis": "columns", "offset": 3, "limit": 5 }),
            Ok(|v| v["names"].as_array().unwrap().len() == 1),
        ),
        (
            "names",
            json!({ "data": "base.zarr.zip", "axis": "sideways" }),
            Refused("rows or columns"),
        ),
        (
            "names",
            json!({ "data": "base.zarr.zip", "axis": "rows", "pattern": "(" }),
            Refused("pattern"),
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "columns", "limit": 0 }),
            Ok(|v| v["top"].as_array().unwrap().len() == 1),
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "sort_by": "median" }),
            Refused("median"),
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "out": "s.parquet" }),
            Ok(|v| v["written"].as_str().unwrap().ends_with("s.parquet")),
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "out": "s.parquet" }),
            Refused("not replacing"),
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "groups": "g.tsv", "out": "g.parquet" }),
            Ok(|v| v["written"].as_str().unwrap().ends_with("g.parquet")),
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "groups": "g.tsv" }),
            Refused("give `out`"),
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "columns", "groups": "g.tsv", "out": "h.parquet" }),
            Refused("set `axis` to rows"),
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "delimiter": "@" }),
            Refused("goes with `groups`"),
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "groups": "g.tsv", "out": "h.parquet", "row_pattern": "^MT-" }),
            Refused("`row_pattern` does not go with `groups`"),
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "groups": "g.tsv", "out": "h.parquet", "delimiter": 1 }),
            Refused("delimiter"),
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "groups": "unnamed.tsv", "out": "h.parquet" }),
            Refused("no column"),
        ),
        (
            "statistics",
            json!({ "data": ["base.zarr.zip"], "axis": "rows", "groups": "g.tsv", "out": "h.parquet", "figure": false }),
            Ok(|v| v["written"].as_str().unwrap().ends_with("h.parquet")),
        ),
        (
            "values",
            json!({ "data": "base.zarr.zip", "axis": "rows", "indices": "0-100000000000" }),
            Refused("at most 100"),
        ),
        (
            "values",
            json!({ "data": "base.zarr.zip", "axis": "rows" }),
            Refused("one of them"),
        ),
        (
            "qc",
            json!({ "data": "base.zarr.zip", "n_mads": "three" }),
            Refused("`n_mads` is a number"),
        ),
        (
            "import",
            json!({ "command": "rm-rf", "input": "m.mtx" }),
            Refused("one of"),
        ),
        // m.mtx sits beside `m`, but it is the input, and stays.
        (
            "import",
            json!({ "command": "from-mtx", "input": "m.mtx", "out": "m" }),
            Ok(|v| v["written"].as_str().unwrap().ends_with("m.zarr.zip")),
        ),
        // The same again: m.zarr.zip is there now, and is no input.
        (
            "import",
            json!({ "command": "from-mtx", "input": "m.mtx", "out": "m" }),
            Refused("not replacing"),
        ),
        // Rows by pattern, and by a range of indices.
        (
            "subset",
            json!({ "data": "base.zarr.zip", "axis": "rows", "pattern": "^g[23]$", "out": "g23" }),
            Ok(|v| v["info"]["rows"] == 2),
        ),
        (
            "subset",
            json!({ "data": "base.zarr.zip", "axis": "rows", "indices": "0-2", "out": "first3" }),
            Ok(|v| v["info"]["rows"] == 3),
        ),
        (
            "subset",
            json!({ "data": "base.zarr.zip", "axis": "rows", "pattern": "^nope$", "out": "none" }),
            Refused("no rows match"),
        ),
        // An index list keeps its order; an empty names list is no choice.
        (
            "subset",
            json!({ "data": "base.zarr.zip", "axis": "rows", "indices": [3, 1, 2], "names": [], "out": "in_order" }),
            Ok(|v| v["info"]["rows"] == 3),
        ),
        // A selection that fails copies nothing beside `out`.
        (
            "subset",
            json!({ "data": "base.zarr.zip", "axis": "rows", "indices": "0-5,0-5", "out": "repeats" }),
            Refused("repeats an index"),
        ),
        (
            "subset",
            json!({ "data": "base.zarr.zip", "axis": "rows", "indices": "0-2", "out": "repeats" }),
            Ok(|v| v["info"]["rows"] == 3),
        ),
        // A selection flag of its own: the command refuses a second one.
        (
            "subset",
            json!({ "data": "base.zarr.zip", "axis": "rows", "indices": [0], "out": "x1", "options": ["-i", "1,2"] }),
            Refused("cannot be used multiple times"),
        ),
        // An output that is the input itself.
        (
            "convert",
            json!({ "data": "base.zarr.zip", "out": "base.zarr.zip" }),
            Refused("is an input"),
        ),
        // Beside its input under the same name, in another format.
        (
            "convert",
            json!({ "data": "base.zarr.zip", "out": "base.zarr" }),
            Ok(|v| v["written"].as_str().unwrap().ends_with("base.zarr")),
        ),
        (
            "import",
            json!({ "command": "from-mtx", "input": "m.mtx", "out": "y", "options": ["--qc-report=z"] }),
            Refused("not taken"),
        ),
        (
            "subset",
            json!({ "data": "base.zarr.zip", "axis": "columns", "indices": [0, 1, 2], "out": "three" }),
            Ok(|v| v["info"]["columns"] == 3),
        ),
        (
            "subsample",
            json!({ "data": "base.zarr.zip", "cells": "2", "out": "s2" }),
            Refused("is a number"),
        ),
        (
            "subsample",
            json!({ "data": "base.zarr.zip", "cells": 2, "out": "s2" }),
            Ok(|v| v["info"]["columns"] == 2),
        ),
        (
            "split",
            json!({ "data": "base.zarr.zip", "folds": 2, "out": "cv" }),
            Ok(|v| v["written"].as_array().unwrap().len() == 4),
        ),
        (
            "split",
            json!({ "data": "base.zarr.zip", "folds": 2, "out": "cv" }),
            Refused("not replacing"),
        ),
        (
            "merge",
            json!({ "data": ["base.zarr.zip"] }),
            Refused("two or more"),
        ),
    ];
    for (tool, args, want) in cases {
        let r = c.request("tools/call", json!({ "name": tool, "arguments": args }));
        // A tool's failure is a result, never a protocol error.
        assert!(r.get("error").is_none(), "{tool} {args}: {r}");
        let r = &r["result"];
        let text = r["content"][0]["text"].as_str().unwrap_or_default();
        match want {
            Ok(check) => {
                assert_eq!(r["isError"], false, "{tool} {args}: {text}");
                assert!(check(&r["structuredContent"]), "{tool} {args}: {r}");
            }
            Refused(why) => {
                assert_eq!(r["isError"], true, "{tool} {args}: {r}");
                assert!(text.contains(why), "{tool} {args}: {text}");
            }
        }
    }

    let r = c.call("qc", json!({ "data": "base.zarr.zip", "figure": 3 }));
    assert!(r.unwrap_err().contains("true or a file name"));
    let r = c.call(
        "statistics",
        json!({ "data": ["base.zarr.zip"], "axis": "rows", "figure": "x.txt" }),
    );
    assert!(r.unwrap_err().contains(".png, .pdf or .svg"));
    let r = c.call(
        "qc",
        json!({ "data": "base.zarr.zip", "out": "k", "background": true, "figure": true }),
    );
    // Kept in the results folder, the job writes it: its path comes back.
    let started = r.unwrap();
    assert!(started["job"].is_string(), "{started}");
    assert!(
        started["figure"].as_str().unwrap().ends_with(".png"),
        "{started}"
    );
    // Done before the server and its folder go.
    for _ in 0..10 {
        let v = c
            .call("job_wait", json!({ "id": started["job"], "seconds": 30 }))
            .unwrap();
        if v["state"] != "running" {
            assert_eq!(v["state"], "done", "{v}");
            break;
        }
    }
    // The plot tool is gone: its figures come from qc and statistics.
    let r = c.request(
        "tools/call",
        json!({ "name": "plot", "arguments": { "data": "base.zarr.zip" } }),
    );
    assert!(
        r.get("error").is_some() || r["result"]["isError"] == true,
        "{r}"
    );

    // An unknown tool is a protocol error.
    let r = c.request(
        "tools/call",
        json!({ "name": "no_such_tool", "arguments": {} }),
    );
    assert!(r.get("error").is_some(), "{r}");
}

#[test]
fn a_cancelled_call_gets_no_answer_and_the_server_goes_on() {
    let (_dir, mut c) = setup();
    let id = 1000;
    let call = json!({ "jsonrpc": "2.0", "id": id, "method": "tools/call",
        "params": { "name": "info", "arguments": { "data": "base.zarr.zip" } } });
    let cancel = json!({ "jsonrpc": "2.0", "method": "notifications/cancelled",
        "params": { "requestId": id } });
    writeln!(c.stdin, "{call}\n{cancel}").unwrap();
    // The ping is answered; whatever comes before it is not the call's
    // answer unless the call finished before the cancel arrived.
    let pong = c.request("ping", json!({}));
    assert!(pong.get("result").is_some(), "{pong}");
}

#[test]
fn a_person_follows_the_server_and_leaves_the_agent_a_note() {
    use legume_mcp::watch::{self, view::AgentPane, view::Handled};
    use ratatui::{backend::TestBackend, crossterm::event::KeyCode, Terminal};

    let dir = tempfile::tempdir().unwrap();
    backend(dir.path());
    let base = dir.path().join("watch");
    let mut c = Client::start_with(dir.path(), &[("LEGUME_MCP_WATCH", &base)]);
    c.request("initialize", json!({}));
    c.call("info", json!({ "data": "base.zarr.zip" })).unwrap();

    let server = watch::live_in(&base)
        .pop()
        .expect("the server's watch folder");
    assert_eq!(server.meta.server, "data-beans");
    let mut pane = AgentPane::new(&server.dir, true).unwrap();
    let screen = |pane: &mut AgentPane| {
        let mut t = Terminal::new(TestBackend::new(160, 30)).unwrap();
        t.draw(|f| pane.render(f.area(), f.buffer_mut())).unwrap();
        t.backend().to_string()
    };
    let shows = |pane: &mut AgentPane, want: &str| {
        for _ in 0..200 {
            pane.poll();
            if screen(pane).contains(want) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("the pane never showed {want}:\n{}", screen(pane));
    };
    shows(&mut pane, "info");

    // The person leaves a note; the agent's next result carries it.
    pane.key(KeyCode::Char('n').into());
    for ch in "use exact names".chars() {
        pane.key(KeyCode::Char(ch).into());
    }
    pane.key(KeyCode::Enter.into());
    let r = c.request(
        "tools/call",
        json!({ "name": "subset", "arguments": { "data": "base.zarr.zip", "axis": "rows", "names": ["G2"], "out": "g2" } }),
    );
    assert!(
        r.to_string()
            .contains("Note from the user: use exact names"),
        "{r}"
    );
    shows(&mut pane, "subset");

    // Opened, the subset hands over what it wrote.
    match pane.key(KeyCode::Char('o').into()) {
        Handled::Open(call) => assert!(call.text.contains("g2.zarr.zip"), "{}", call.text),
        _ => panic!("o opens the subset"),
    }
}

/// `to_h5ad` through the server: `X` as the cells x features CSR of the
/// backend, obs and var named after it, the given obs columns in cell
/// order, obsm["spatial"] from two of them, and back through `from-h5ad`
/// unchanged.
#[cfg(feature = "hdf5")]
#[test]
fn a_backend_exports_to_anndata_with_its_metadata_and_coordinates() {
    use hdf5::types::VarLenUnicode;
    fn strings(f: &hdf5::File, path: &str) -> Vec<String> {
        f.dataset(path)
            .unwrap()
            .read_raw::<VarLenUnicode>()
            .unwrap()
            .iter()
            .map(|s| s.to_string())
            .collect()
    }
    // X's CSR arrays as numbers, whatever integer width they were stored in.
    fn csr(f: &hdf5::File) -> (Vec<i64>, Vec<i64>, Vec<f32>) {
        let ints = |p: &str| f.dataset(p).unwrap().read_raw::<i64>().unwrap();
        (
            ints("X/indptr"),
            ints("X/indices"),
            f.dataset("X/data").unwrap().read_raw::<f32>().unwrap(),
        )
    }

    let (dir, mut c) = setup();
    let at = |p: &str| dir.path().join(p);
    // Listed out of cell order, so the columns must be aligned by name.
    std::fs::write(
        at("cells.tsv"),
        "cell\ttype\tx\ty\nC3\tt3\t3.5\t30\nC0\tt0\t0.5\t0\nC2\tt2\t2.5\t20\nC1\tt1\t1.5\t10\n",
    )
    .unwrap();
    std::fs::write(at("short.tsv"), "cell\tx\ty\nC0\t1\t2\n").unwrap();
    // Two columns named x: obs cannot hold both, found only once writing.
    std::fs::write(at("twice.tsv"), "cell\tx\tx\nC0\t1\t2\n").unwrap();

    let v = c
        .call(
            "to_h5ad",
            json!({ "data": "base.zarr.zip", "out": "a.h5ad", "obs": "cells.tsv", "spatial": ["x", "y"] }),
        )
        .unwrap();
    assert!(v["written"].as_str().unwrap().ends_with("a.h5ad"));

    let f = hdf5::File::open(at("a.h5ad")).unwrap();
    // Row i of the backend is non-zero in column i mod 4, with count i + 1.
    let x = (
        vec![0, 2, 4, 5, 6],
        vec![0, 4, 1, 5, 2, 3],
        vec![1.0, 5.0, 2.0, 6.0, 3.0, 4.0],
    );
    assert_eq!(csr(&f), x);
    assert_eq!(strings(&f, "obs/_index"), ["C0", "C1", "C2", "C3"]);
    assert_eq!(
        strings(&f, "var/_index"),
        ["MT-CO1", "MT-ND1", "G2", "G3", "G4", "G5"]
    );
    assert_eq!(strings(&f, "obs/type"), ["t0", "t1", "t2", "t3"]);
    let spatial = f.dataset("obsm/spatial").unwrap();
    assert_eq!(spatial.shape(), [4, 2]);
    assert_eq!(
        spatial.read_raw::<f64>().unwrap(),
        [0.5, 0.0, 1.5, 10.0, 2.5, 20.0, 3.5, 30.0]
    );
    drop(f);

    // Back through from-h5ad and out again: the same X and names.
    c.call(
        "import",
        json!({ "command": "from-h5ad", "input": "a.h5ad", "out": "back" }),
    )
    .unwrap();
    c.call(
        "to_h5ad",
        json!({ "data": "back.zarr.zip", "out": "b.h5ad" }),
    )
    .unwrap();
    let g = hdf5::File::open(at("b.h5ad")).unwrap();
    assert_eq!(csr(&g), x);
    assert_eq!(strings(&g, "obs/_index"), ["C0", "C1", "C2", "C3"]);
    assert_eq!(
        strings(&g, "var/_index"),
        ["MT-CO1", "MT-ND1", "G2", "G3", "G4", "G5"]
    );
    assert!(g.group("obsm").is_err(), "no obsm unless asked for");

    let refused = |c: &mut Client, args: Value, why: &str| {
        let e = c.call("to_h5ad", args).unwrap_err();
        assert!(e.contains(why), "{e}");
    };
    refused(
        &mut c,
        json!({ "data": "base.zarr.zip", "out": "a.h5ad" }),
        "not replacing",
    );
    refused(
        &mut c,
        json!({ "data": "base.zarr.zip", "out": "c.anndata" }),
        "is a .h5ad file",
    );
    refused(
        &mut c,
        json!({ "data": "base.zarr.zip", "out": "c.h5ad", "spatial": ["x", "y"] }),
        "--obs",
    );
    refused(
        &mut c,
        json!({ "data": "base.zarr.zip", "out": "c.h5ad", "obs": "cells.tsv", "spatial": ["x"] }),
        "two obs columns",
    );
    refused(
        &mut c,
        json!({ "data": "base.zarr.zip", "out": "c.h5ad", "obs": "cells.tsv", "spatial": ["x", "z"] }),
        "no column `z`",
    );
    // Three cells the table does not name have no coordinates.
    refused(
        &mut c,
        json!({ "data": "base.zarr.zip", "out": "d.h5ad", "obs": "short.tsv", "spatial": ["x", "y"] }),
        "3 of 4 cells",
    );
    let e = c
        .call(
            "to_h5ad",
            json!({ "data": "base.zarr.zip", "out": "e.h5ad", "obs": "twice.tsv" }),
        )
        .unwrap_err();
    assert!(e.contains("failed"), "{e}");
    // A refused or failed export leaves no file behind.
    for f in ["c.h5ad", "d.h5ad", "e.h5ad", "e.h5ad.part"] {
        assert!(!at(f).exists(), "{f}");
    }
}
