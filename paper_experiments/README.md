# qlearn paper experiments

Code that reproduces the experiments of the qlearn paper on AutoML for quantized models:

- **A. Cross-family search.** Does searching all model families together (sklearn-style models, conifer trees,
  HGQ2 and qkeras-v3 networks) beat searching any single family at the same trial budget?
- **B. Search methods.** Which method finds the accuracy-versus-resources front fastest: random search, NSGA-II,
  multi-objective TPE, or cost-aware successive halving?
- **C. GateMate, open-source tools only.** The same search for a Cologne Chip GateMate FPGA, with every
  candidate synthesized by Yosys during the search; the fronts are then placed and routed with nextpnr.
- **Synthesis check.** The fronts of A and B synthesized with Vivado / Vitis HLS for comparison with qlearn's
  resource estimates and with published jet-tagging results.

Every candidate is built, trained, scored with its firmware arithmetic and costed exactly as `qlearn.search`
does (`runner.py` reuses `qlearn.automl.FAMILIES`); only the proposal order differs between methods.

## Quick start (Docker, open-source tools only)

```bash
docker build -t qlearn-paper .
mkdir -p data results figures
docker run --rm -it -v "$PWD/data:/work/data" -v "$PWD/results:/work/results" -v "$PWD/figures:/work/figures" \
    qlearn-paper bash run_all.sh download gatemate-pilot gatemate-pnr plots
```

The image holds two Python 3.12 environments (`/opt/qlh`, `/opt/qlk`), the OSS CAD Suite (Yosys, nextpnr
with the GateMate database, GHDL) and g++. It runs everything except the `synth` stage, which needs Vivado.
`JOBS=<n>` (`docker run -e JOBS=16 ...`) sets the number of parallel runs.

## Without Docker (e.g. a machine with Vivado)

```bash
bash run_all.sh setup            # envs/qlh and envs/qlk (conda or python3.12), conifer's C++ headers
bash run_all.sh check            # what was found
bash run_all.sh download pilot synth plots
JOBS=32 bash run_all.sh full     # the full study (700 runs)
```

For the GateMate stages put the OSS CAD Suite on `PATH`
(<https://github.com/YosysHQ/oss-cad-suite-build>), or install the WebAssembly builds into qlh
(`pip install yowasp-yosys yowasp-nextpnr-himbaechel-gatemate`; slower, and large designs can exceed their
memory limit).

## Stages of `run_all.sh`

| Stage | What it does | Size |
|---|---|---|
| `check` | Lists tools and environments | |
| `setup` | Creates the environments without Docker | |
| `download` | Jet tagging (OpenML 42468), COLLIDE-1M (`HH_4b` vs minimum bias; `SIGNAL`, `COLLIDE_FILES`), UCI tasks, Fashion-MNIST | |
| `pilot` | Experiments A + B, 3 seeds, 60 trials | 114 runs |
| `full` | Experiments A + B, 10 seeds, 300 trials | 700 runs |
| `gatemate-pilot` | Experiment C, 3 seeds, 60 trials | 60 runs |
| `gatemate` | Experiment C, 5 seeds, 150 trials | 150 runs |
| `gatemate-pnr` | nextpnr for the GateMate fronts: utilization and Fmax | |
| `synth` | Vivado / Vitis HLS (+ Vivado synthesis) of the fronts of `pilot` / `full` | |
| `plots` | Tables and figures for every folder in `results/` | |

Runs that finished are skipped, so any stage can be started again after a stop. Results are one JSONL file per
run in `results/<stage>/`, logs in `results/<stage>/logs/`.

## Files

| File | What it does |
|---|---|
| `run_all.sh` | The entry point above |
| `Dockerfile`, `requirements-qlh.txt`, `requirements-qlk.txt` | Pinned environments (the versions of the paper's runs) |
| `data.py` | Benchmark tasks with fixed train / validation / test splits and their firmware input types |
| `download.py` | Downloads the datasets |
| `runner.py` | One run: task x family set x method x seed (x cost model); one JSONL record per candidate |
| `make_jobs.py` | Job lists of the presets `pilot`, `full`, `gatemate_pilot`, `gatemate` |
| `launch.sh` | Runs a job list in parallel |
| `analysis.py` | Hypervolume of the validation-chosen front on test data, per budget step; front composition |
| `plots.py` | Tables (`hv_final.csv`, `hv_curves.csv`, `composition.csv`) and figures |
| `synth.py` | Rebuilds a run's front and synthesizes it with Vitis / Vivado HLS (qlearn HLS, conifer, hls4ml) |
| `gatemate.py` | GateMate flow: HDL, Yosys, nextpnr; also the per-candidate cost of `runner.py --cost gatemate` |
| `graph_da4ml.py` | Traces qlearn's integer graph (linear models, dense qkeras-v3 nets) into da4ml |
| `baselines_jet.csv` | Published jet-tagging results (accuracy, LUT, DSP, FF, latency) with their DOIs |
| `make_archive.sh` | Packs this folder for Zenodo (`INCLUDE_RESULTS=1` adds results and figures) |

Two Python environments are needed because qkeras-v3 and HGQ2 both provide a `qkeras` module: `qlh` runs the
native, conifer and HGQ2 families, `qlk` the qkeras-v3 networks. The analysis merges the qkeras-v3 runs with the
joint runs of `qlh` (family set `all+qkeras`).

## Method details

- **Budget** is counted in full-fidelity evaluations. Successive halving (`sha`) trains candidates first at one
  third of the epochs and of the training data (at least 2,000 samples) and promotes the best third by Pareto
  rank on (validation error, log cost) to full fidelity.
- **Hypervolume**: error = 1 - score (accuracy, or R² for regression), clipped to [0, 1]; cost axis
  log10(cost + 1) / 7; reference point (1, 1). The front is chosen on validation scores and its hypervolume is
  computed on test scores.
- **Cost** in A and B is qlearn's estimate, LUT + 50 x DSP. `synth` replaces it with HLS and Vivado numbers for
  the fronts (part `xcvu9p-flgb2104-2-e`, 5 ns, as in the HGQ paper's jet-tagging table).
- **Kernel models** (`svc_rbf`, `svr_rbf`, `knn`) train on at most 2,000 samples; `--tree-max-train` caps the
  training set of tree ensembles; `--trial-timeout` records a candidate that runs longer as failed.

### GateMate (experiment C)

`runner.py --cost gatemate` writes each candidate's HDL and synthesizes it with Yosys `synth_gatemate`
(`-luttree -nomx8`, no IO pads). The cost is the number of GateMate cells (LUT trees, full adders, muxes,
flip-flops), plus ceil(A/2) x ceil(B/2) CPEs for each A x B multiplier and 50 per block RAM: a proxy for the
CPE count, which `gatemate-pnr` then measures. Candidates on the VHDL route whose Xilinx estimate
exceeds 60k LUT-eq (`--gatemate-max-estimate`) are recorded as failed without synthesis; da4ml designs, which
have no multipliers, are always synthesized.

| Model | HDL route |
|---|---|
| HGQ2 networks | da4ml `trace_model` -> Verilog (shift-and-add, no multipliers) |
| dense qkeras-v3 networks, linear models | qlearn integer graph -> da4ml (`graph_da4ml.py`) -> Verilog |
| other qlearn models (naive Bayes, QDA, centroids, kernels, polynomial) | qlearn VHDL -> GHDL -> Verilog |
| conifer trees | conifer VHDL -> GHDL -> Verilog |

Every da4ml design is checked bit-exact against the model's own integer arithmetic (`gatemate.py` records
`da4ml_bit_exact`). Like the HGQ2 designs, the da4ml designs of qkeras-v3 nets and linear models end at the class
scores; the VHDL designs include the argmax. `gatemate.py` places and routes each front member inside a
serial-in / serial-out harness (registers on both sides) on the CCGM1A1 and records nextpnr's utilization and
Fmax; `--da4ml-latency-cutoff` pipelines the da4ml designs.

## Data

- Jet tagging: OpenML 42468 (`data/dataset_42468.arff`, or downloaded by `fetch_openml`).
- COLLIDE-1M: <https://huggingface.co/datasets/fastmachinelearning/collide-1m>; Level-1 trigger objects
  (6 PUPPI jets, 2 electrons, 2 muons, 2 photons by pT, with counts, HT and MET), signal `HH_4b` against
  minimum bias.
- UCI tasks and Fashion-MNIST are fetched on first use; scikit-learn's datasets are bundled with it.

`QLEARN_PE_DATA` (default `data/`) and `QLEARN_PE_CACHE` (default `data/cache` in `run_all.sh`) set where they go.

## License

Apache-2.0. If you use this code, please cite it (`CITATION.cff`) together with qlearn.
