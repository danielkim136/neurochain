# Reproducing the results

Every figure and table comes from one `make` target with a fixed seed.
`make help` lists them all.

## 1. Check a clean clone, with no downloads

On Ubuntu 24.04:

```bash
sudo apt-get install ngspice verilator yosys nextpnr-ecp5 build-essential
git clone https://github.com/danielkim136/neurochain
cd neurochain
make setup
make reproduce-offline
```

`make reproduce-offline` generates the simulated ground-truth recording, runs
every test that needs no dataset and fails if any test skips for a reason other
than SAIF (see [tool versions](#4-tool-versions)). CI runs the same target on
every push.

On macOS, `brew install ngspice verilator yosys prjtrellis` covers everything
except [nextpnr-ecp5](https://github.com/YosysHQ/nextpnr), which has to be built
from source with Project Trellis. Set `NEUROCHAIN_NEXTPNR_ECP5` if the binary is
not on the path.

## 2. Get the data

Data is never committed. `make data` downloads what can be scripted and verifies
every file by SHA-256; `make data-status` shows what is on disk. Set
`NEUROCHAIN_DATA` to keep datasets on another disk.

| Dataset | Used in | Licence | How it arrives |
|---|---|---|---|
| [Neuralink Compression Challenge](https://web.archive.org/web/20250901131704/https://content.neuralink.com/compression-challenge/README.html) | U0, U7 | Not stated | Scripted, 65 MB. Neuralink removed the originals, so the Internet Archive copy is used and its hash pinned |
| [Nason et al. spiking-band power](https://doi.org/10.7302/wwya-5q86) | U1 to U6 | CC BY-NC 4.0 | Browser download, 74 MB (the host blocks scripts), then `make data` verifies it |
| [NoMAD](https://doi.org/10.5061/dryad.q83bk3jtp) | U3, U4, U6 | CC0 | Browser download, 247 MB, or scripted with a free Dryad API token in `DRYAD_TOKEN` |
| [MEArec](https://github.com/SpikeInterface/MEArec) simulation | U2, U3, U5, U6 | Generated | `make mearec`, seeded, needs a C compiler |

## 3. Rerun a unit

Each target rewrites that unit's figures, `results/*.json` and the tables in the
README and [results.md](results.md).

| Target | Produces | Needs | Time on a MacBook M5 Pro |
|---|---|---|---|
| `make u0` | Spectra and spike amplitudes | Neuralink (fetched) | |
| `make u1` | Electrode, noise budget, netlists | ngspice, Nason | |
| `make u2` | ADC and feature sweeps | MEArec, Nason | |
| `make u3` | Power sweep and Pareto front | MEArec, Nason, NoMAD | about 4 min |
| `make u3-sensitivity` | 29 reruns over NEF and 1/f corner | MEArec, Nason, NoMAD | about 2 h |
| `make u4` | Decoder comparison | MEArec, Nason, NoMAD | about 3 min |
| `make u5` | Stimulation artifacts | ngspice, MEArec, Nason | about 1 min |
| `make u6` | Aging stress test | MEArec, Nason, NoMAD | about 4 min |
| `make u7` | Bit-exactness, synthesis, power estimate | Neuralink, Verilator 5.036+, Yosys, nextpnr-ecp5 | about 1.5 min |
| `make site` | The results page, in `build/site/` | Nothing | seconds |

To change one assumption and see what moves, use the matching `-key` target:

```bash
make u3-key ARGS="--nef 2"
make u4-key ARGS="--gru-hidden 8"
make u5-key ARGS="--adapt-shift 1"
```

Each design note ends with prediction checks built on these commands, with the
measured answers folded away.

## 4. Tool versions

| Tool | Minimum | Checked with | Notes |
|---|---|---|---|
| Verilator | 5.020 | 5.020 (Ubuntu 24.04), 5.054 | `--trace-saif`, used only for the gate-level power estimate, needs 5.036; with an older Verilator those two tests skip and `make u7` stops with a message saying so |
| Yosys | 0.33 | 0.33 (Ubuntu 24.04), 0.71 | |
| nextpnr-ecp5 | 0.6 | 0.6 (Ubuntu 24.04), 0.11.1 | |
| ngspice | 42 | 42 (Ubuntu 24.04), 45, 47 | |

Python 3.12 and every Python dependency are pinned in `uv.lock` and installed by
[uv](https://docs.astral.sh/uv/).
