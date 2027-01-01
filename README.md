# NeuroChain

[![CI](https://github.com/danielkim136/neurochain/actions/workflows/ci.yml/badge.svg)](https://github.com/danielkim136/neurochain/actions/workflows/ci.yml)
[![Results site](https://github.com/danielkim136/neurochain/actions/workflows/pages.yml/badge.svg)](https://danielkim136.github.io/neurochain/)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Status: simulation only](https://img.shields.io/badge/status-simulation%20only-orange)

**How little power can a brain implant spend per channel and still decode
movement, while it stimulates and its electrodes age?**

NeuroChain models the whole sensing chain, from electrode to decoder, under one
power budget. It picks the cheapest chain that still decodes public neural
recordings, then stress-tests that choice and implements its digital half in
SystemVerilog.

The answer so far is **0.48 µW per channel against 19.63 µW** for a conventional
chain, but only if the amplifier stays quiet enough at 250 nA. With worse
amplifiers the saving shrinks, in the harshest case to almost nothing. All of
this is modelled: **nothing has been measured on hardware.**

[Interactive results](https://danielkim136.github.io/neurochain/) ·
[All results](docs/results.md) ·
[Reproduce](docs/reproducing.md) ·
[Design notes](#documentation)

![Held-out decoding accuracy against power per channel for every chain configuration](figures/u3_pareto.png)

## Key results

<!-- BEGIN KEY_RESULTS -->
| Result | Value | Evidence |
|---|---|---|
| Cheapest chain within 5% of the conventional one | **0.48 µW** per channel against 19.63 µW | Power model; monkey finger task, 96 channels |
| What that needs from the amplifier | White-noise NEF 4 with a 1/f corner below 140 Hz, or NEF below 4.4 with no 1/f noise | Model; **not shown on silicon at 250 nA** |
| Power saving as the amplifier gets worse | 40.6× at best, 1.1× at worst | 29 reruns over NEF and 1/f corner |
| Power saving on human recordings | 4.8× and 5.7×; 1.1× at worst | Power model; two sessions, one participant, threshold crossings only |
| Finger-velocity decoding, GRU | R² 0.720 against 0.713 (difference +0.007 [-0.015, +0.032]) | Real features degraded by the model; held-out trials, offline |
| Decoding while stimulating | R² 0.707 against 0.718 without | Simulated artifact; canceller on, decoder refitted |
| Decoding after 39 weeks of aging | R² 0.627, from 0.720 | Simulated aging; running z-score, decoder not refitted |
| Decoding across a real 274-day gap | R² 0.24 untouched, 0.46 realigned, 0.54 refitted | Human recordings, Wiener filter, one pair of sessions |
| RTL against the Python reference | 0 mismatches in 347,904,000 values | Verilator simulation on real recordings |
| FPGA fit, 96 channels | 489 LUT4, 5 block RAMs, 49.8 MHz | Place and route for a Lattice ECP5; **never run on a board** |
| Front-end noise: hand, analytic and ngspice | agree within 0.27% | Circuit simulation |
<!-- END KEY_RESULTS -->

Brackets are 95% intervals. This table is generated from
[`results/`](results) by `make readme`. Definitions, figures and the remaining
numbers are in [docs/results.md](docs/results.md).

**What it means**

- **The saving comes from the feature.** Spiking-band power (signal energy from
  300 Hz to 1 kHz) needs a narrower amplifier and a slower ADC than detecting
  individual spikes.
- **The amplifier decides the outcome.** It uses over 90% of the cheapest
  chain's power, and its noise at 250 nA is the one number that would settle the
  result. That takes a measurement, not more modelling.
- **Long-term drift is the harder problem.** Across the one real 274-day gap, no
  decoder worked well without realigning or refitting it.

## How it works

```mermaid
flowchart LR
    E[Electrode<br/>Randles + CPE] --> A[Amplifier<br/>300 Hz to 1 kHz]
    A --> D[ADC<br/>8 bit, 2 kS/s]
    D --> C[Artifact<br/>canceller]
    C --> F[Spiking-band<br/>power, 50 ms]
    F --> R[Radio]
    R --> G[Decoder<br/>ridge, Wiener,<br/>Kalman, GRU]
    S[Stimulator] -. artifact .-> E
    subgraph RTL [SystemVerilog, bit-exact]
        C
        F
    end
```

1. **Price it.** A per-stage power model covers the amplifier, ADC, logic and radio.
2. **Degrade real data.** No public dataset has both raw broadband and movement,
   so a bridge measured on simulated ground truth carries each chain's extra
   noise onto recorded features.
3. **Decode.** Four causal decoders are scored on held-out blocks of trials,
   with intervals from resampling trials.
4. **Break it.** The choice is rerun with worse amplifiers, stimulation
   artifacts and aging electrodes.
5. **Build the digital half.** The RTL must match an integer Python reference
   on every value.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and `make`. No datasets are needed for
these:

```bash
git clone https://github.com/danielkim136/neurochain
cd neurochain
make setup       # Python environment and git hooks
make test-fast   # every test that needs no dataset
make site        # interactive results page in build/site/index.html
```

Tests that need ngspice, Verilator, Yosys or nextpnr skip if the tool is absent.
[docs/reproducing.md](docs/reproducing.md) covers tool versions, datasets and
rerunning each result.

## Limitations

- **No hardware.** The RTL has been simulated, synthesised and placed for an
  FPGA, but never run on one. Digital power is an estimate from assumed energies.
- **The headline is conditional.** The assumed amplifier noise (NEF 4) was
  published at 16 µA, not at 250 nA.
- **The 40× figure rests on one 8.9-minute monkey recording.** On human data,
  which has threshold crossings only, the saving is 4.8 to 5.7× at best.
- **Decoding is offline.** No one controlled anything in closed loop.
- **Aging and stimulation are simulated.** Their parameters come from the
  literature, and one pair of sessions is the only real long-term comparison.

Each design note lists its own limitations, and an independent AI review of the
amplifier analysis is answered in [docs/review_notes.md](docs/review_notes.md).

## Related work

The closest prior study is
[Even-Chen et al. (2020)](https://doi.org/10.1038/s41551-020-0595-9), which traded
decoding against front-end power using the authors' own monkey and human
recordings. [Nason et al. (2020)](https://doi.org/10.1038/s41551-020-0591-0)
introduced spiking-band power as a low-power feature and published the
finger-movement data used here.

NeuroChain's contribution is the combination: spiking-band power, 1/f noise,
stimulation, aging and RTL in one public model, and the amplifier requirement that
falls out of it. Full list in [docs/references.md](docs/references.md).

## Repository layout

| Path | Contents |
|---|---|
| [`src/neurochain/`](src/neurochain) | Python package: front end, ADC, features, power model, decoders, stimulation, aging |
| [`rtl/`](rtl) | SystemVerilog canceller and feature extractor, with a Verilator testbench |
| [`spice/`](spice) | Generated ngspice netlists, kept in sync by tests |
| [`scripts/`](scripts) | One script per figure set or key number |
| [`tests/`](tests) | pytest suite; tests needing a dataset are marked `data` |
| [`results/`](results), [`figures/`](figures) | Committed outputs, regenerated by `make` |
| [`site/`](site) | Source of the results page |
| [`docs/`](docs) | Results, design notes, references |

## Documentation

Each unit has a design note with its reasoning, the alternatives considered and
prediction checks you can rerun.

| Unit | Design note | Status |
|---|---|---|
| U0 | [Data and band-split](docs/U0_design.md) | Done |
| U1 | [Electrode and front-end model](docs/U1_design.md) | Done |
| U2 | [ADC and features](docs/U2_design.md) | Done |
| U3 | [Power model and co-design](docs/U3_design.md) | Done |
| U4 | [Decoders and evaluation](docs/U4_design.md) | Done |
| U5 | [Stimulation artifacts](docs/U5_design.md) | Done |
| U6 | [Aging stress test](docs/U6_design.md) | Done |
| U7 | [RTL](docs/U7_design.md) | Done, in simulation |
| U8 | Hardware | Not started |

Open questions and next steps are in [TODO.md](TODO.md).

## Contributing

Corrections are welcome, especially to the amplifier assumptions. See
[CONTRIBUTING.md](CONTRIBUTING.md). To cite this work, use
[CITATION.cff](CITATION.cff).

## Licence

No open-source licence has been chosen yet, so default copyright applies. The
datasets keep their own licences, listed in
[docs/reproducing.md](docs/reproducing.md#2-get-the-data).

## Safety

This is research code, not a medical device. Any future hardware will be tested
in saline only, never on a person.
