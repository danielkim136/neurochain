# NeuroChain

**What is the lowest-power neural sensing chain, in µW per channel, that still
decodes well while the implant is stimulating and its electrodes are aging?**

A brain implant has microvolt signals, a few milliwatts of power and a radio
that can send well under 1% of what its electrodes record. Every stage of the
chain (electrode, amplifier, ADC, feature extraction, decoder) trades power
against decoding accuracy. NeuroChain models the whole chain, measures that
trade on public recordings, and implements the winning feature path in RTL.

The project has three parts:

- **A, co-design (the spine).** Front end, ADC, features and decoder under one
  power model, giving an accuracy-versus-µW Pareto surface.
- **B, recording while stimulating.** Stimulation artifact propagation,
  front-end saturation and recovery, and fixed-point adaptive cancellation.
- **C, aging stress test.** Simulated electrode aging on held-out sessions.

**Interactive results:** <https://danielkim136.github.io/neurochain/> (built from
`results/*.json` by `make site`; see [docs/site_design.md](docs/site_design.md)).

## Status

| Unit | What it delivers | State |
|---|---|---|
| U0 | Repo, data loaders, band-split, spectra and spike amplitudes | **Done** |
| U1 | Electrode and front-end model (ngspice), noise budget, NEF | **Done** |
| U2 | ADC sweeps; threshold, NEO and spiking-band-power features; fixed point | **Done** |
| U3 | Power model and co-design: accuracy vs µW Pareto; the 0.48 µW result holds only for an amplifier at 250 nA with NEF 4 and a 1/f corner below about 140 Hz; otherwise the cheapest match costs 2 to 20 times more | **Done** |
| U4 | Kalman and GRU decoders, session-held-out evaluation | **Done** |
| U5 | Stimulation artifacts and fixed-point cancellation: R² 0.707 refitted with stimulation against 0.718 without, 2.95 ms recovery | **Done** |
| U6 | Electrode aging stress test: after 39 simulated weeks the 0.48 µW chain's GRU keeps R² 0.627 behind a 0.00034 µW stabiliser (week 0: 0.720) | **Done** |
| U7 | RTL (SystemVerilog): bit-exact on 347,904,000 values of real data, 489 LUT4 for 96 channels on the ECP5, about 0.012 µW per channel estimated (0.0012 to 0.12 with every assumed constant a tenth to ten times) | **Done** |
| U8 | ADS1299 board, saline phantom, stimulator: design for later build | Next |

Done-criteria for each unit are in [TODO.md](TODO.md).

## Results so far

### U0: what real implant recordings look like

Dataset: Neuralink Compression Challenge, 743 five-second clips from an N1
implant in non-human primate motor cortex. There is no train/test split because
nothing is fitted; these are descriptive statistics over every clean clip.
Amplitudes are in ADC LSB because Neuralink does not publish the gain.

<!-- BEGIN U0_RESULTS -->
| Quantity | Value | How it is defined |
|---|---|---|
| Clips analysed | 737 of 743 | 6 excluded: more than 0.1% of samples on an ADC rail |
| Recording time analysed | 3,727 s | 19,531 Hz |
| Spike-band noise σ | 7.01 (IQR 6.07 to 8.00) LSB | MAD estimate per clip, 300 Hz to 7.5 kHz |
| Noise σ ÷ ideal quantisation noise | 24.3× | quantisation noise of a 1 LSB step is 1/√12 LSB rms |
| Share of power below 300 Hz | 83.3% (IQR 74.2% to 90.2%) | LFP band power ÷ (LFP + spike band power), from 1 Hz |
| PSD slope | f^-1.36 and f^-1.27 | 10 to 300 Hz, and 300 Hz to 5 kHz; median spectrum |
| Spikes detected at −4.5σ | 28,575 | 7.67 /s pooled; median clip 0.99 /s; 158 clips have none |
| Detections expected from Gaussian noise alone | 0.061 /s | false-alarm floor of the detector at this threshold |
| Median spike trough depth | 43.7 (IQR 36.4 to 55.8) LSB | = 5.55 σ; measured on the filtered spike band |
| Events whose larger phase is negative | 86.0% | two opposite-sign crossings within 1 ms count as one event |
<!-- END U0_RESULTS -->

This table is generated from [results/u0_metrics.json](results/u0_metrics.json)
by `make readme`; a test recomputes those metrics from the raw clips.

Three findings shape the next units:

1. **Five sixths of the power is below 300 Hz.** A spike-only chain can remove
   it before the ADC and spend the ADC's range on spikes (the U1 coupling
   decision).
2. **The ADC's step is one seventh of the noise.** Discarding 3 of its 10 bits
   raises the noise σ by 4 % and loses 6.5 % of threshold crossings. Discarding
   5 breaks the detector (ten times the detections). U2 measures this properly
   against ground truth.
3. **Offline numbers flatter the implant.** Replacing the zero-phase analysis
   filter with a causal filter of the same order, which is what hardware can
   run, loses 60 % of threshold crossings, because phase distortion makes spike
   troughs shallower and most spikes sit just above the threshold.

Findings 2 and 3 come from `make u0-key ARGS="..."`; the exact commands are in
[docs/U0_design.md](docs/U0_design.md#5-prediction-checks).

![Band-split traces of one clip and the amplitude spectral density of all clean clips](figures/u0_spectra.png)

*Top: one example clip, raw and split into the two bands. Bottom: median
amplitude spectral density across 737 clips with the interquartile range. Units:
ADC LSB and LSB/√Hz.*

![Detected spikes on an example clip and the distribution of spike amplitudes](figures/u0_spike_amplitudes.png)

*Top: threshold crossings on the example clip's spike band. Bottom: aligned
waveforms, and the trough depth of all 28,575 detected spikes in LSB and in
multiples of each clip's noise σ. The example clip is the clearest one by a
fixed rule, not a typical one.*

**Limits of these numbers.** There is no ground truth, so a "spike" is a
threshold crossing. The amplitude distribution is truncated at the threshold.
The analog chain before the ADC is unknown. More in
[docs/U0_design.md](docs/U0_design.md#limitations).

### U1: what the front end adds, and what it costs

A circuit model, not a dataset: a platinum Utah electrode (measured Randles
fit) into a capacitive-feedback amplifier, solved three ways. This is the first
unit in real microvolts.

<!-- BEGIN U1_RESULTS -->
| Quantity | Value | How it is defined |
|---|---|---|
| Electrode impedance at 1 kHz | 218 kΩ at −65° | platinum Utah electrode in saline (Straka et al., 2018); ngspice impedance within 0.07% of the analytic model |
| Front-end noise: hand / analytic / ngspice | 3.399 / 3.405 / 3.399 µV rms | referred to the tissue, 300 Hz to 7.5 kHz, at 37 °C |
| Largest disagreement between methods | 0.27% | across three electrode models; the done-criterion is 10 % |
| Electrode / amplifier share | 2.51 / 2.31 µV rms | analytic model; the two add in quadrature |
| Same electrode with an ideal-capacitor double layer | 0.95 µV electrode, 2.49 µV total | the textbook Randles circuit, matched to the same impedance magnitude at 1 kHz |
| Amplifier | gain 95.6, 0.98 Hz to 7.14 kHz | 10 µA at 1.8 V = 18 µW; NEF 4.00 |
| Electrode offset tolerated | AC: blocked; DC at the same gain: 8.4 mV | surviving 300 mV DC-coupled needs gain 2.5 and 17.5 ADC bits, against 12.3 |
| Time on the rail after a 50 mV offset step | 0.29 s at 1 Hz; 2.90 s at 0.1 Hz | emulated; the formula gives 0.291 s and 2.898 s |
| Emulator noise against the model | 295.1 against 295.4 µV rms | at the amplifier output, 300 Hz to 7.5 kHz, 60 s of emulated silence |
| Noise σ of a real in-vivo channel | 13.23 µV | 4.4 times the model's 3.00 µV through the same filter (Nason et al., one channel, 10 s) |
| That channel after the emulated front end | 13.26 µV (predicted 13.19) | up from 12.84 µV with the emulator's noise off |
| The same at a quarter of the bias current | 13.81 µV | amplifier power 4.5 µW instead of 18 µW |
<!-- END U1_RESULTS -->

This table is generated from [results/u1_metrics.json](results/u1_metrics.json)
by `make readme`. The ngspice netlists are in [spice/](spice/).

Three findings:

1. **The textbook electrode model understates noise by a factor of 2.6.** A real
   double layer is lossy (a constant-phase element), and only the lossy part of
   an impedance makes thermal noise. With an ideal capacitor matched to the same
   impedance at 1 kHz, electrode noise would look like 0.95 µV instead of
   2.51 µV.
2. **The amplifier is quieter than the brain needs.** A real in-vivo channel is
   over four times noisier than the front end's own floor, because neural
   background dominates. Cutting the amplifier's bias current to a quarter
   raises that channel's noise by 4 %. This is the trade U3 turns into a Pareto
   curve.
3. **Halving the bias current does not, by itself, raise an amplifier's total
   noise.** The noise density goes up by √2 and the bandwidth halves, so the
   two cancel; the NEF does not move either. The cost only appears when the
   bandwidth is held fixed.

Findings 2 and 3 can be re-run with `make u1-key ARGS="..."`; see the
[prediction checks](docs/U1_design.md#6-prediction-checks).

![Impedance magnitude and phase of three electrode models, analytic and ngspice](figures/u1_electrode_impedance.png)

*Electrode impedance: the measured fit in saline, the ideal-capacitor version
with the same |Z| at 1 kHz, and the fit after implantation. Lines: analytic
model. Markers: ngspice.*

![Input-referred noise density and the spike-band noise budget](figures/u1_noise_budget.png)

*Left: noise density referred to the tissue signal, by source, with ngspice
points. Right: spike-band noise by electrode model. Units: nV/√Hz and µV rms.*

![Offset tolerance of AC and DC coupling, and recovery from an offset step](figures/u1_coupling.png)

*Left: output DC level against electrode offset for three coupling choices.
Right: emulated recovery after a 50 mV offset step at two high-pass corners.*

![Spectrum and noise of a real in-vivo channel before and after the emulated front end](figures/u1_emulator_nason.png)

*Dataset: Nason et al. (2020), one channel of monkey W, 10 s at 30 kHz, no
split. The emulated front end barely changes a real channel's noise, at 18 µW
or at 4.5 µW.*

**Limits of these numbers.** The amplifier model has no 1/f noise, rails are a
hard clip, and the emulator adds noise to a recording that already has its own.
More in [docs/U1_design.md](docs/U1_design.md#limitations).

### U2: how little the ADC can do, and whether spikes need counting at all

Ground truth comes from a MEArec simulation (32 channels, 16 units, 60 s),
passed through the U1 front end and an ADC model. Thresholds are set on the
first 10 s of each channel and scored on the other 50 s. The spiking-band-power
comparison uses the Nason data, with 5-fold cross-validation over blocks of
trials.

<!-- BEGIN U2_RESULTS -->
| Quantity | Value | How it is defined |
|---|---|---|
| Ground-truth recording | 32 channels, 16 units, 60 s | MEArec simulation; thresholds set on the first 10 s, 28,820 target spikes scored on the rest |
| Detection F1 at in-vivo noise (13 µV) | threshold 0.63 (0.58 to 0.68); NEO 0.64 (0.58 to 0.69) | causal, 30 kS/s, 10 bits; pooled over channels with a 95 % bootstrap interval |
| The same with a zero-phase filter | 0.66 (0.61 to 0.71) | what an offline analysis reports and an implant cannot run |
| Threshold F1 against background noise | 0.82 / 0.89 / 0.75 / 0.63 / 0.38 / 0.19 | at 0, 5, 10, 13, 20, 30 µV rms |
| Threshold F1 against ADC bits | 0.63 / 0.63 / 0.63 / 0.61 / 0.12 | at 12, 10, 8, 6, 5 bits over ±1 mV (steps of 0.5, 2, 8, 31 and 62 µV) |
| Threshold F1 against sample rate | 0.63 / 0.63 / 0.61 / 0.53 | at 30, 15, 10, 5 kS/s with no anti-alias filter beyond the amplifier |
| Tracking the largest unit on a channel | crossings 0.61; SBP 0.50 | correlation with its firing at 13 µV; crossings at 30 kS/s, SBP from a 300 Hz to 1 kHz amplifier sampled at 2 kS/s |
| Fixed point against floating point | threshold F1 0.632 against 0.634; SBP r = 0.999 | integer-only paths; accumulators of 29 bits at 30 kS/s and 18 bits at 2 kS/s |
| Offset from truncating inside the 30 kS/s filter | 131 codes | against 0.008 with rounding and six guard bits |
| SBP recomputed from the paper's broadband | largest error 1e-11 | against the SBP stored with the Nason simulation; identical to rounding |
| Correlation with the largest unit, in vivo | SBP 0.75; crossings 0.19 | one channel, three sorted units; the largest is 580 µV peak to peak |
| Finger velocity decoded from 96 channels | SBP R² 0.47 ± 0.01; crossings 0.46 ± 0.03; both 0.52 | same ridge readout, 5-fold cross-validation over blocks of trials, ± fold SEM |
<!-- END U2_RESULTS -->

This table is generated from [results/u2_metrics.json](results/u2_metrics.json)
by `make readme`.

Four findings:

1. **Detection is limited by the brain, not the converter.** Cutting the ADC
   from 10 bits to 6 costs 0.02 of F1. Raising the neural background from 13 to
   20 µV costs 0.25.
2. **A causal filter is not the problem U0 suggested.** With a gentle 2nd-order
   high-pass, causal detection scores 0.63 against 0.66 for the zero-phase
   filter. The large loss seen in U0 belonged to its 4th-order filter.
3. **Spiking-band power at 2 kS/s decodes finger velocity as well as threshold
   crossings at 30 kS/s**, and the two together do better than either. It is
   not uniformly better: at in-vivo noise it tracks a single unit less closely
   than crossings do.
4. **Integer arithmetic has a trap.** Truncating products inside the 30 kS/s
   high-pass shifts its output by 131 ADC codes, because the feedback loop
   multiplies a half-step bias by 264. Rounding fixes it, and the same filter
   at 2 kS/s barely has the problem.

The exact commands are in the
[prediction checks](docs/U2_design.md#5-prediction-checks).

![Detection F1 against background noise, and precision-recall curves](figures/u2_detection_f1.png)

*Left: F1 against neural background noise for two causal detectors and the
zero-phase reference. Right: precision against recall as each detector's
setting is swept, at 13 µV.*

![Detection F1 against ADC bits and sample rate](figures/u2_adc_sweeps.png)

*F1 at 13 µV background noise as the ADC's resolution (left) and sample rate
(right) are reduced one at a time.*

![Spiking-band power against threshold crossings on the Nason data and MEArec](figures/u2_sbp_vs_crossings.png)

*Top: which unit each feature follows, in the paper's simulation and in vivo.
Bottom left: tracking the largest unit on MEArec. Bottom right: finger velocity
decoded from each feature with the same linear readout.*

![Fixed-point error against guard bits and coefficient width](figures/u2_fixed_point.png)

*Left: DC error of an integer-only high-pass with truncation and with rounding.
Right: how many coefficient bits each path needs.*

**Limits of these numbers.** MEArec is a simulation with constant firing rates
and little LFP, the 50 µV target cut-off is a choice that moves F1, and the NEO
detector was not retuned for each ADC setting. More in
[docs/U2_design.md](docs/U2_design.md#limitations).

### U3: what a chain costs, and the cheapest one that still decodes

A per-stage power model (amplifier, ADC, logic, radio) prices 151 chain
configurations, and a bridge measured on MEArec carries each chain's effect onto
the recorded Nason and NoMAD features. Each configuration is then decoded with
the U2 ridge readout and 5-fold cross-validation over contiguous blocks of
trials.

<!-- BEGIN U3_RESULTS -->
| Quantity | Value | How it is defined |
|---|---|---|
| Design space | 115 configurations, 36 more infeasible | feature x amplifier current x ADC bits x sample rate; infeasible means the wideband amplifier cannot reach 7.5 kHz at that current |
| Power model constants | 1.8 V, NEF 4, 50 fJ/step, 1 pJ/multiply, 10 pJ/bit | assumptions, with sources in docs/U3_design.md |
| Nason, finger velocity: conventional chain | R² 0.462 at 19.63 µW | crossings, 10 µA, 10 b, 30 kS/s |
| Nason, finger velocity: cheapest within 5% | R² 0.444 at 0.48 µW (40.6 times less) | SBP, 0.25 µA, 8 b, 2 kS/s |
| Nason, finger velocity: most accurate | R² 0.519 at 19.81 µW | both, 10 µA, 10 b, 30 kS/s |
| NoMAD session 1, cursor velocity: conventional chain | R² 0.336 at 19.63 µW | crossings, 10 µA, 10 b, 30 kS/s |
| NoMAD session 1, cursor velocity: cheapest within 5% | R² 0.324 at 4.07 µW (4.8 times less) | crossings, 2 µA, 8 b, 30 kS/s |
| NoMAD session 2, cursor velocity: conventional chain | R² 0.571 at 19.63 µW | crossings, 10 µA, 10 b, 30 kS/s |
| NoMAD session 2, cursor velocity: cheapest within 5% | R² 0.543 at 3.43 µW (5.7 times less) | crossings, 1 µA, 10 b, 30 kS/s |
| Streaming every sample instead | 22.54 µW, of which 3.00 µW is radio | 300 kbit/s per channel, against 240 bit/s for the cheapest match |
| Fixed decoder across the two NoMAD sessions | R² -0.01 and -0.07 | trained on one, tested on the other, 274 days apart, no recalibration |
| Samples of a real channel outside the ±1 mV ADC range | 6.4% wideband; 0.00% through the 300 Hz to 1 kHz amplifier | Nason in-vivo broadband, RMS 972 µV; the wideband chain would need more range, hence more bits |
| Bridge check at 0.5 µA | crossings r = 0.28 measured, 0.25 predicted; SBP 0.968 and 0.979 | on MEArec, where the cheaper chain can be simulated directly; crossings against true spike counts, SBP against the reference chain's |
<!-- END U3_RESULTS -->

This table is generated from [results/u3_metrics.json](results/u3_metrics.json)
by `make readme`.

Four findings:

1. **0.48 µW per channel.** A narrowband amplifier at 250 nA, an 8-bit ADC at
   2 kS/s and spiking-band power decode finger velocity within 5 % of a 19.6 µW
   conventional chain, 40.6 times less power.
2. **The saving comes from the feature, not from trimming.** The cheapest
   crossings-only match on the same data is 9.19 µW. Lower current and fewer
   bits buy a factor of 2.1; switching to SBP buys another 19. NoMAD has no
   recorded SBP, so there the saving stops at about 5×.
3. **The amplifier is 93 % of the winner's power.** The ADC, logic and radio
   are already nearly free, so the next gain has to come from a lower NEF.
4. **A fixed decoder does not survive nine months.** Trained on one NoMAD
   session and tested on the other, 274 days apart, the readout scores R² -0.01
   and -0.07. No front-end choice fixes that; it is U6's problem.

The constants can be changed with `make u3-key ARGS="..."`; see the
[prediction checks](docs/U3_design.md#6-prediction-checks).

![Held-out R² against power per channel for every chain configuration](figures/u3_pareto.png)

*Accuracy against µW per channel on Nason (finger velocity) and both NoMAD
sessions (cursor velocity), with the cheapest chain within 5 % of the
conventional one marked.*

![Where the power goes in a few named configurations](figures/u3_power_breakdown.png)

*Share of each configuration's power spent in the amplifier, ADC, logic and
radio, from streaming every sample to the 0.48 µW winner.*

![How features degrade with amplifier current, and what that does to decoding](figures/u3_bridge.png)

*Left: share of the reference chain's real spikes still detected as the
amplifier current falls, on MEArec. Right: held-out R² on Nason against current
for each feature at 8 bits. SBP holds its accuracy to a tenth of the current
crossings need.*

**Limits of these numbers.** The bridge is a model, checked on MEArec at one
current and not on real data. The amplifier model above has no 1/f noise and
holds NEF at 4.0 from 25 nA to 20 µA; the next section shows the 0.48 µW result
depends on both. The 40× rests on one 8.9-minute Nason session, and the
wideband chain was not charged for the ADC range real LFP needs, which is
generous to crossings. More in
[docs/U3_design.md](docs/U3_design.md#limitations).

#### Does the 0.48 µW result survive a real amplifier?

The amplifier behind the 0.48 µW chain has two optimistic simplifications: no
1/f noise, and an NEF of 4 at 250 nA, where it was only measured at 16 µA. In
the winner's 300 Hz to 1 kHz band a 1/f corner `f_c` adds `f_c·ln(f2/f1)/Δf` of
amplifier noise power, 17 % at 100 Hz and 170 % at 1 kHz, so the whole U3
selection was rerun 29 times: 1/f corners of 0 to 3 kHz (checked against
ngspice within 0.3 %) and white-noise NEF 4, 6 and 10, with the worse NEF given
either to every amplifier below the 10 µA reference or only to those below
1 µA, and the corner either fixed at every current or quoted at 0.25 µA and
grown in proportion to current (same transistors, more current). The 10 µA
amplifiers keep NEF 4 and no 1/f, which counts every cheaper chain's extra
noise in full. An independent review of this analysis and the answers to it are
in [docs/review_notes.md](docs/review_notes.md).

<!-- BEGIN U3_SENSITIVITY -->
| | no 1/f | f_c 100 Hz | f_c 300 Hz | f_c 1000 Hz | f_c 3000 Hz |
|---|---|---|---|---|---|
| Nason, R² of the 0.48 µW chain, U3 ridge readout, NEF 4 (match needs 0.439) | 0.444 | 0.440 | 0.432, misses | 0.403, misses | 0.325, misses |
| Nason, R² of the 0.48 µW chain, U3 ridge readout, NEF 6 (match needs 0.439) | 0.408, misses | 0.399, misses | 0.380, misses | 0.321, misses | 0.200, misses |
| Nason, R² of the 0.48 µW chain, U3 ridge readout, NEF 10 (match needs 0.439) | 0.302, misses | 0.282, misses | 0.248, misses | 0.159, misses | 0.044, misses |
| Nason, 0.48 µW chain with U4's Wiener filter, NEF 4: share of the conventional chain's R² [paired 95 % interval on the difference] | 98.7% [-0.027, +0.015] | 97.8% [-0.031, +0.011] | 95.9% [-0.040, +0.002] | 86.9% [-0.082, -0.043], misses | 69.9% [-0.165, -0.124], misses |
| Nason, 0.48 µW chain with U4's Wiener filter, NEF 6: share of the conventional chain's R² [paired 95 % interval on the difference] | 90.3% [-0.067, -0.026], misses | 86.0% [-0.086, -0.047], misses | 82.3% [-0.105, -0.064], misses | 69.0% [-0.169, -0.128], misses | 43.9% [-0.291, -0.246], misses |
| Nason, 0.48 µW chain with U4's Wiener filter, NEF 10: share of the conventional chain's R² [paired 95 % interval on the difference] | 65.2% [-0.188, -0.146], misses | 61.1% [-0.207, -0.165], misses | 53.8% [-0.243, -0.199], misses | 35.2% [-0.332, -0.288], misses | 12.5% [-0.439, -0.399], misses |
| Nason, cheapest match, NEF 4 | SBP 0.25 µA, 0.48 µW (40.6x) | SBP 0.25 µA, 0.48 µW (40.6x) | SBP 0.5 µA, 0.93 µW (21.0x) | SBP 0.5 µA, 1.01 µW (19.4x) | SBP 1 µA, 1.91 µW (10.3x) |
| Nason, cheapest match, NEF 4, corner quoted at 0.25 µA, scaled with current | SBP 0.25 µA, 0.48 µW (40.6x) | SBP 0.25 µA, 0.48 µW (40.6x) | SBP 0.5 µA, 0.93 µW (21.0x) | both 1 µA, 2.46 µW (8.0x) | SBP 10 µA, 18.03 µW (1.1x) |
| Nason, cheapest match, NEF 6 below 10 µA | SBP 0.5 µA, 0.93 µW (21.0x) | SBP 0.5 µA, 1.01 µW (19.4x) | SBP 1 µA, 1.83 µW (10.7x) | both 1 µA, 2.17 µW (9.0x) | both 2 µA, 3.97 µW (4.9x) |
| Nason, cheapest match, NEF 6 below 1 µA | SBP 0.5 µA, 0.93 µW (21.0x) | SBP 0.5 µA, 1.01 µW (19.4x) | SBP 1 µA, 1.83 µW (10.7x) | SBP 1 µA, 1.83 µW (10.7x) | SBP 1 µA, 1.91 µW (10.3x) |
| Nason, cheapest match, NEF 10 below 10 µA | SBP 2 µA, 3.63 µW (5.4x) | SBP 2 µA, 3.63 µW (5.4x) | SBP 2 µA, 3.63 µW (5.4x) | SBP 5 µA, 9.03 µW (2.2x) | both 5 µA, 9.37 µW (2.1x) |
| Nason, cheapest match, NEF 10 below 1 µA | SBP 1 µA, 1.83 µW (10.7x) | SBP 1 µA, 1.83 µW (10.7x) | SBP 1 µA, 1.83 µW (10.7x) | SBP 1 µA, 1.83 µW (10.7x) | SBP 1 µA, 1.91 µW (10.3x) |
| NoMAD session 1, cheapest match, NEF 4 | crossings 2 µA, 4.07 µW (4.8x) | crossings 2 µA, 4.07 µW (4.8x) | crossings 2 µA, 4.07 µW (4.8x) | crossings 5 µA, 9.19 µW (2.1x) | crossings 5 µA, 9.47 µW (2.1x) |
| NoMAD session 1, cheapest match, NEF 4, corner quoted at 0.25 µA, scaled with current | crossings 2 µA, 4.07 µW (4.8x) | crossings 5 µA, 9.19 µW (2.1x) | crossings 10 µA, 18.09 µW (1.1x) | crossings 10 µA, 18.09 µW (1.1x) | crossings 10 µA, 18.09 µW (1.1x) |
| NoMAD session 1, cheapest match, NEF 6 below 10 µA | crossings 5 µA, 9.47 µW (2.1x) | crossings 5 µA, 9.47 µW (2.1x) | crossings 5 µA, 9.47 µW (2.1x) | crossings 5 µA, 9.47 µW (2.1x) | crossings 10 µA, 18.09 µW (1.1x) |
| NoMAD session 1, cheapest match, NEF 6 below 1 µA | crossings 2 µA, 4.07 µW (4.8x) | crossings 2 µA, 4.07 µW (4.8x) | crossings 2 µA, 4.07 µW (4.8x) | crossings 5 µA, 9.19 µW (2.1x) | crossings 5 µA, 9.47 µW (2.1x) |
| NoMAD session 1, cheapest match, NEF 10 below 10 µA | crossings 10 µA, 18.09 µW (1.1x) | crossings 10 µA, 18.09 µW (1.1x) | crossings 10 µA, 18.09 µW (1.1x) | crossings 10 µA, 18.09 µW (1.1x) | crossings 10 µA, 18.09 µW (1.1x) |
| NoMAD session 1, cheapest match, NEF 10 below 1 µA | crossings 2 µA, 4.07 µW (4.8x) | crossings 2 µA, 4.07 µW (4.8x) | crossings 2 µA, 4.07 µW (4.8x) | crossings 5 µA, 9.19 µW (2.1x) | crossings 5 µA, 9.47 µW (2.1x) |
| NoMAD session 2, cheapest match, NEF 4 | crossings 1 µA, 3.43 µW (5.7x) | crossings 2 µA, 3.79 µW (5.2x) | crossings 2 µA, 3.79 µW (5.2x) | crossings 2 µA, 4.07 µW (4.8x) | crossings 5 µA, 9.19 µW (2.1x) |
| NoMAD session 2, cheapest match, NEF 4, corner quoted at 0.25 µA, scaled with current | crossings 1 µA, 3.43 µW (5.7x) | crossings 2 µA, 4.07 µW (4.8x) | crossings 2 µA, 4.07 µW (4.8x) | crossings 10 µA, 18.06 µW (1.1x) | crossings 10 µA, 18.06 µW (1.1x) |
| NoMAD session 2, cheapest match, NEF 6 below 10 µA | crossings 5 µA, 9.19 µW (2.1x) | crossings 5 µA, 9.19 µW (2.1x) | crossings 5 µA, 9.19 µW (2.1x) | crossings 5 µA, 9.19 µW (2.1x) | crossings 10 µA, 18.06 µW (1.1x) |
| NoMAD session 2, cheapest match, NEF 6 below 1 µA | crossings 1 µA, 3.43 µW (5.7x) | crossings 2 µA, 3.79 µW (5.2x) | crossings 2 µA, 3.79 µW (5.2x) | crossings 2 µA, 4.07 µW (4.8x) | crossings 5 µA, 9.19 µW (2.1x) |
| NoMAD session 2, cheapest match, NEF 10 below 10 µA | crossings 10 µA, 18.06 µW (1.1x) | crossings 10 µA, 18.06 µW (1.1x) | crossings 10 µA, 18.06 µW (1.1x) | crossings 10 µA, 18.06 µW (1.1x) | crossings 10 µA, 18.06 µW (1.1x) |
| NoMAD session 2, cheapest match, NEF 10 below 1 µA | crossings 1 µA, 3.43 µW (5.7x) | crossings 2 µA, 3.79 µW (5.2x) | crossings 2 µA, 3.79 µW (5.2x) | crossings 2 µA, 4.07 µW (4.8x) | crossings 5 µA, 9.19 µW (2.1x) |
| Fine scan, 0.48 µW chain, U3 ridge readout | misses from f_c 140 Hz at NEF 4, or from NEF 4.4 with no 1/f | | | | |
| Unstressed case reproduces the U3 table above | yes | | | | |
<!-- END U3_SENSITIVITY -->

This table is generated from
[results/u3_sensitivity.json](results/u3_sensitivity.json) by `make readme`;
`make u3-sensitivity` recomputes the cases whose code or settings changed
(about two hours for all of them; `ARGS=--fresh` forces it).

1. **The 0.48 µW claim is fragile.** With U3's ridge readout it holds with
   NEF 4 up to a 1/f corner of 130 Hz and misses from 140 Hz, or from a
   white-noise NEF of 4.4 (fine scan). At 100 Hz it passes by 0.0016 in R²,
   less than a twentieth of the width of the paired 95 % interval that the
   same comparison gets with U4's Wiener filter: the pass is not resolved. Both thresholds correspond to the same NEF measured the
   datasheet way (1/f included), about 3.85 for this amplifier, against 3.53
   in the model; that is the number a measurement would have to beat.
2. **The verdict depends on the decoder.** With U4's Wiener filter the same
   chain keeps 95.9 % of the conventional chain's R² at a 300 Hz corner and
   still matches; it misses at 1 kHz (86.9 %) and at NEF 6 (90.3 %), where the
   paired interval excludes zero.
3. **SBP stays the cheaper feature; the factor of 40 does not survive.** On
   Nason the cheapest SBP-only chain never costs more than the cheapest
   crossings-only chain, in all 29 cases, but it needs more current: 0.5 µA
   for a 300 Hz corner or NEF 6, 1 µA for 3 kHz. If only the sub-microampere
   amplifiers are worse, the saving never drops below 10.3×. If every
   amplifier below 10 µA gets NEF 10, it falls to 2.1×. If the corner is
   quoted at 250 nA and grows with current, no SBP chain below 10 µA matches
   from a 1 kHz corner: the cheapest match is SBP and crossings together at
   1 µA (8.0×), and at 3 kHz only the 10 µA amplifier remains (1.1×).
4. **On NoMAD the crossings winners move up by one or two current steps.**
   Session 1 moves from 2 to 5 µA, session 2 from 1 to 2 and then 5 µA; with
   NEF 4 and a fixed corner the saving falls from 4.8× and 5.7× to 2.1× at
   3 kHz, and to 1.1× under the harsh NEF 10 bound. A worse NEF below 1 µA
   changes nothing there, because every NoMAD winner already uses 1 µA or
   more.
5. **What would settle it is a measurement**, not a model: the NEF (1/f
   included) and the 1/f corner of a real 300 Hz to 1 kHz amplifier at 250 nA
   to 1 µA, and how the corner moves with current. Details in
   [docs/U3_design.md](docs/U3_design.md#7-sensitivity-1f-noise-and-a-worse-nef).

![The 0.48 µW chain's R² and each dataset's cheapest matching chain against 1/f corner and NEF](figures/u3_sensitivity.png)

*Top left: held-out R² of the 0.25 µA SBP chain on Nason as a share of the
conventional chain's, for white-noise NEF 4, 6 and 10 against the 1/f corner,
with U3's ridge readout (solid) and U4's Wiener filter (dashed, with the paired
95 % interval), and the 95 % match threshold. Other panels: power of the
cheapest matching chain on each dataset; solid lines give the worse NEF to
every amplifier below 10 µA, dashed only below 1 µA, triangles the corner
quoted at 0.25 µA and grown with current.*

### U4: does the choice survive better decoders?

Four causal decoders (U3's ridge readout, a tuned Wiener filter, a steady-state
Kalman filter and a 64-unit GRU) are scored on the conventional chain, U3's
choice and the cheapest chains. Folds are contiguous blocks of trials, R² is
pooled over all held-out bins, and 95 % intervals come from resampling trials,
with paired intervals on every difference.

<!-- BEGIN U4_RESULTS -->
| Quantity | Value | How it is defined |
|---|---|---|
| Nason, U3's ridge readout | R² 0.471 [0.446, 0.495] at 19.63 µW; 0.438 [0.412, 0.463] at 0.48 µW | conventional chain, then U3's choice (sbp, 0.25 µA, 8 b, 2 kS/s); paired difference -0.033 [-0.057, -0.010] |
| Nason, Wiener filter | R² 0.478 [0.458, 0.497] at 19.63 µW; 0.472 [0.446, 0.496] at 0.48 µW | conventional chain, then U3's choice (sbp, 0.25 µA, 8 b, 2 kS/s); paired difference -0.006 [-0.027, +0.015] |
| Nason, Kalman filter | R² 0.363 [0.337, 0.389] at 19.63 µW; 0.342 [0.314, 0.368] at 0.48 µW | conventional chain, then U3's choice (sbp, 0.25 µA, 8 b, 2 kS/s); paired difference -0.021 [-0.045, +0.003] |
| Nason, GRU | R² 0.713 [0.689, 0.737] at 19.63 µW; 0.720 [0.695, 0.744] at 0.48 µW | conventional chain, then U3's choice (sbp, 0.25 µA, 8 b, 2 kS/s); paired difference +0.007 [-0.015, +0.032] |
| NoMAD session 2, U3's ridge readout | R² 0.538 [0.413, 0.632] at 19.63 µW; 0.510 [0.393, 0.598] at 3.43 µW | conventional chain, then U3's choice (crossings, 1 µA, 10 b, 30 kS/s); paired difference -0.028 [-0.035, -0.020] |
| NoMAD session 2, Wiener filter | R² 0.650 [0.547, 0.726] at 19.63 µW; 0.632 [0.535, 0.703] at 3.43 µW | conventional chain, then U3's choice (crossings, 1 µA, 10 b, 30 kS/s); paired difference -0.018 [-0.023, -0.012] |
| NoMAD session 2, Kalman filter | R² 0.653 [0.540, 0.737] at 19.63 µW; 0.637 [0.526, 0.718] at 3.43 µW | conventional chain, then U3's choice (crossings, 1 µA, 10 b, 30 kS/s); paired difference -0.015 [-0.020, -0.011] |
| NoMAD session 2, GRU | R² 0.655 [0.514, 0.746] at 19.63 µW; 0.643 [0.521, 0.725] at 3.43 µW | conventional chain, then U3's choice (crossings, 1 µA, 10 b, 30 kS/s); paired difference -0.012 [-0.026, +0.006] |
| NoMAD session 1, U3's ridge readout | R² 0.305 [0.271, 0.347] at 19.63 µW; 0.294 [0.260, 0.335] at 4.07 µW | conventional chain, then U3's choice (crossings, 2 µA, 8 b, 30 kS/s); paired difference -0.011 [-0.016, -0.007] |
| NoMAD session 1, Wiener filter | R² 0.539 [0.517, 0.566] at 19.63 µW; 0.532 [0.510, 0.560] at 4.07 µW | conventional chain, then U3's choice (crossings, 2 µA, 8 b, 30 kS/s); paired difference -0.007 [-0.008, -0.005] |
| NoMAD session 1, Kalman filter | R² 0.623 [0.591, 0.643] at 19.63 µW; 0.619 [0.588, 0.638] at 4.07 µW | conventional chain, then U3's choice (crossings, 2 µA, 8 b, 30 kS/s); paired difference -0.004 [-0.006, -0.002] |
| NoMAD session 1, GRU | R² 0.565 [0.547, 0.591] at 19.63 µW; 0.569 [0.550, 0.594] at 4.07 µW | conventional chain, then U3's choice (crossings, 2 µA, 8 b, 30 kS/s); paired difference +0.003 [-0.002, +0.009] |
| Nason, U3's ridge readout, cheapest chain decoded | R² 0.322 [0.288, 0.352] at 0.12 µW | sbp, 0.05 µA, 8 b, 2 kS/s |
| Nason, Wiener filter, cheapest chain decoded | R² 0.341 [0.318, 0.363] at 0.12 µW | sbp, 0.05 µA, 8 b, 2 kS/s |
| Nason, Kalman filter, cheapest chain decoded | R² 0.220 [0.189, 0.248] at 0.12 µW | sbp, 0.05 µA, 8 b, 2 kS/s |
| Nason, GRU, cheapest chain decoded | R² 0.643 [0.608, 0.677] at 0.12 µW | sbp, 0.05 µA, 8 b, 2 kS/s |
| Across sessions, U3's ridge readout | R² -0.018 [-0.058, 0.006] | fitted on NoMAD session 2, tested on NoMAD session 1, 274 days apart, no recalibration |
| Across sessions, Wiener filter | R² 0.239 [0.227, 0.248] | fitted on NoMAD session 2, tested on NoMAD session 1, 274 days apart, no recalibration |
| Across sessions, Kalman filter | R² 0.119 [0.094, 0.140] | fitted on NoMAD session 2, tested on NoMAD session 1, 274 days apart, no recalibration |
| Across sessions, GRU | R² 0.131 [0.121, 0.141] | fitted on NoMAD session 2, tested on NoMAD session 1, 274 days apart, no recalibration |
| Across sessions, U3's ridge readout | R² -0.070 [-0.143, -0.010] | fitted on NoMAD session 1, tested on NoMAD session 2, 274 days apart, no recalibration |
| Across sessions, Wiener filter | R² 0.245 [0.184, 0.292] | fitted on NoMAD session 1, tested on NoMAD session 2, 274 days apart, no recalibration |
| Across sessions, Kalman filter | R² 0.092 [-0.039, 0.188] | fitted on NoMAD session 1, tested on NoMAD session 2, 274 days apart, no recalibration |
| Across sessions, GRU | R² 0.079 [0.063, 0.094] | fitted on NoMAD session 1, tested on NoMAD session 2, 274 days apart, no recalibration |
| Compute, U3's ridge readout | 480 multiplies per bin, 0.0001 µW per channel | Nason, 96 channels, 50 ms bins, 1 pJ per multiply, if run on the implant |
| Compute, Wiener filter | 960 multiplies per bin, 0.0002 µW per channel | Nason, 96 channels, 50 ms bins, 1 pJ per multiply, if run on the implant |
| Compute, Kalman filter | 196 multiplies per bin, 0.0000 µW per channel | Nason, 96 channels, 50 ms bins, 1 pJ per multiply, if run on the implant |
| Compute, GRU | 30784 multiplies per bin, 0.0064 µW per channel | Nason, 96 channels, 50 ms bins, 1 pJ per multiply, if run on the implant |
| Evaluation | 5 folds, 1000 bootstrap resamples, seed 0 | folds are contiguous blocks of trials; intervals are 95 %, from resampling trials (NoMAD: recording segments) |
<!-- END U4_RESULTS -->

This table is generated from [results/u4_metrics.json](results/u4_metrics.json)
by `make readme`.

Four findings:

1. **U3's choice survives the three tuned decoders.** On Nason the 0.48 µW
   chain keeps 93 to 101 % of the conventional chain's R². With the Wiener
   filter, Kalman filter and GRU the paired difference includes zero. With U3's
   own ridge readout under U4's folds it loses 7 % (−0.033 [−0.057, −0.010]),
   beyond the 5 % rule U3 used to pick it. The better the decoder, the less the
   cheap chain loses.
2. **On finger movements, the decoder matters more than the front end.** The
   GRU scores 0.72 on the 0.48 µW chain where the best linear decoder scores
   0.47. Even the 0.12 µW chain under the GRU (0.643) beats the 19.63 µW chain
   under any linear decoder (0.478 at best).
3. **The Kalman filter is a bet on its model.** It is the best decoder on NoMAD
   session 1 (0.623), whose cursor velocity is smooth, and the worst on Nason
   (0.363), whose finger velocity is bursts between holds.
4. **Moved to another session, every decoder mostly fails.** Fitted on one NoMAD
   session and tested on the other, the best (the Wiener filter, 0.239 and
   0.245) keeps under half of its within-session R²; the GRU and Kalman filter
   transfer worse. This goes to U6.

The decoders are nearly free in power: the GRU, the most expensive, adds 1.3 %
to the 0.48 µW chain. The exact commands are in the
[prediction checks](docs/U4_design.md#5-prediction-checks).

![Held-out R² with 95 % intervals for every decoder and chain](figures/u4_decoders.png)

*R² for each decoder on the conventional chain, U3's choice and cheaper chains,
on Nason and both NoMAD sessions; intervals from resampling trials.*

![True velocity against each decoder's held-out prediction](figures/u4_traces.png)

*A stretch of held-out finger velocity: the linear decoders wobble in the holds
and undershoot the bursts; the GRU sits at zero and then follows.*

![R² within a session against the same decoder moved to the other NoMAD session](figures/u4_cross_session.png)

*Each decoder fitted on one NoMAD session and tested on the other, 274 days
apart, with no recalibration, beside its within-session score.*

**Limits of these numbers.** These are offline reconstructions, not closed-loop
control. The GRU result depends on its size: with 8 hidden units instead of 64,
U3's choice loses 0.098. Each configuration uses one draw of the bridge, and
NoMAD session 2 has only 16 segments, so only its paired differences are tight.
More in [docs/U4_design.md](docs/U4_design.md#limitations).

### U5: can the chain keep recording while the implant stimulates?

A 60 µA stimulation pulse puts millivolts on every electrode of its own array,
against spikes of tens of microvolts. U5 models how the artifact gets there,
simulates the front end saturating and recovering (ngspice and a Python model
that agree), removes the artifact with a multiplier-free adaptive template
canceller, and measures what is left in the features and in the decoder's
output. Reasoning and prediction checks: [docs/U5_design.md](docs/U5_design.md).

<!-- BEGIN U5_RESULTS -->
| Quantity | Value | How it is defined |
|---|---|---|
| Artifact on the stimulating array | 9.9 mV median (6.2 to 39.8) | 60 µA monopolar pulse, 12 nC per phase, tissue 0.3 S/m (assumed); 100% of channels past the ADC's ±1 mV, 72% past the amplifier's ±8 mV |
| Artifact, stimulating electrode 5 mm away | 3.1 mV median (2.3 to 5.0) | 60 µA monopolar pulse, 12 nC per phase, tissue 0.3 S/m (assumed); 100% of channels past the ADC's ±1 mV, 0% past the amplifier's ±8 mV |
| Artifact, stimulating electrode 20 mm away | 0.8 mV median (0.7 to 0.9) | 60 µA monopolar pulse, 12 nC per phase, tissue 0.3 S/m (assumed); 0% of channels past the ADC's ±1 mV, 0% past the amplifier's ±8 mV |
| Recovery time, 0.48 µW chain | 2.95 ms (ngspice 2.94 ms, 2.87 ms with the electrode in series) | 30 mV artifact; from the end of the pulse until the output stays within ±13 µV at the input; high-pass corner 300 Hz |
| Recovery time, conventional chain | 1.01 ms (ngspice 1.01 ms, 1.23 ms with the electrode in series) | 30 mV artifact; from the end of the pulse until the output stays within ±13 µV at the input; high-pass corner 1 Hz |
| Python model against ngspice | recovery times within 4 µs | both chains, 7 amplitudes from 0.1 to 100 mV, ideal source |
| SBP while stimulating, no treatment | shift +16.57 noise floors, 100% of samples kept | 30 mV artifact, 100 pulses per second, MEArec, 32 channels; shift is the mean change of a stimulated 50 ms bin |
| SBP while stimulating, blanking | shift -0.04 noise floors, 60% of samples kept | 30 mV artifact, 100 pulses per second, MEArec, 32 channels; shift is the mean change of a stimulated 50 ms bin |
| SBP while stimulating, template canceller | shift -0.04 noise floors, 86% of samples kept | 30 mV artifact, 100 pulses per second, MEArec, 32 channels; shift is the mean change of a stimulated 50 ms bin |
| Same on a real recording | no treatment +14.83, blanking -0.03, template canceller +0.00 | SBP shift in noise floors, Nason in-vivo channel, 30 mV artifact, 91 stimulated bins |
| Decoding, 0.48 µW chain, no stimulation | R² 0.718 (GRU), R² 0.450 (Wiener filter) | Nason, finger velocity; the stimulated bins of the held-out folds, before any artifact is added |
| Decoding, 0.48 µW chain, no treatment | R² -0.252, change -0.970 [-1.075, -0.882]; refitted R² 0.005, change -0.713 [-0.747, -0.680] | GRU, stimulating electrode on the same array; decoder fitted without stimulation, then refitted with it on; change is paired, against no stimulation |
| Decoding, 0.48 µW chain, blanking | R² 0.579, change -0.139 [-0.168, -0.111]; refitted R² 0.679, change -0.039 [-0.064, -0.014] | GRU, stimulating electrode on the same array; decoder fitted without stimulation, then refitted with it on; change is paired, against no stimulation |
| Decoding, 0.48 µW chain, template canceller | R² 0.627, change -0.091 [-0.115, -0.067]; refitted R² 0.707, change -0.011 [-0.032, +0.009] | GRU, stimulating electrode on the same array; decoder fitted without stimulation, then refitted with it on; change is paired, against no stimulation |
| Decoding, 0.48 µW chain, Wiener filter | blanking -0.146, refitted -0.080; template canceller -0.082, refitted -0.072 | change in R², same array |
| Decoding, 0.48 µW chain, other geometries | 5 mm away: blanking -0.147, template canceller -0.023; 20 mm away: blanking -0.116, template canceller -0.042 | change in R², GRU fitted without stimulation |
| Decoding, conventional chain, no stimulation | R² 0.724 (GRU), R² 0.476 (Wiener filter) | Nason, finger velocity; the stimulated bins of the held-out folds, before any artifact is added |
| Decoding, conventional chain, no treatment | R² -0.260, change -0.984 [-1.062, -0.911]; refitted R² 0.423, change -0.302 [-0.369, -0.245] | GRU, stimulating electrode on the same array; decoder fitted without stimulation, then refitted with it on; change is paired, against no stimulation |
| Decoding, conventional chain, blanking | R² 0.614, change -0.110 [-0.146, -0.079]; refitted R² 0.699, change -0.025 [-0.044, -0.006] | GRU, stimulating electrode on the same array; decoder fitted without stimulation, then refitted with it on; change is paired, against no stimulation |
| Decoding, conventional chain, template canceller | R² 0.351, change -0.374 [-0.434, -0.313]; refitted R² 0.692, change -0.033 [-0.054, -0.010] | GRU, stimulating electrode on the same array; decoder fitted without stimulation, then refitted with it on; change is paired, against no stimulation |
| Decoding, conventional chain, Wiener filter | blanking -0.023, refitted +0.002; template canceller -0.035, refitted -0.026 | change in R², same array |
| Decoding, conventional chain, other geometries | 5 mm away: blanking -0.160, template canceller -0.329; 20 mm away: blanking -0.216, template canceller -0.136 | change in R², GRU fitted without stimulation |
| Canceller cost, 0.48 µW chain | 0.004 µW per channel (0.8% of the chain), 224 bits of memory | 2 additions per sample and no multiplier, each charged as a 1 pJ multiply; an upper bound until U7 |
| Canceller cost, conventional chain | 0.060 µW per channel (0.3% of the chain), 4800 bits of memory | 2 additions per sample and no multiplier, each charged as a 1 pJ multiply; an upper bound until U7 |
| Integer canceller against floating point | largest difference 0.29 LSB; SBP correlation 0.9984 | one MEArec channel, 20 s, 14-bit template; the integer version is the reference for U7 |
<!-- END U5_RESULTS -->

![Artifact amplitude against distance and across the stimulating array](figures/u5_artifact.png)

*Peak artifact at each recording electrode against distance from a 60 µA pulse, and its spread across the stimulating array; tissue conductivity 0.3 S/m (assumed). On the same array every channel passes the ADC's ±1 mV range.*

![Each chain's response to one pulse in the model and in ngspice, and recovery time against amplitude](figures/u5_recovery.png)

*One pulse through each chain in the Python model and in ngspice, which agree to within 4 µs, and recovery time against artifact amplitude. The 0.48 µW chain's 300 Hz high-pass corner makes it the slower to recover: 2.95 ms against 1.01 ms at 30 mV.*

![A real recording with an injected artifact before and after each treatment, and what each leaves in SBP](figures/u5_cancellation.png)

*The Nason in-vivo channel with an injected 30 mV artifact, untreated, blanked and template-cancelled, and the SBP shift each leaves. Untreated, SBP rises by 14.8 noise floors; blanking and the canceller both bring it back to within 0.04, but blanking keeps 60 % of the samples where the canceller keeps 86 %.*

![Decoding R² on stimulated bins for each chain, treatment and stimulation geometry](figures/u5_decoding.png)

*GRU and Wiener-filter R² on stimulated bins for each chain, treatment and stimulation geometry, fitted without stimulation and refitted with it on. With the canceller and a refitted GRU the 0.48 µW chain scores 0.707 against 0.718 without stimulation; a decoder never shown stimulation loses 0.09 to 0.37.*

### U6: does decoding survive an aging electrode?

An implanted electrode does not stay as it went in: tissue encapsulates it, its
impedance rises and the spikes it sees shrink. U6 models that aging on MEArec
through the U1 front end, carries its effect onto the recorded Nason and NoMAD
features with the bridge, and scores decoders fitted at week 0 on data aged by
the model, left alone, behind a running z-score stabiliser and refitted. The real
NoMAD session pair, 273.9 days apart, is the one measured point to compare with.
Reasoning and prediction checks: [docs/U6_design.md](docs/U6_design.md).

<!-- BEGIN U6_RESULTS -->
| Quantity | Value | How it is defined |
|---|---|---|
| Electrode after encapsulation | 218 to 540 kΩ at 1 kHz; front-end noise 3.4 to 7.9 µV | Randles electrode plus a series sheath solved for a 2.48-fold rise (Barrese 2013; assumption); noise over 300 Hz to 7.5 kHz referred to the tissue signal, conventional chain |
| Spike amplitude at week 39 | median 0.87 of week 0 (0.55 to 0.98) | 2.4% lost per month on average (Chestek 2011; assumption), each channel at its own rate; 10th to 90th percentile of channels |
| Crossings kept by the settled electrode | 79% at amplitude 1, 53% at amplitude 0.8, 22% at amplitude 0.5 | MEArec, 32 channels, 13 µV background, thresholds recalibrated; share of the week-0 chain's detections of real spikes |
| Bridge check at amplitude 0.5 | SBP 0.114 simulated, 0.113 bridged; crossings 0.120 simulated, 0.116 bridged | correlation of the 50 ms feature with the true spike count, mean over MEArec channels: the aged feature simulated directly against the bridge's prediction from the week-0 feature |
| R², 0.48 µW chain, Nason, Wiener | week 0: 0.472; week 39: 0.335 left alone, 0.365 with running z-score (+0.030 [+0.023, +0.038]), 0.358 refitted; week 104: 0.188 left alone, 0.230 with running z-score | 0.48 µW per channel; decoder fitted at week 0, tested on held-out blocks aged by the model; paired 95 % interval against left alone |
| R², 0.48 µW chain, Nason, GRU | week 0: 0.720; week 39: 0.587 left alone, 0.627 with running z-score (+0.040 [+0.028, +0.053]), 0.631 refitted; week 104: 0.395 left alone, 0.450 with running z-score | 0.48 µW per channel; decoder fitted at week 0, tested on held-out blocks aged by the model; paired 95 % interval against left alone |
| R², conventional chain, Nason, Wiener | week 0: 0.478; week 39: 0.251 left alone, 0.327 with running z-score (+0.076 [+0.067, +0.085]), 0.351 refitted; week 104: 0.132 left alone, 0.246 with running z-score | 19.63 µW per channel; decoder fitted at week 0, tested on held-out blocks aged by the model; paired 95 % interval against left alone |
| R², conventional chain, Nason, GRU | week 0: 0.713; week 39: 0.208 left alone, 0.544 with running z-score (+0.336 [+0.309, +0.364]), 0.587 refitted; week 104: 0.009 left alone, 0.394 with running z-score | 19.63 µW per channel; decoder fitted at week 0, tested on held-out blocks aged by the model; paired 95 % interval against left alone |
| R², conventional chain, NoMAD session 2, Wiener | week 0: 0.650; week 39: 0.338 left alone, 0.584 with running z-score (+0.247 [+0.209, +0.291]), 0.596 refitted; week 104: 0.236 left alone, 0.489 with running z-score | 19.63 µW per channel; decoder fitted at week 0, tested on held-out blocks aged by the model; paired 95 % interval against left alone |
| R², conventional chain, NoMAD session 2, GRU | week 0: 0.655; week 39: 0.261 left alone, 0.630 with running z-score (+0.369 [+0.263, +0.451]), 0.578 refitted; week 104: 0.172 left alone, 0.561 with running z-score | 19.63 µW per channel; decoder fitted at week 0, tested on held-out blocks aged by the model; paired 95 % interval against left alone |
| Real session pair, ridge | -0.018 left alone, 0.092 with running z-score, 0.208 with 10 aligned latents (+0.226 [+0.185, +0.289]), 0.305 refitted | NoMAD, fitted on session2, tested on session1 273.9 days later; alignment from the first 300 s without labels; refitted: held-out blocks within the later session |
| Real session pair, Wiener | 0.239 left alone, 0.257 with running z-score, 0.456 with 10 aligned latents (+0.216 [+0.187, +0.241]), 0.539 refitted | NoMAD, fitted on session2, tested on session1 273.9 days later; alignment from the first 300 s without labels; refitted: held-out blocks within the later session |
| Real session pair, Kalman | 0.119 left alone, 0.200 with running z-score, 0.508 with 10 aligned latents (+0.388 [+0.339, +0.426]), 0.623 refitted | NoMAD, fitted on session2, tested on session1 273.9 days later; alignment from the first 300 s without labels; refitted: held-out blocks within the later session |
| Real session pair, GRU | 0.131 left alone, 0.233 with running z-score, 0.457 with 10 aligned latents (+0.326 [+0.295, +0.344]), 0.565 refitted | NoMAD, fitted on session2, tested on session1 273.9 days later; alignment from the first 300 s without labels; refitted: held-out blocks within the later session |
| Stimulation shift, Wiener | loss -0.082 left alone, -0.057 with running z-score, -0.045 [-0.059, -0.032] gated by the stimulator, -0.072 refitted | U5's test: 0.48 µW chain, stimulating electrode on the same array, template canceller, decoder fitted before stimulation; R² on stimulated bins against the same decoder with no stimulation |
| Stimulation shift, GRU | loss -0.091 left alone, -0.035 with running z-score, -0.025 [-0.042, -0.010] gated by the stimulator, -0.011 refitted | U5's test: 0.48 µW chain, stimulating electrode on the same array, template canceller, decoder fitted before stimulation; R² on stimulated bins against the same decoder with no stimulation |
| Changed assumptions | stabiliser gain +0.015 to +1.020; 0.48 µW chain at least as good as the conventional chain in 10 of 10; worst case R² 0.331 (background noise up 1.53 times) | 9 assumptions changed one at a time; GRU on Nason at week 39; both chains compared with the running z-score |
| Stabiliser cost | 0.00034 µW per channel (0.07% of the 0.48 µW chain), 44 register bits; latent projection 0.00020 µW | 17 add or shift steps per 50 ms bin and no multiplier, each charged as a 1 pJ multiply (an upper bound); the alignment's axes are found outside the implant |
<!-- END U6_RESULTS -->

![Electrode impedance fresh and settled, spike amplitude against weeks, and crossings kept against amplitude](figures/u6_aging_model.png)

*The aging model: |Z| at 1 kHz rises from 218 to 540 kΩ as the sheath settles, spike amplitude declines by 2.4 % per month on average, and on MEArec the settled electrode alone keeps 79 % of crossings. Front-end noise of the conventional chain rises from 3.4 to 7.9 µV.*

![R² against simulated weeks for both chains, left alone, stabilised and refitted](figures/u6_r2_vs_weeks.png)

*The done-criterion. At week 39 the 0.48 µW chain's GRU scores 0.587 left alone, 0.627 stabilised and 0.631 refitted (week 0: 0.720); the conventional chain falls from 0.713 to 0.208 left alone and recovers to 0.544 stabilised.*

![The real NoMAD session pair next to the same gap simulated](figures/u6_cross_session.png)

*Across the real 273.9-day gap the z-score lifts the Wiener filter only from 0.239 to 0.257, while 10 aligned latents reach 0.456 against 0.539 refitted: the channel-to-neuron map changed, not the channel gains.*

![GRU at week 39 under nine changed assumptions](figures/u6_robustness.png)

*The GRU on Nason at week 39 under nine assumptions changed one at a time, for both chains. The stabiliser helped in all 20 cases; the worst is a background 1.53 times louder, which leaves the stabilised 0.48 µW chain at 0.331.*

![U5's stimulation shift behind the plain and the gated z-score, against refitting](figures/u6_stimulation.png)

*U5's same-array stimulation shift. A z-score gated by the stimulator cuts the GRU's loss from 0.091 to 0.025, against 0.011 for a decoder refitted with stimulation on.*

### U7: the winning chain in hardware, bit for bit

U7 implements the 0.48 µW chain's digital half, U5's template canceller and
U2's spiking-band power, in SystemVerilog: one pipelined datapath shared by
every channel, with each channel's state in RAM. Verilator runs it against the
integer Python reference on 10 minutes of 96 real Neuralink channels with U5's
stimulation artifacts added, Yosys and nextpnr place it on a Lattice ECP5
(LFE5U-25F), and gate-level toggle counts give an ASIC power estimate from
assumed energies. Nothing ran on hardware, and the placed-and-routed netlist
was not simulated.
Reasoning and prediction checks: [docs/U7_design.md](docs/U7_design.md).

<!-- BEGIN U7_RESULTS -->
| Quantity | Value | How it is defined |
|---|---|---|
| RTL against Python | 0 mismatches in 347,904,000 values | 96 channels x 600 s of the Neuralink clips (743 clips; band-passed 300 Hz to 1 kHz, sampled at 2 kS/s, 10-bit codes divided by 4 to 8 bits; no voltage scale), U5's stimulation artifacts added at 100 pulses per second (seed 0); canceller output, blanking flag and filter output per sample, sum and count per 50 ms bin; Verilator 5.054 against `neurochain.rtl.spec.ChainSpec.reference` |
| Worst-case stimulus | 0 mismatches in 185,472 values; filter output reaches 1535 of a bound of 1536 | codes built to drive every register to the largest value it can hold |
| Gate-level netlist against RTL | 0 mismatches in 11,596,800 values | Yosys NAND/NOR netlist (2682 gates, 132 flip-flops) simulated on the first 20 s of the same data |
| Word widths | canceller output 11, filter accumulator 20, filter output 12, bin sum 18 bits; 307 state bits per channel | worst-case bounds derived from the parameters; this data used 11, 19, 11, 14 |
| ECP5 resources, 96 channels | 489 LUT4, 137 flip-flops, 5 of 56 block RAMs, 0 hard multipliers | Yosys 0.71 (`synth_ecp5 -nodsp`) and nextpnr-ecp5 for a Lattice LFE5U-25F, CABGA256, speed grade 6; 733 of 24,288 logic cells; no hardware in the loop |
| Fastest clock (fmax) | 49.8 MHz (48.3 to 50.9) | median and range of 3 placement seeds; 96 channels need 192 kHz; the slowest path is 19.6 ns, of which the block RAM's output delay is 5.8 |
| Other channel counts | 1: 377 LUT4, 0 block RAMs; 8: 449 LUT4, 1 block RAMs; 32: 537 LUT4, 1 block RAMs; 192: 464 LUT4, 8 block RAMs; 1024: 471 LUT4, 20 block RAMs; 2048: 489 LUT4, 39 block RAMs | the same datapath shared by more or fewer channels; one channel alone has its state in flip-flops and LUT RAM |
| Filter products written as `*` | 762 LUT4, or 290 plus 3 hard multipliers | against 489 with shifts and adds (canonical signed digits) |
| Digital energy per sample | 5.25 pJ: logic 1.33, clock 0.38, state memory 3.54 | 922 node toggles (gate-level simulation of the real data) and 177 memory bits per sample, times assumed 1.44 fJ per toggle (2 fF at 1.2 V) and 20 fJ per bit; an ASIC estimate, not the FPGA's power |
| Digital power | 0.0122 µW per channel (0.0012 to 0.122) | dynamic at 2 kS/s plus 0.0017 µW of leakage (assumed 5 pW per gate and per bit); range: every assumed constant a tenth to ten times; the placeholder of U3 and U5 was 0.010 |
| Chain budget | 0.488 to 0.493 µW per channel (0.482 to 0.603) | amplifier 0.450 and ADC 0.026 from U3's model; digital from this estimate; radio word 25 bits per bin as built instead of 12; the amplifier is 91% |
<!-- END U7_RESULTS -->

![One real channel through the RTL and the Python reference, and register widths against bits used](figures/u7_bit_exact.png)

*400 ms of one real channel at the start of a pulse train, stage by stage, with the RTL on the Python line. Across 96 channels × 600 s, 0 of 347,904,000 values differ.*

![LUT4, flip-flops, block RAMs and fmax against channel count on the ECP5](figures/u7_synthesis.png)

*Logic barely grows with channel count because the datapath is shared: 377 LUT4 for one channel, 489 for 96 and 2048, with block RAMs carrying the state. At 96 channels fmax is 49.8 MHz against the 192 kHz needed.*

![Energy per sample by part, digital power under changed assumptions, and the chain budget](figures/u7_power.png)

*Estimated at 0.012 µW per channel (state memory 3.54 of 5.25 pJ per sample), from 0.0012 to 0.122 µW with every assumed constant a tenth to ten times. The chain moves from 0.488 to 0.493 µW; the amplifier is still 91 %.*

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and `make`. Python 3.12 is installed
by uv.

```
make setup     # environment and git hooks
make u0        # download data (65 MB), write the U0 figures, metrics and table
make u1        # U1 figures, metrics, table and netlists (needs ngspice and the Nason data)
make mearec    # generate the MEArec ground-truth recording (about a minute)
make u2        # U2 figures, metrics and table (needs `make mearec` and the Nason data)
make u3        # U3 power sweep, figures, metrics and table (about four minutes)
make u3-sensitivity  # U3 rerun under 1/f noise and worse NEF (about an hour)
make reproduce-offline  # clean-clone check: MEArec plus every test that needs no download
make u4        # U4 decoders, figures, metrics and table (about three minutes)
make u5        # U5 figures, metrics, netlist and table (about a minute; needs ngspice, `make mearec` and the Nason data)
make u6        # U6 aging sweep, figures, metrics and table (about four minutes; needs `make mearec`, the Nason data and both NoMAD sessions)
make u7        # U7 bit-exactness, ECP5 synthesis, power estimate, figures and table (about 1.5 minutes; needs the Neuralink clips from `make data` or `make u0`, plus Verilator, Yosys and nextpnr-ecp5)
make u5-key    # U5 key numbers; ARGS="--adapt-shift 1" changes one setting
make site      # interactive results page in build/site/index.html (no data needed)
make test      # 466 tests; the ones needing data, ngspice or the RTL tools skip if absent
```

U1 needs [ngspice](https://ngspice.sourceforge.io/) (`brew install ngspice`) and
the Nason files, which have to be downloaded in a browser (see Data). U7 needs
[Verilator](https://verilator.org) and [Yosys](https://yosyshq.net/yosys/)
(`brew install verilator yosys`) and
[nextpnr-ecp5](https://github.com/YosysHQ/nextpnr), built from source with
Project Trellis (`brew install prjtrellis`); `NEUROCHAIN_NEXTPNR_ECP5` points
to the binary if it is not on the path.

Minimum tool versions:

| Tool | Minimum | Checked with | Notes |
|---|---|---|---|
| Verilator | 5.020 | 5.020 (Ubuntu 24.04), 5.054 | `--trace-saif`, used only for the gate-level power estimate, needs 5.036; with an older Verilator those two tests skip and `make u7` stops with a message saying so |
| Yosys | 0.33 | 0.33 (Ubuntu 24.04), 0.71 | |
| nextpnr-ecp5 | Ubuntu 24.04's package | 0.11.1, and Ubuntu 24.04's package in CI | |
| ngspice | 42 | 42 (Ubuntu 24.04), 45, 47 | |

On Ubuntu 24.04 `sudo apt-get install ngspice verilator yosys nextpnr-ecp5`
installs all four. `make reproduce-offline` then checks a clean clone: it
generates the MEArec recording, runs every test that needs no download and
fails if any test skips for a reason other than SAIF. CI runs the same target.

`make help` lists every target.

## Data

Data is never committed. `make data` downloads what can be scripted and
verifies every file by SHA-256.

| Dataset | Used in | How it arrives |
|---|---|---|
| [Neuralink Compression Challenge](https://web.archive.org/web/20250901131704/https://content.neuralink.com/compression-challenge/README.html) | U0, U2, U5, U7 | Scripted. Neuralink removed the originals, so the Internet Archive copy is used and its hash pinned |
| [Nason et al. spiking-band-power data](https://doi.org/10.7302/wwya-5q86) | U2, U4 | Browser download (the host blocks scripts), then `make data` verifies it |
| [NoMAD](https://doi.org/10.5061/dryad.q83bk3jtp) | U4, U6 | Browser download, or scripted with a free Dryad API token in `DRYAD_TOKEN` |
| MEArec synthetic recordings | U2 onward | Generated locally by `make mearec`, seeded |

## Layout

```
src/neurochain/
  recording.py          the container every loader returns
  data/                 registry, verified downloader, loaders, synthetic generator
  dsp/                  band-split filters, spectra, spike detection
  frontend/             electrode, amplifier, ngspice runner, emulator,
                        saturation.py (large-signal clipping and recovery)
  adc.py                sampling and quantisation
  features/             causal spike detectors, spiking-band power, scoring
  fixedpoint.py         integer-only versions of the feature paths
  power.py              per-stage power model: amplifier, ADC, logic, radio
  bridge.py             carries a chain's effect onto recorded features,
                        including aged SBP and per-channel crossing loss
  aging.py              electrode encapsulation and amplitude decline model
  stabilise.py          running mean and z-score stabiliser, optional gating
  align.py              principal axes and Procrustes alignment across sessions
  stim/                 pulse.py (charge-balanced pulses), propagation.py (artifact
                        in tissue), cancel.py (blanking and template canceller)
  decode/               ridge and Wiener (ridge.py), kalman.py, gru.py, evaluate.py
  analysis/             per-unit analyses and their figures (u3.py: co-design sweep;
                        u4.py: decoder comparison; u5.py: stimulation;
                        u6.py: aging; u7.py: RTL runs)
  rtl/                  spec.py (integer reference and word widths), stimulus.py,
                        tools.py (Verilator, Yosys, nextpnr drivers), energy.py
  viz.py                shared figure style
scripts/                one script per figure or key number
tests/                  pytest; no test needs downloaded data unless marked `data`
docs/                   one design note per unit, plus references
rtl/                    SystemVerilog chain (nc_sbp_chain.sv and its cores) and
                        the Verilator testbench (tb/)
spice/                  reference ngspice netlists (generated; kept in sync by a test)
figures/  results/      committed outputs, regenerated by make
```

## Learning notes

Each unit has a design note explaining the engineering reasoning, the
alternatives considered and the course concepts involved, plus prediction
checks: change one parameter, predict the result, then run it.

- [U0: repo, data and band-split](docs/U0_design.md)
- [U1: electrode and front-end model](docs/U1_design.md)
- [U2: ADC and features](docs/U2_design.md)
- [U3: power model and co-design](docs/U3_design.md)
- [U4: decoders and evaluation](docs/U4_design.md)
- [U5: stimulation artifacts](docs/U5_design.md)
- [U6: aging stress test](docs/U6_design.md)
- [U7: RTL](docs/U7_design.md)
- [References](docs/references.md)

## Safety

The hardware phase uses saline only, never a person. Any on-body recording
would use a battery or isolated USB.
