# U3 design: power model and co-design

**Done-criterion:** accuracy-versus-µW Pareto plot on held-out sessions.
**Status:** met, with one honest qualification. "Held-out" here means held-out
blocks of trials within a session. Decoding across the two NoMAD sessions with
a fixed decoder fails outright (R² about zero), which is reported below and is
the subject of U6. `make u3` reproduces everything in about four minutes.

Every number below comes from `results/u3_metrics.json` or from
`scripts/u3_key_number.py`.

## 1. What U3 has to answer

The project's question, minus stimulation and aging: **how few microwatts per
channel can the sensing chain use and still decode?** U1 and U2 answered this
one stage at a time. U3 chooses the amplifier's current, the ADC's bits and
sample rate, and the feature together, because the stages interact: a feature
that needs a tenth of the bandwidth changes what the amplifier and the ADC have
to be.

## 2. The power model

Four stages, one line each.

| Stage | Model | Constant | Source |
|---|---|---|---|
| Amplifier | `P = V_DD · I` | 1.8 V; noise from NEF = 4.0 | Harrison and Charles (2003); U1 |
| ADC | `P = FoM · 2^bits · fs` | 50 fJ per conversion step | ten times van Elzakker et al. (2010), 4.4 fJ |
| Digital logic | `P = E_mult · multiplies/sample · fs` | 1 pJ per multiply | an order-of-magnitude assumption; U7 replaces it |
| Radio | `P = E_bit · bit rate` | 10 pJ per bit | near-term target in Sen et al. (2026) |

The amplifier's current buys noise through `e_n = NEF·√(4kT·U_T/I)` (U1). The
ADC's Walden figure of merit says each extra bit doubles the power, and so does
doubling the sample rate. The radio sends 4 bits per 50 ms for a crossing count
(80 bit/s), 12 bits for an SBP value (240 bit/s), or every sample when
streaming raw (300 kbit/s).

All four constants are assumptions. The test of a conclusion is whether it
survives changing them tenfold; section 6 does that.

*Course link, ELEC2133:* power as V·I, the noise-current trade.
*ELEC2141:* switching energy per operation.

## 3. The design space

| Knob | Values |
|---|---|
| Feature | threshold crossings; spiking-band power (SBP); both from one chain; raw stream |
| Amplifier current | 25 nA to 20 µA, ten steps |
| ADC bits | 6, 8, 10 |
| ADC rate | 10, 15, 30 kS/s for crossings; 2 kS/s for SBP |

151 combinations. 36 are infeasible: **the wideband amplifier cannot reach
7.5 kHz below 0.25 µA at any load.** Its transconductance is set by its current
(`gm = κ·I/4U_T`), and the feedback network alone loads it enough that at 25 nA
the bandwidth tops out at 1.2 kHz. The narrowband chain, which only needs
1 kHz, has no such floor in this range. This is a second way, besides noise,
that bandwidth costs current.

## 4. The bridge: from a chain to a change in recorded features

No dataset here has both broadband and behaviour (U1's finding). So each
configuration's effect on features is measured on MEArec, where truth is known,
and then applied to the recorded features.

**Threshold crossings.** Each wideband configuration runs on MEArec at 13 µV of
background noise. Against ground truth it gives two rates: detections that land
on a real spike, and detections that land on nothing. Relative to the reference
chain (10 µA, 10 bits, 30 kS/s, taken to be what made the recordings), a
configuration keeps a share `p_keep` of the real detections. Recorded counts
are thinned by `p_keep`, and any false detections beyond those that survive the
thinning are added as Poisson noise.

**Spiking-band power.** SBP is the mean absolute value of a band signal, and
mean-square values add. A worse chain adds noise power, so recorded SBP is
raised in quadrature by a multiple of the channel's own noise floor, and each
bin's average is made noisier by the amount averaging 70 independent samples
leaves. The noise ratio counts everything the narrowband chain passes: its
first-order skirts let through amplifier noise well outside 300 Hz to 1 kHz,
and the 2 kS/s sampler folds all of it back.

### Three bridge designs, two of them wrong

This took three attempts, and the failures are worth keeping.

1. **First:** thin by the ratio of real-detection rates; raise SBP
   deterministically. *Wrong for SBP:* raising a feature by a fixed formula adds
   no randomness, so SBP's accuracy did not fall at all, even at 25 nA.
2. **Second:** measure each chain's correlation with the reference chain's
   crossings and thin to match. *Wrong for crossings:* this penalises a chain
   for being different, not for being worse. An 8-bit ADC looked 13 % worse
   although U2 measured no change in F1, and doubling the amplifier current
   looked harmful. Two equally good chains with independent noise disagree
   about marginal events; that is not information loss.
3. **Third (kept):** ground truth for crossings, stochastic noise for SBP, as
   described above.

### Checking the bridge where truth is known

On MEArec the cheaper chain can be run directly. At 0.5 µA, across all 32
channels:

| | Simulated directly | Bridge prediction |
|---|---|---|
| Crossings: correlation with true spike counts | 0.28 | 0.25 |
| Crossings: mean count per 50 ms bin | 0.39 | 0.45 |
| SBP: correlation with the reference chain's SBP | 0.968 | 0.979 |
| SBP: spread across bins | 1.39 µV | 1.37 µV |

The bridge is slightly pessimistic for crossings (random thinning loses more
information than losing the smallest spikes does) and slightly optimistic for
SBP. Neither error is large enough to change which feature wins.

*Course link, MATH2099:* binomial thinning, Poisson sums, variance of a mean.

## 5. What the numbers say

Decoding uses the ridge readout from U2 and 5-fold cross-validation over
contiguous blocks of trials.

| Dataset | Conventional chain | Cheapest within 5 % | Saving |
|---|---|---|---|
| Nason, finger velocity (96 ch) | R² 0.462 at 19.63 µW | **SBP, 0.25 µA, 8 b, 2 kS/s: R² 0.444 at 0.48 µW** | 40.6× |
| NoMAD session 1, cursor velocity (192 ch) | R² 0.336 at 19.63 µW | crossings, 2 µA, 8 b, 30 kS/s: R² 0.324 at 4.07 µW | 4.8× |
| NoMAD session 2, cursor velocity (192 ch) | R² 0.571 at 19.63 µW | crossings, 1 µA, 10 b, 30 kS/s: R² 0.543 at 3.43 µW | 5.7× |

1. **0.48 µW per channel.** A narrowband amplifier at 250 nA, an 8-bit ADC at
   2 kS/s, and SBP decode finger velocity within 5 % of a 19.6 µW conventional
   chain. That is the project's answer so far, before stimulation and aging.
2. **The saving comes from the feature, not from trimming.** On the same Nason
   data, the cheapest crossings-only match is 9.19 µW (5 µA, 6 bits, 30 kS/s):
   lower current and fewer bits buy a factor of 2.1. Switching to SBP buys
   another 19, because it needs a seventh of the bandwidth and a fifteenth of
   the sample rate. NoMAD has no recorded SBP, so there only crossings could be
   scored, and the saving stops at about 5×.
3. **The amplifier is 93 % of the winner's power.** ADC 5 %, logic 1 %, radio
   0.5 %. Everything after the amplifier has been made nearly free; the next
   gain has to come from the amplifier itself (a lower NEF).
4. **Most accurate is not cheapest.** Both features from one wideband chain
   reach R² 0.519, but at 19.8 µW. Sending both costs 41 times more than SBP
   alone for 17 % more R².
5. **Raw streaming is not much worse than the conventional chain here**:
   22.5 µW, of which the radio is 3.0 µW. At 10 pJ/bit the radio is not the
   bottleneck per channel. It becomes one when the constant is realistic for
   today's implants (check 2).
6. **A real channel does not fit the wideband chain's ADC.** On the Nason
   in-vivo broadband, 6.4 % of samples fall outside ±1 mV after the 1 Hz
   high-pass, because of LFP. Through the narrowband amplifier none do. The
   wideband chain would need more range, hence more bits, which this sweep does
   not charge it for. The comparison is therefore generous to crossings.
7. **A fixed decoder does not survive nine months.** Trained on one NoMAD
   session and tested on the other, 274 days apart, the same readout scores R²
   -0.01 and -0.07. No choice of front end fixes that. It is U6's problem.

### Limitations

- **The bridge is a model.** It carries a chain's measured effect on simulated
  features to recorded ones. It was checked on MEArec at one current, not on
  real data, because no real data permits the check.
- **MEArec at 13 µV stands for every dataset.** The Nason and NoMAD channels
  have their own noise and unit amplitudes, which are unknown.
- **The recording is assumed to come from the reference chain.** A configuration
  can only be made worse than the recording, never better.
- **NEF is held at 4.0 across three decades of current and two bandwidths, and
  the amplifier has no 1/f noise.** A real amplifier's NEF moves with both. At
  250 nA the model is an extrapolation. Section 7 reruns U3 without these two
  simplifications: the 0.48 µW result needs both of them.
- **Linear readout only.** U4 repeats the comparison with a Kalman filter and a
  GRU.
- **The 5 % tolerance is a choice.** At 2 % the Nason winner is SBP at 0.5 µA
  (0.93 µW, 21× less); at 10 % it is unchanged.
- **One Nason session.** The 40× rests on 8.9 minutes from one monkey.
- **NoMAD's decoding target is the cursor velocity of a closed-loop BCI**, which
  is that system's own decoder output. It measures how well features keep what
  that decoder used, not ground-truth intention.

## 6. Prediction checks

Each changes one constant of the power model and recomputes the cheapest match
without rerunning the sweep. Baseline: conventional 19.63 µW; cheapest match
SBP at 0.25 µA, 8 bits, 2 kS/s, 0.484 µW, 40.6× less.

### Check 1: an ADC ten times less efficient

```
make u3-key ARGS="--adc-fom-fj 500"
```

At 500 fJ per step instead of 50, does the winner change? Which chain suffers
more?

<details>
<summary>Answer</summary>

The winner is unchanged: SBP at 0.25 µA, 8 bits, 2 kS/s, now 0.714 µW. The
conventional chain goes from 19.63 to 33.45 µW, so SBP's advantage **grows**,
from 40.6× to 46.8×.

ADC power is `FoM · 2^bits · fs`. The conventional chain converts 10 bits at
30 kS/s: 1.5 µW at 50 fJ, 15.4 µW at 500 fJ. The SBP chain converts 8 bits at
2 kS/s, sixty times fewer conversion steps per second: 0.026 µW becomes
0.26 µW.

The lesson: a chain designed around a low sample rate is insured against a bad
ADC. The conventional chain is not.
</details>

### Check 2: a radio a hundred times less efficient

```
make u3-key ARGS="--pj-per-bit 1000"
```

At 1 nJ per bit, typical of a narrowband implant link today, what happens to
raw streaming, and to the feature chains?

<details>
<summary>Answer</summary>

Raw streaming goes from 22.5 to 319.5 µW per channel. The conventional
crossing chain barely moves (19.63 to 19.71 µW). The SBP winner goes from 0.484
to 0.722 µW, because its radio share rises from 0.5 % to a third.

Raw streaming sends 300 kbit/s per channel; a crossing count sends 80 bit/s and
an SBP value 240 bit/s. A thousand channels of raw data at 1 nJ/bit would be
320 mW, far past the roughly 10 mW a link can dissipate in tissue.

The lesson: on-implant feature extraction is not an optimisation but a
requirement, and once it is done the radio drops out of the budget. Note that
SBP sends three times the bits of a crossing count; at a costly enough radio
that starts to matter.
</details>

### Check 3: a better amplifier, NEF 2 instead of 4

```
make u3-key ARGS="--nef 2"
```

Halving the NEF means the same noise for a quarter of the current. What is the
cheapest match now, and does the ranking of features change?

<details>
<summary>Answer</summary>

The conventional chain falls from 19.63 to 6.13 µW, and the SBP winner from
0.484 to 0.146 µW per channel. The ratio stays at about 42×.

Amplifier power scales with NEF². Because the amplifier is 93 % of the winner's
power, a 4× cut in amplifier power is nearly a 4× cut in total (3.3×, the rest
being the ADC's now-larger share).

The lesson: the feature and the amplifier are independent levers, and they
multiply. This sweep exhausted the first. The second is circuit design.
</details>

### Check 4 (bonus): how much does the 5 % tolerance matter?

```
make u3-key ARGS="--tolerance 0.02"
make u3-key ARGS="--tolerance 0.10"
```

<details>
<summary>Answer</summary>

At 2 % the Nason winner is SBP at 0.5 µA, 0.934 µW (21× less). At 10 % it is
the same configuration as at 5 %, because the next step down in current (0.1 µA,
R² 0.405) loses 12 %.

On NoMAD, where only crossings can be scored, 10 % allows 2.0 to 2.3 µW (about
9× less) and 2 % needs 9.2 µW (2.1× less).

The lesson: SBP's accuracy has a flat top and then a cliff, between 0.25 and
0.1 µA, so its operating point is well defined. Crossings degrade steadily, so
their "cheapest match" slides with the tolerance. A design with a knee is easier
to commit to hardware.
</details>

## 7. Sensitivity: 1/f noise and a worse NEF

The headline (SBP at 0.25 µA, 8 bits, 2 kS/s: 0.48 µW, R² 0.444 on Nason,
40.6× less than the conventional chain) rests on an amplifier model with two
optimistic simplifications. This section attacks both and reports where the
claim holds and where it fails. `make u3-sensitivity` reproduces it
(`results/u3_sensitivity.json`, `figures/u3_sensitivity.png`,
`spice/u3_flicker.cir`).

### 7.1 What was missing

**1/f (flicker) noise.** In a MOSFET, carriers are trapped and released by
defects in the gate oxide. Each trap gives a Lorentzian noise spectrum, and a
spread of trap time constants adds up to a density that falls as `1/f`
(ELEC2133 meets it as the `K_f / (C_ox·W·L·f)` term in the MOSFET noise
model). Below a corner frequency `f_c` it exceeds the white
(channel thermal) noise:

```
e_n²(f) = e_white² · (1 + f_c / f)
```

Integrated over a band from `f1` to `f2`, the 1/f part adds
`f_c · ln(f2/f1)` to the white part's `f2 − f1`, a fractional increase of
`f_c · ln(f2/f1) / (f2 − f1)`. U1 estimated 4 % for a 100 Hz corner, but that
was for the 300 Hz to 7.5 kHz band. The winner's band is 300 Hz to 1 kHz,
where the same corner adds 17 % and a 1 kHz corner adds 172 %: a narrow band
low in frequency is exactly where 1/f noise hurts most.

**NEF held at 4 down to 250 nA.** Harrison and Charles (2003) measured 4.0 at
16 µA. Nothing in the model stops an amplifier at 250 nA from being worse.

**Which NEF.** In this section "NEF" is the *white-noise* NEF: it sets the
flat part of the amplifier's noise density, and the 1/f part is added on top.
A datasheet NEF integrates all the noise, 1/f included, so the two differ as
soon as there is a corner. `FrontEnd.nef()` measures the datasheet kind. For
the 2 µA wideband amplifier at white-noise NEF 4 it gives 4.00, 4.15, 4.43,
5.30 and 7.24 for corners of 0, 100, 300, 1000 and 3000 Hz; for the 0.25 µA
narrowband amplifier it gives 3.53 with no corner (lower than 4 because the
300 Hz high-pass removes noise the NEF formula assumes is there) and 5.50 at
1 kHz (`test_measured_nef_includes_the_flicker_noise`). Keeping the two
parameters separate lets the sweep move each one alone.

### 7.2 How the model now includes them

- `Lna.flicker_corner_hz` multiplies the OTA's input noise density by
  `1 + f_c/f` (`Lna.flicker_shape`). Everything downstream reads the OTA noise
  from `FrontEnd.output_noise`, so band noise, the SBP noise ratio of the
  bridge and the emulator's noise generator all see it. With `f_c = 0` (the
  default) the model is exactly U1's: every U1 to U7 number is unchanged.
- **ngspice cross-check.** SPICE has no plain "1/f voltage source", but its
  resistor model has a flicker term: a resistor carrying current `I` has a
  noise current density `KF·I^AF/f`. The netlist puts 1 V of DC across a
  1 mΩ resistor with `AF = 2`, so its noise voltage density is exactly
  `KF/f`, and a unity voltage-controlled source copies that voltage in series
  with the OTA input. With `KF = e_ota²·f_c` the 1/f part equals the white
  part at `f_c`. The resistor's own thermal noise (`4kT·1 mΩ`) is about 10⁷
  times smaller than the OTA's and does not matter. Python and ngspice agree
  within 0.3 % in total and 1 % in density at corners of 100, 1000 and
  3000 Hz (`tests/test_frontend.py`); the same 0.3 % gap exists with no 1/f
  noise, so it is the integration grid, not the flicker model.
- The model's extra noise is a little below the hand formula (16.4 % against
  17.2 % at 100 Hz) because the hand formula assumes a flat pass band and the
  real amplifier rolls off at both edges.

### 7.3 What was swept, and the choices behind it

Every pair of `f_c ∈ {0, 100, 300, 1000, 3000} Hz` and white-noise
`NEF ∈ {4, 6, 10}`, with NEF 6 and 10 run twice (choice 3), and four more
NEF 4 runs with the corner grown with current (choice 2): 29 complete reruns
of U3. Each rerun measures crossing quality on MEArec with the worse amplifier
(the emulator draws its noise from the new spectrum), recomputes the SBP noise
ratios, decodes every buildable configuration on Nason and both NoMAD
sessions with the same seeds, and picks the cheapest chain within 5 % of the
conventional one. The unstressed case (NEF 4, no 1/f) reproduces
`results/u3_metrics.json` exactly: same winners, same R² to the last digit.
Two finer checks are run on the 0.48 µW chain alone: a scan of corners from
0 to 300 Hz in 10 Hz steps and of white-noise NEF from 4 to 6 in steps of
0.05, and a rescore with U4's Wiener filter (choice 4).

1. **The 1/f corner and the worse NEF go to every amplifier below 10 µA; the
   10 µA amplifiers keep NEF 4 and no 1/f.** The reference chain stands for
   whatever amplifier recorded the data; its noise is already in the
   recordings. U3 judges every other chain by how much noise it adds relative
   to the reference, so leaving the reference clean counts each cheap chain's
   extra noise in full. Giving the reference the same 1/f would have shrunk
   the difference and flattered the cheap chains. The same rule means any
   chain at 10 µA uses the reference amplifier; when only such chains match,
   the saving is just what fewer ADC bits and a lower rate buy, about 1.1×.
2. **How the corner moves with current is a choice, so both readings are
   run.** For input transistors of a fixed size the 1/f density does not
   depend on bias current, while the white density falls as `1/I`; the corner
   therefore grows in proportion to current (`Lna.with_flicker_scaled`,
   `AmplifierStress.corner_at_a`). Whether that helps or hurts depends on
   where the corner is quoted. Quoted at 10 µA, a 1 kHz corner is 25 Hz at
   250 nA, and a fixed corner is pessimistic. Quoted at 250 nA, the same
   transistors give a 1 µA amplifier four times the corner, and a fixed corner
   is optimistic for the chains that replace the winner. The main sweep holds
   the corner fixed at every current; four runs quote it at 0.25 µA and grow
   it. A designer would more likely enlarge the input pair as the current
   rises, which keeps the corner from growing, so the truth probably lies
   between the two readings.
3. **Where the worse NEF starts is a choice, so both ends are run.** "NEF 4
   is an extrapolation at low current" does not say where low current begins.
   One set of reruns gives the worse NEF to every amplifier below 10 µA (the
   harsh bound: a 5 µA amplifier at NEF 10). The other gives it only to the
   sub-microampere amplifiers. The headline chain, at 0.25 µA, is worse in
   both; what changes is which chain replaces it.
4. **The decoder is U3's ridge readout, checked against U4's Wiener filter.**
   The selection uses U3's readout (fixed history and penalty, mean of three
   noise draws), because that is what chose the winner. U4 found that readout
   under-tuned, so the 0.48 µW chain and the conventional chain are also
   decoded with U4's Wiener filter on U4's folds, and the paired
   trial-resampling interval (1000 resamples) is stored for the difference.

### 7.4 What the reruns say

All numbers below are in `results/u3_sensitivity.json` and the generated table
in [results.md](results.md); `tests/test_u3_sensitivity.py` locks the statements in bold.

**With U3's readout, the 0.48 µW claim holds only for NEF 4 and a 1/f corner
below 140 Hz.** The match threshold on Nason is R² 0.439 (95 % of the
conventional chain's 0.462). The 0.25 µA chain scores:

| 1/f corner | none | 100 Hz | 300 Hz | 1 kHz | 3 kHz |
|---|---|---|---|---|---|
| NEF 4 | 0.444 | 0.440 | 0.432 | 0.403 | 0.325 |
| NEF 6 | 0.408 | 0.399 | 0.380 | 0.321 | 0.200 |
| NEF 10 | 0.302 | 0.282 | 0.248 | 0.159 | 0.044 |

**The fine scan puts the first miss at a 140 Hz corner or at a white-noise
NEF of 4.4.** At 140 Hz the R² falls short of the threshold by 3·10⁻⁶, so
the exact corner means nothing beyond "about 140 Hz"; at 130 Hz it passes by
0.0004, at NEF 4.35 by 0.0005, and at NEF 4.4 it misses by 0.0003. The two thresholds are the same amplifier in
disguise: measured the datasheet way, the narrowband amplifier's NEF is 3.84
at 130 Hz and 3.86 at 140 Hz, and 3.83 at white-noise NEF 4.35 and 3.88 at
4.4. **The chain stops matching once that measured NEF passes about 3.85**,
whether the extra noise is white or 1/f. The model's amplifier measures 3.53.

**The pass at 100 Hz is not resolved.** It clears the threshold by 0.0016.
With the Wiener filter the paired 95 % interval on the difference from the
conventional chain is −0.031 to +0.011 at that point, 26 times wider than
the margin. (An earlier draft compared the margin with the spread of the three
noise draws; that spread measures only the noise draw, not which trials
were recorded, and is the wrong yardstick.)

**With U4's Wiener filter the flip moves to between 300 Hz and 1 kHz.**

| 1/f corner, NEF 4 | none | 100 Hz | 300 Hz | 1 kHz | 3 kHz |
|---|---|---|---|---|---|
| share of the conventional chain's R² | 98.7 % | 97.8 % | 95.9 % | 86.9 % | 69.9 % |
| paired 95 % interval on the difference | −0.027, +0.015 | −0.031, +0.011 | −0.040, +0.002 | −0.082, −0.043 | −0.165, −0.124 |

At NEF 6 with no 1/f it keeps 90.3 % (−0.067 to −0.026) and misses. So the
better decoder tolerates a 300 Hz corner but not a worse white NEF, and from
1 kHz both decoders agree that the chain is measurably worse.

**The design direction mostly survives; the factor of 40 does not.** In 25
of the 29 reruns the cheapest match on Nason is still a narrowband SBP chain;
it just needs more current (0.5 µA for a 300 Hz corner or NEF 6, 1 µA for
3 kHz). In the other four it is SBP and crossings together. The saving then
depends on how far the worse NEF reaches and on how the corner moves:

- If only the sub-microampere amplifiers are worse (NEF 4 holds from 1 µA up),
  **the cheapest match is SBP at 1 µA or less in every case and the saving
  never drops below 10.3×**.
- If every amplifier below 10 µA is worse, the saving falls to 5.4× at NEF 10
  and **2.1× at NEF 10 with a 3 kHz corner**, where the cheapest match is
  crossings and SBP together at 5 µA. This reading says a 5 µA amplifier can
  only reach NEF 10, while published designs reach about 4 at 16 µA; it is
  the bound, not the expectation.
- **If the corner is quoted at 0.25 µA and grows with current, no SBP chain
  below 10 µA matches from a 1 kHz corner**: the cheapest match becomes SBP
  and crossings at 1 µA, 2.46 µW, 8.0× less than the conventional chain. At
  3 kHz only 10 µA chains remain, which use the reference amplifier, and the
  saving is 1.1×. Up to 300 Hz this reading gives the same winners as the
  fixed corner, because the 0.5 µA amplifier at a 600 Hz corner still
  matches.

**NoMAD, where only crossings exist, moves up one or two current steps.**
With NEF 4 and a fixed corner, session 1's cheapest crossings chain stays at
2 µA up to a 300 Hz corner and moves to 5 µA from 1 kHz; session 2's moves
from 1 µA to 2 µA at 100 Hz and to 5 µA at 3 kHz. The saving falls from 4.8×
and 5.7× to 2.1×; under the harsh NEF 10 bound it is 1.1× on both. With the
corner grown from 0.25 µA, session 1 is already at 5 µA (2.1×) with a 100 Hz
corner. A worse NEF below 1 µA changes nothing on NoMAD, because every NoMAD
winner already uses 1 µA or more.

### 7.5 Where the claim holds and where it fails

- **Holds:** on Nason, the cheapest SBP-only chain never costs more than the
  cheapest crossings-only chain, in all 29 reruns
  (`cheapest_by_feature` in each case). In the three harshest
  (NEF 10 below 10 µA with a 3 kHz corner, and a corner of 1 or 3 kHz quoted
  at 0.25 µA) both need the 10 µA amplifier and the difference is 0.06 µW, so
  "narrowband SBP is cheaper" holds there only in name.
- **Holds, with a condition:** "about 10 times less power than the
  conventional chain" holds if NEF 4 is achievable at 1 µA and that 1 µA
  amplifier's corner is 3 kHz or less. If the corner is instead quoted at
  250 nA and grows with current, it holds only up to a 300 Hz corner there
  (21×); at 1 kHz the saving is 8×, at 3 kHz none.
- **Fails:** "0.48 µW per channel" and "40 times less" need, at 250 nA, an
  amplifier whose measured NEF (1/f included) is below about 3.85: NEF 4
  white noise with a corner below 140 Hz, or no 1/f and a white NEF below 4.4.
  Neither has been shown for this amplifier, and the margin at the edge is
  smaller than the decoding uncertainty. With U4's Wiener filter the corner
  can reach 300 Hz. Units U4 to U7 that build on the 0.48 µW chain inherit
  this condition: their results describe that chain, and the chain is only
  the cheapest match if the condition holds.
- **What would settle it:** a measured NEF and 1/f corner for a
  capacitive-feedback amplifier at 250 nA to 1 µA, with its band limited to
  300 Hz to 1 kHz, and how the corner moves when the current rises. Which way
  the corner moves decides whether the 10× fallback survives (section 7.3,
  choice 2).

### 7.6 Prediction checks

#### Check 5: a 1 kHz corner at NEF 4

The 0.25 µA chain's amplifier noise in its band rises from 4.63 to
7.53 µV RMS. What happens to its R², and what becomes the cheapest match?

<details>
<summary>Answer (measured)</summary>

R² falls from 0.444 to 0.403, below the 0.439 threshold. The cheapest match
becomes SBP at 0.5 µA with a 10-bit ADC, 1.01 µW, 19.4× less than the
conventional chain. The 8-bit version, 0.08 µW cheaper, is not picked, so it
missed the threshold: two more ADC bits remove enough quantisation noise to
cross it, and cost less than more amplifier current would. Numbers from the `NEF 4, 1000 Hz`
case of `results/u3_sensitivity.json`.
</details>

#### Check 6: NEF 6 instead of 4, no 1/f noise

U3's check 3 used `rescore` to ask what a better NEF buys at the same noise.
Here the question is the reverse: the current stays and the noise gets worse.
NEF 6 needs `(6/4)² = 2.25` times the current for the same noise, about
0.56 µA. What does the rerun pick?

<details>
<summary>Answer (measured)</summary>

SBP at 0.5 µA, 8 bits, 0.93 µW, R² 0.440 (21× less). The grid has no
0.56 µA point; the amplifier at 0.5 µA and NEF 6 has 12 % more noise power
than at 0.25 µA and NEF 4, and that is just enough. The 0.25 µA chain itself drops to 0.408.
Numbers from the `NEF 6, no 1/f` case.
</details>

## 8. What to read next

- van Elzakker et al. (2010), sections I and II: why a SAR converter's energy
  scales as `2^bits`, and what limits it.
- Sen et al. (2026): why the link's energy per bit decides how much an implant
  can send.
- Nason et al. (2020), the discussion: the authors' own power argument for SBP,
  made with a different amplifier.

Full citations are in [references.md](references.md).
