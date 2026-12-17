# Review notes: U3 sensitivity analysis

An independent reviewer (a fresh Claude session that had not seen the
sensitivity work) was given the repository and one question: *"Is the U3
sensitivity analysis correct, and does the README overclaim anywhere?"* It
changed nothing; it reported ten findings. Each is answered below: what it
said, whether it holds, and what was done. Every number here comes from
`results/u3_sensitivity.json` (written by `make u3-sensitivity`) or from the
code named next to it.

Summary: all ten findings were correct. Nine are fixed in code, results or
text; finding 6 was about wording and is fixed by relabelling, not by changing
the model. None was rebutted. The rerun that answers them took about two hours
(`make u3-sensitivity`, 29 cases).

| # | Finding | Verdict | Where fixed |
|---|---|---|---|
| 1 | "A fixed corner is pessimistic" holds only for one anchoring | correct | scaled-corner cases, U3 design 7.3 |
| 2 | The flip lies near 150 Hz, not at 300 Hz | correct (at 140 Hz) | fine scan, README, U3 design 7.4 |
| 3 | The verdict depends on the decoder and on the uncertainty | correct | Wiener check with paired intervals |
| 4 | U4's "survives every decoder" contradicts the 5 % rule | correct | README, TODO |
| 5 | NoMAD session 2 moves two current steps, not one | correct | U3 design 7.4 |
| 6 | NEF is a white-noise parameter; a datasheet NEF includes 1/f | correct (wording) | U3 design 7.1, figure, README |
| 7 | The result cache can serve stale numbers | correct | code fingerprint, `ARGS=--fresh` |
| 8 | The "Holds" bullet in 7.5 has no stored number behind it | correct | `cheapest_by_feature` |
| 9 | U1's chopper note contradicts the result | correct | U1 design 3.5 |
| 10 | The U7 status row lacked the tenth-to-tenfold range | correct | README |

## 1. "A fixed corner is pessimistic" holds only for one anchoring

**Finding.** Section 7.3 said a corner held fixed at every current is
pessimistic, because with transistors of a fixed size the corner falls with
current. That is only true if the quoted corner belongs to a higher-current
amplifier. If the corner is quoted *at 250 nA* and the transistors stay the
same size, a 1 µA amplifier has four times the corner, and the fixed-corner
sweep then gives the replacement chains less 1/f noise than they would have.
The reviewer anchored a 1 kHz corner at 0.25 µA, scaled it with current, and
found no SBP chain from 0.5 to 2 µA that matches (R² 0.416 to 0.434).

**Verdict: correct.** I reproduced the reviewer's numbers before changing
anything.

**Fix.** `AmplifierStress.corner_at_a` scales the corner in proportion to the
current from a stated anchor (`neurochain.analysis.u3.amplifier_noise`). The
sweep now adds four NEF 4 cases with the corner quoted at 0.25 µA and scaled
(100, 300, 1000 and 3000 Hz there). Results on Nason: up to 300 Hz the
winners are the fixed-corner ones (0.48 µW at 100 Hz; SBP at 0.5 µA, 21×, at
300 Hz, whose 600 Hz corner still passes). At 1 kHz no SBP chain below 10 µA
matches, as the reviewer found; the cheapest match is SBP and crossings
together at 1 µA, 2.46 µW, 8.0×. At 3 kHz only the 10 µA chains remain, which
keep the reference amplifier, and the saving is 1.1×. On NoMAD session 1 the
winner reaches 5 µA (2.1×) already with a 100 Hz corner. Section 7.3 states both anchorings and no longer calls the
fixed corner pessimistic; the sentence "a measured corner is likely to help"
is gone.

## 2. The flip lies near 150 Hz, not at 300 Hz

**Finding.** The coarse grid has nothing between 100 and 300 Hz, so "fails
from 300 Hz" overstated how far the claim reaches. The reviewer measured R²
0.4382 at 150 Hz and 0.4362 at 200 Hz against a 0.4386 threshold, and NEF 4.3
(0.4399) passing while NEF 4.5 (0.4367) fails.

**Verdict: correct.**

**Fix.** `scan_headline` rescores only the 0.48 µW chain on a fine grid
(corners 0 to 300 Hz in 10 Hz steps, white-noise NEF 4.0 to 6.0 in 0.05
steps) and stores the first failure: a 140 Hz corner, where R² falls short by
3·10⁻⁶ (130 Hz passes by 0.0004), or a white-noise NEF of 4.4 (4.35 passes).
The reviewer's values at 150 and 200 Hz and at NEF 4.3 and 4.5 are reproduced
by the scan to four digits. Both thresholds correspond to one measured NEF,
about 3.85 for this amplifier (finding 6), which is the clearer way to state
the condition. The README, the figure's headline and section 7.4 quote the
scan, and a test locks it.

## 3. The verdict depends on the decoder and on the uncertainty

**Finding.** The pass/fail rule uses U3's ridge readout and a point estimate.
With U4's Wiener filter (the project's linear baseline since U4) the 300 Hz
case reaches 95.9 % of the conventional chain and meets the rule, while NEF 6
reaches 90.3 % and 1 kHz 86.9 %. The design note compared the 100 Hz margin
with the spread of three noise draws (computed with `ddof=0`), but the
relevant uncertainty is the paired interval over trials, about ±0.02.

**Verdict: correct.** The ridge readout has a fixed history and penalty; U4
already found it under-tuned.

**Fix.** Every case now also stores a Wiener check
(`u3_sensitivity.headline_wiener`): the 0.48 µW chain and the conventional
chain decoded with U4's Wiener filter on U4's five contiguous folds, the
share of R², and the paired 95 % interval of the difference from 1000 trial
resamples. NEF 4: 98.7 %, 97.8 %, 95.9 %, 86.9 % and 69.9 % for corners of
0, 100, 300, 1000 and 3000 Hz; the interval on the difference includes zero
up to 300 Hz (−0.040 to +0.002) and excludes it from 1 kHz (−0.082 to
−0.043). NEF 6 with no 1/f: 90.3 % (−0.067 to −0.026). The figure draws both decoders. The design
note now says the 100 Hz pass is inside the paired interval and that the
headline flips at a different corner under a better-tuned decoder. The
noise-draw spread is no longer quoted as the uncertainty.

## 4. U4's "survives every decoder" contradicts the 5 % rule

**Finding.** README and TODO said the 0.48 µW chain survives every decoder in
U4. With U3's ridge readout under U4's folds it loses 7 %
(−0.033 [−0.057, −0.010]), outside the 5 % match rule.

**Verdict: correct.**

**Fix.** Both now say it survives the three tuned decoders (Wiener, Kalman,
GRU) and loses 7 % with U3's ridge readout under U4's folds, with the
interval.

## 5. NoMAD session 2 moves two current steps

**Finding.** Section 7.4 said NoMAD's winner moves one current step. Session
2 moves from 1 µA to 5 µA, two steps of the grid (1, 2, 5), and under the
harsh NEF bound its saving falls to 1.1×.

**Verdict: correct.**

**Fix.** Section 7.4 gives each session's path separately and quotes the
harsh-bound saving: 1.1× on both sessions at NEF 10 below 10 µA.

## 6. NEF is a white-noise parameter

**Finding.** The sweep's NEF sets the white noise density only; 1/f is added
on top. A datasheet NEF integrates all noise, 1/f included, so "NEF 4 with a
1 kHz corner" is not an amplifier with a measured NEF of 4. The reviewer
measured the full-band NEF of the 2 µA wideband amplifier: 4.15, 4.43, 5.30
and 7.24 with corners of 100, 300, 1000 and 3000 Hz. The narrowband amplifier
measures 3.53 with no 1/f because its 300 Hz high-pass removes noise the NEF
formula assumes is there.

**Verdict: correct, about wording.** The model is the standard
white-plus-1/f description, and keeping the two parameters separate is what
lets the sweep vary them independently. The problem was that "NEF" was
written as though it were the datasheet number.

**Fix.** The design note (7.1), the figure and the README call it the white-noise
NEF and explain the difference. `test_measured_nef_includes_the_flicker_noise`
recomputes the reviewer's values with `FrontEnd.nef()` and adds the
narrowband amplifier's: 3.53 with no corner, 5.50 at 1 kHz. It also showed
that the corner flip and the NEF flip sit at the same measured NEF, about
3.85, so the condition is now stated that way.

## 7. The result cache can serve stale numbers

**Finding.** `scripts/u3_sensitivity.py` reused stored cases whenever the
stress settings matched, even if the code that produced them had changed, and
the Makefile could not pass `--fresh`.

**Verdict: correct.**

**Fix.** Each run stores `code_sha256`, a hash of the `neurochain` package
(plot and site code excluded). A stored case is reused only if the hash and
every non-stress setting match; otherwise it is recomputed. The Makefile
passes `ARGS`, so `make u3-sensitivity ARGS=--fresh` forces a full rerun, and
a data-marked test recomputes four cases' headline R² and compares them with
the JSON.

## 8. The "Holds" bullet has no stored number behind it

**Finding.** Section 7.5 said narrowband SBP beats wideband crossings under
every amplifier tried except the harshest bound. The stored winner is the
cheapest chain overall, which can be "both" (SBP and crossings), so the claim
about SBP alone was not in the JSON. The reviewer found the cheapest SBP-only
matches at NEF 6 below 10 µA: 2 µA at 1 kHz and 5 µA at 3 kHz, and none at
NEF 10 below 10 µA with a 3 kHz corner.

**Verdict: correct.**

**Fix.** Each case now stores `cheapest_by_feature` (SBP only, crossings
only, both), and the "Holds" bullet is derived from it: in all 29 cases the
cheapest SBP-only chain costs no more than the cheapest crossings-only chain
(`test_sbp_alone_is_never_dearer_than_crossings_alone`). The bullet now adds
that in the three harshest cases both need the 10 µA amplifier and differ by
0.06 µW, so the advantage there is nominal. The reviewer's SBP-only currents
at NEF 6 below 10 µA (2 µA at 1 kHz, 5 µA at 3 kHz) are reproduced.

## 9. U1's chopper note contradicts the result

**Finding.** U1 section 3.5 said a chopper was not worth its cost because 1/f
noise was negligible. That was computed for the 300 Hz to 7.5 kHz band; for
the narrowband chain a corner of about 140 Hz is enough to break the
claim.

**Verdict: correct.**

**Fix.** U1 section 3.5 has a "Revised after U7" note: for the 300 Hz to
1 kHz chain at 250 nA, chopping or larger input transistors is the mitigation
if the measured corner is above about 100 Hz.

## 10. The U7 status row lacked the tenth-to-tenfold range

**Finding.** The project's convention is that the digital power estimate is
always quoted with its tenth-to-tenfold range; the README status row gave
only the central value.

**Verdict: correct.**

**Fix.** The row now gives 0.012 µW per channel with the range 0.0012 to
0.12.
