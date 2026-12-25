# SINGER2 label handling

Thirteen of the 91 tested packages use SINGER2. Nine have language branches.
[Futaba Kominato and the multilingual inventory](cross-lingual.md) illustrate
why the loader must check the label format and the language list separately.

## Monolingual reference

Futaba Kominato (f859, 2.0.0) uses selector 5, label class 2 and
`LABEL_TYPE=SINGER2`. It has one question set and no CTXNN. In the
[reference executable](cross-lingual.md), function `1403cb020` maps
selectors 0 and 5 to classes 1 and 2 with the same 118-field template.
The values written into the fields still matter.

The phoneme flag writer at `140453e60` can emit the high byte as two hex
digits (`140457bd0`) or all 32 bits, most significant first (`140457af0`).
Futaba's questions require the latter for the five existing phone positions
in fields p7 through p11. The [frontend](../src/synthesis/frontend.rs)
writes 32 zero bits for present phones in SINGER2, two hex digits in
SINGER and `xx` for missing neighbors. A probe using the server's pattern matcher and the model's
current-phone questions produced these results.

| p9 | Natural | OptionA |
| --- | --- | --- |
| `00` | false | false |
| `00000000000000000000000000000000` | true | false |
| `00000000100000000000000000000000` | false | true |

The frontend uses `0` for optional Japanese syllable metadata in SINGER2
and Cross-Lingual voices to match JPN_0 questions such as `@JPN|0/C:`.
This default is an assumption. Futaba adds skip patterns
for state index 0 of a pause following silence, an unknown phone or a pause.
Each model supplies its own questions.

## Inference

For f859 the server uses the first HMM, first alpha and first emotion
code. It compiles the model's own questions with the following widths.

| Stage | Input width | Output width |
| --- | ---: | ---: |
| FFNN | 859 phone + 2 state | 1024 |
| CNN1 | 1 pitch + 3 emotion + 5 frame + 1024 embedding | 7 |
| CNN2 | 7 CNN1 + 1033 CNN1 input | 96 |

For the two candidate rows, HMM_DUR_CODE is the identity matrix.
The emotion vectors are [0.94, 0.06, 0] and [0, 1, 0]. The two ALPHA
values are 0.535 and 0.5225. HUSKY_SHIFT is 0.92 and 0.46. Verify the
editor's style controls and postprocessing before treating these as
independently selectable presets.

The other monolingual SINGER2 packages (f701, f712 and f870 version
2.0.0) use 835 phone features and two state features. Their default
duration codes have seven, six and one columns respectively.

For packages declaring `MGC0,BAP0,MGC1,BAP1`, CNN1 returns MGC0 at
index 5 and BAP0 at index 6. CNN2 receives CNN1 in the original order.
The server swaps those two columns only at the acoustic rendering step
so the same waveform code handles both layouts.

The text synthesis check produced a non-silent WAV for all four
monolingual and nine multilingual SINGER2 packages. Only the default
style was tested. The editor's style-dependent corrections and exact
audio output remain unverified.
