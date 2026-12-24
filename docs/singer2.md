# SINGER2 label handling

Nine of the 87 inspected packages use SINGER2. Eight have language branches.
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
in fields p7 through p11. Missing neighbors should be tested separately.
The [frontend](../src/synthesis/frontend.rs) currently writes `00` for
present phones. A probe using the server's pattern matcher and the model's
current-phone questions produced these results.

| p9 | Natural | OptionA |
| --- | --- | --- |
| `00` | false | false |
| `00000000000000000000000000000000` | true | false |
| `00000000100000000000000000000000` | false | true |

Also check syllable metadata. The JPN_0 question for the current syllable
expects `@JPN|0/C:`, while the frontend leaves the optional field at
`xx`. The intended default remains unverified. Futaba adds skip patterns
for state index 0 of a pause following silence, an unknown phone or a pause.
Do not infer the other eight models' exact question sets from f859.

## Inference probe

An isolated copy of the server accepted the f859 header and profile, used
the first HMM, selected the first alpha and kept the first emotion code.
The ordinary Sing feature path compiled the actual questions.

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

With Talk prosody for こんにちは。 the probe reached CNN2 with nine phones,
45 states and 155 frames. All 14,880 CNN2 values were finite. The Talk
frontend logged a skipped accent rule. This run still used two-digit flags.
Only the matcher test above used corrected flags. The second candidate,
waveform generation and agreement with the editor remain unverified.
The production loader still excludes SINGER2.
