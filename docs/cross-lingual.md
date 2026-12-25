# Japanese timing in Cross-Lingual voices

See [SINGER2 label handling](singer2.md) for monolingual voices.

The server supports the Japanese branch of all eleven Cross-Lingual
packages in the tested inventory. Addresses
refer to the x64 VoiSona.exe with SHA-256
`bd27092676e33ead0be384cb19b84563fc3000ba791eeb605080227fdc3aff2d`.

## Selecting the Japanese branch

Use the position of `ja_JP` in `LANGUAGE` for both the language-specific
context network and the duration HMM set. The first language and the locale
in the filename can differ from the requested language. Two multilingual
packages use SINGER and nine use SINGER2. The monolingual f859 uses
SINGER2 and has no language selector.

The loader at `14040d8b0` reads the initial questions, one question set and
UNIQUE_CTXNN per language, then the shared questions and COMMON_CTXNN.
At `14043b370` the selected language output precedes the common output.
For these eleven models the Japanese network maps 138 inputs to 32 outputs.
The common network accepts 189, 265, 279 or 289 inputs and returns 32.
The [context encoder](../src/synthesis/mod.rs) runs UNIQUE once per phone
and COMMON once per HMM state. It repeats the 32 UNIQUE values across
the five states, appends the corresponding 32 COMMON values and passes
the resulting 64 columns to the FFNN. The Japanese emotion code takes
precedence over the shared one when available.

The duration loader at `1403ca970` reads one HMM set per language in the
same order, or one default set for a monolingual model. Each set starts
with a one-byte count followed by a little-endian 64-bit length and payload
for each HMM. Consume all sets to locate the following sections.

| Voice ID suffix and version | Japanese HMM count per version | Duration code |
| --- | ---: | --- |
| f008 2.2.0, f845 2.3.0 and 2.4.0, f605 2.1.0, t014 2.1.0 | 1 | 1 |
| f868 and m808, both 2.0.0 and 2.1.0 | 1 | 1 |
| m810 2.0.0 | 3 | Three identical rows of thirds |
| f702 2.2.0 | 6 | One row of sixths |
| f859 2.0.0 (monolingual) | 2 | Two-by-two identity matrix |

## Interpolation before frame allocation

At `1404d6540` a single reader passes through directly. Multiple readers
go through `1404d6d20`, which constructs an interpolator and, when codes
are present, an InterpolationRatioConverter. Its method at `1404d50f0`
zeroes the output and performs a matrix product for each label.
For incoming ratios r and duration code matrix C, the weight of HMM j is
`w[j] = sum_i r[i] * C[i,j]`. This method does not normalize the result.
The code matrix is `ja_JP_HMM_DUR_CODE` for Japanese in multilingual
packages and `HMM_DUR_CODE` for f859.

At `1404fc100` ordinary columns use a linear weighted sum, including the
variance columns. The generic reader also has a uniform mode and a maximum
operation for a special column range. The constructor at `1404d6d20`
initializes that range to empty. For input ratios summing to one, m810
and f702 therefore admit equal weights in the ordinary duration path.
For f859 the incoming ratios matter. Choosing the first HMM corresponds
to the first one-hot setting only.

In [align_talk_timing](../src/synthesis/mod.rs), Talk supplies the phone's
total frame count. Sing supplies the five state means and variances.
Evaluate each selected HMM on the same Sing label, combine the distributions,
then call [allocate](../src/synthesis/timing.rs) once for that total.
Mixing rounded frame counts would change the result.

## Verification

The text synthesis test rendered こんにちは。 with all eleven packages,
including ones where Japanese is the second language. It used Japanese
Talk timing, default style weights and a single language throughout.
Mixed-language input, language switching at pauses and agreement with
the editor's intermediate features and audio remain unverified.
