# IEEE-TNSM-LaTex_fix — what changed, and what is still outstanding

Built from `IEEE-TNSM-LaTex` at commit `7919a52`. Three PDFs rebuild from the
sources in this folder with no other inputs:

| file | pages | build |
|---|---|---|
| `manuscript.pdf` | 16 | `latexmk -pdf manuscript.tex` |
| `supplementary.pdf` | 9 | `latexmk -pdf supplementary.tex` |
| `manuscript_marked.pdf` | 16 | `latexmk -pdf manuscript_marked.tex` |

All three: 0 errors, 0 undefined references, 0 overfull boxes.

## Changes applied in this folder

**1. American spelling (IEEE house style).** Four words were still British in
`manuscript.tex`; the same four were in `manuscript_marked.tex`. The
supplementary was already clean, which is why the earlier pass looked complete
when it was not.

| | was | now |
|---|---|---|
| §III-D-1 | label**led** | labeled |
| §V-D-1 | defe**nce** | defense |
| §V-D-2 | relabel**ling** | relabeling |
| §V-D-3 | favo**u**r | favor |

The document had been inconsistent with itself — §V-D-1 printed "fav**o**rs" two
pages before §V-D-3 printed "fav**ou**r".

A fifth instance survives at `supplementary.tex:38`, inside a `%` comment. It
does not print and was left alone.

**2. Abstract numeric range.** The abstract claimed the cost-optimal quantile
beats uncertainty-conditioned shrinkage "by $30$ to $40\%$". The body reports
**−32.2 % globally and −43.1 % on shocks** for exactly that comparison (the
cost-selected, wide-grid case the abstract's own clause refers to), so the stated
upper bound did not contain the paper's own figure. Now "$32$ to $43\%$".

Reviewer 1's point 12 is specifically about reporting precision, so an abstract
that undershoots the body is worth not handing them.

## Outstanding — these need the original assets and cannot be done from here

**3. Fig. 1 carries four typos** that are baked into the raster:

| in the figure | should read |
|---|---|
| Data **Patition** | Data Partition |
| Multi-**Horizion** | Multi-Horizon |
| **Desicion** Oriented Utility | Decision Oriented Utility |
| **GEANT** | GÉANT (every other mention in the paper is accented) |

`figures/fig1_framework_fixed.pptx` **already has all four corrected** in the
editable slide. What blocks the rest:

- Slide 1 is the live diagram (149 text runs). Slide 2 is a single flattened
  **picture** of slide 1 with no text at all, and `fig1.png` was exported from
  that picture — so the picture still shows the old spellings.
- Re-exporting needs PowerPoint. LibreOffice was tried and substitutes fonts so
  badly that every box overflows and the layout collapses; its output is not
  usable.

So, in PowerPoint: open `fig1_framework_fixed.pptx`, confirm slide 1 reads
Partition / Multi-Horizon / Decision / GÉANT, export slide 1 as PNG at 300 dpi
or more, save it over `figures/fig1.png`, and rebuild. (If you also refresh the
flattened copy on slide 2, keep the two in step.)

`fig1.png` is 1848×1051 and placed at `0.76\textwidth`, i.e. about **340 dpi
effective** — resolution is fine, only the spelling is wrong.

**4. All five author photographs are below IEEE's 300 dpi minimum.** IEEE sets
biography photos 1 inch wide, so the pixel width *is* the effective dpi:

| file | pixels | effective dpi |
|---|---|---|
| `sskim.jpg` | 200×280 | **200** |
| `swpark.jpg` | 224×286 | **224** |
| `Thiru.png` | 237×299 | **237** |
| `HyungJinKim.png` | 292×364 | 292 |
| `InHoRa.png` | 294×382 | 294 |

Each needs a replacement of at least 300×375 px from the original photograph.
Upscaling the existing files would not add detail and IEEE checks the submitted
file, so it is not a fix.

## Checks that pass

- Every main-text float is cited. (`fig_comp_global` and `fig_comp_shock` are
  Fig. 3's subfigures and are reached through the parent `fig_components` — not
  a defect.)
- All twelve supplementary identifiers (S-I…S-IX, S-1…S-3) are referenced from
  the main text.
- No template placeholders remain; the `\TODO` macro is defined but never
  invoked — Reviewer 1's point 12 asked for this.
- Gneiting (2011), requested by Reviewer 1, is reference [1] and is cited in
  §III-H.
- `tools/audit_numbers.py`: 137/137.
- The marked copy follows the editor's instruction literally — additions in
  blue, deletions not shown. The letter asked only to "mark any text you update
  or add with a special color (e.g., blue)".

## One judgment call worth a second look

The abstract says the quantile wins "on all four networks by 32 to 43 %". The
*direction* holds on all four networks (shock subset, every ratio from 2:1
upward), but the 32–43 % magnitudes are pooled global and shock figures, not
per-network ones. §V-D states the narrower claim carefully. Tightening the
abstract to match would mean rewording, not just renumbering, so it was left as
is.
