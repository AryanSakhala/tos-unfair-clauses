# Project report (ACL format)

`main.tex` is the CS4765/6765 project report, written with the official ACL style files
(`acl.sty`, `acl_natbib.bst`, from https://github.com/acl-org/acl-style-files).
It follows the course template: Abstract, 1 Introduction, 2 Background, 3 Methodology,
4 Implementation details, 5 Evaluation (setup / metrics / results), 6 Individual contribution,
7 Conclusion, plus the required Limitations and Ethics statement. Limit: 8 pages excluding
references, limitations and ethics.

## Build the PDF
Any one of:
- **Overleaf:** upload this folder (all files plus `figures/`) and compile `main.tex` with pdfLaTeX.
- **Tectonic** (single binary, no TeX install): `tectonic -X compile main.tex`
- **TeX Live / MiKTeX:** `pdflatex main && bibtex main && pdflatex main && pdflatex main`

## Before submitting
- Fill in **§6 Individual contribution** (search for `TODO(Group 25)`).
- Check the **Use of AI assistants** paragraph in the Ethics statement against the course policy.
- Every number comes from `results/analysis.md`, `results/real_world.md` and
  `results/train_*.json`. If you re-run `eval`, check that the numbers still match.
