# ToS-2026: out-of-time test set (to be built by the group)

This folder holds the small 2026 evaluation set described in the proposal. **It ships empty on
purpose.** The labels must come from two group members annotating independently, not from a
model, or the out-of-time evaluation would mean nothing.

## Steps

1. **Collect (manually, no scraping).** For each of ~8–10 services that are *not* in UNFAIR-ToS
   (e.g. a generative-AI assistant, a short-video app, an online marketplace), open the public
   Terms page, copy the text, and paste it into `raw/<service>.txt` (one file per service, UTF-8).
   Keep the section headings on their own lines. The splitter uses them to find relevant sections.
   Write down the URL and access date for each service in `sources.csv`.
   `raw/` is git-ignored and Docker-ignored, so the full text is never redistributed.

2. **Sample + create sheets**
   ```bash
   python src/tos2026.py prepare --target 350
   ```
   This keeps every sentence under a heading about disputes, arbitration, governing law,
   jurisdiction, termination, changes, liability, content, licences or AI, then fills up to
   `--target` with a random sample of the rest. It writes `sentences.csv`, `annotator_A.csv`
   and `annotator_B.csv`.

3. **Annotate independently.** Each annotator fills only their own sheet. Put `1` in each of
   `LTD TER CH CR USE LAW J A` that applies and leave the rest blank. Follow the UNFAIR-ToS
   guidelines (Lippi et al., 2019). Set `other_unfair = 1` for sentences that seem unfair but fit
   none of the 8 categories, e.g. *"we may use your prompts to train our models"*. Those are
   analysed qualitatively and are not scored.

   | code | category | typical example |
   |---|---|---|
   | LTD | Limitation of liability | "in no event shall we be liable…" |
   | TER | Unilateral termination | "we may suspend your account at any time" |
   | CH | Unilateral change | "we may modify these terms at any time" |
   | CR | Content removal | "we may remove content at our sole discretion" |
   | USE | Contract by using | "by using the service you agree…" |
   | LAW | Choice of law | "governed by the laws of California" |
   | J | Jurisdiction | "courts of Santa Clara County" |
   | A | Arbitration | "binding arbitration", class-action waiver |

4. **Agreement**
   ```bash
   python src/tos2026.py agree      # -> agreement.json (Cohen's kappa per label + binary), disagreements.csv
   ```
5. **Adjudicate.** Discuss every row of `disagreements.csv` and fill all `final_*` columns.
6. **Finalize**
   ```bash
   python src/tos2026.py finalize   # -> tos2026_gold.csv
   ```
7. Re-run `scripts/entrypoint.sh all` (or just `train`, `baselines` and `analyze`). Every model
   is then scored on `tos2026_gold.csv` automatically, and section 10 of `results/analysis.md`
   reports 2017-vs-2026 binary F1 with bootstrap CIs.

With Docker, `docker compose run tos tos2026 prepare` works the same way because this folder is
mounted into the container.
