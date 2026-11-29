# Diagnostic probes

`probes.csv` holds 42 short sentences, **written by hand for this project** (not copied from any
real ToS). They test *how* a model decides rather than how often it is right. Each group shares a
topic so the sentences work as minimal pairs:

| type | what it tests | expected |
|---|---|---|
| `canonical_unfair` | textbook phrasing of each category | the category |
| `paraphrase_unfair` | same meaning, **without** the usual trigger words | the category |
| `negation_fair` | trigger topic, but the clause protects the user | fair |
| `keyword_trap_fair` | contains a trigger word ("terminate", "arbitration", "by using") in a harmless sentence | fair |
| `modern_ai` | AI-era clauses (output disclaimers, model changes, automated bans, training on user data) | mostly mapped to an existing category; p33 is out-of-taxonomy and therefore "fair" for scoring |
| `fair_plain` | ordinary fair sentences | fair |

These are diagnostics, not a benchmark. With 42 items, report counts and examples, not decimals.
