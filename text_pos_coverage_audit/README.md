# Canonical Validation POS coverage audit

`PENDING_HUMAN_REVIEW` · aggregate statistics only

This audit counts the complete original Validation utterances: IEMOCAP 647
(including one unknown emotion label) and MELD 1109. Counts are not repeated
across model seeds. It reuses the existing spaCy 3.7.2 / en_core_web_sm 3.7.1
annotations, original inputs, byte-BPE vocabulary and final degree-guarded plan.

No spaCy model is rerun. No CMERC, feature extractor or perturbation generator
is invoked. The original Fairseq `AlignedBPE` source-span checks run on CPU;
`setup()`, `plan()`, `edited()` and model-loading functions are never called.
Reading the vocabulary into a small index adapter does not initialize a model.

Run from this repository root using an existing Python environment with NumPy
and regex (the current `multimodalerc310` environment already has both):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/yangbin/miniconda3/envs/multimodalerc310/bin/python -B \
  -m text_pos_coverage_audit.run \
  --source-root /data2/yb/paper/lyx-msa/CMERC \
  --output reports/text_pos_coverage_audit
```

Use an empty output directory. Missing files, wrong source hashes, duplicate or
missing identities, changed POS versions, incomplete source offsets, or any
historical ADJ mismatch stop publication. Existing public evidence anchors the
POS receipt and final `degree_guarded` plans. The input/POS/plan files are joined
by dataset and the full source key; their row orders differ.

Definitions:

- Raw POS counts preserve all frozen POS annotations, including occasional
  punctuation tokens tagged as another POS. The token-share numerator instead
  intersects each POS with `not is_punct and not is_space`; its denominator is
  all tokens satisfying these flags. These shares sum to one.
- Utterance presence and the raw per-utterance mean include zero-count
  utterances. The CSV also contains the corresponding flag-filtered counts.
- Technical eligibility reuses the original `masking.spans`: preserve negation,
  lexical degree markers and all `advmod`; require alphabetic surface words,
  original complete observable byte-BPE spans, and at most 510 source BPE pieces.
  This is the historical spaCy surface-token boundary definition, not a new
  segmentation or a broader permission to edit syntactic constructions.
- Rejection categories are mutually exclusive in order: negation, degree/advmod,
  nonalphabetic, then unobservable BPE span. Technical eligibility establishes
  alignment feasibility, not preservation of emotion, grammar or meaning.
- The 0/1/2/3/4/5+ bins count word positions, not generated versions. The CSV
  separately bins raw, flag-filtered and technically eligible positions.
- All 31 nonempty subsets of ADJ/VERB/NOUN/ADV/INTJ use deduplicated utterance
  unions. Their denominators are explicitly `all_validation`, `no_pos_adj` or
  `no_eligible_adj`. Added coverage is the set difference from eligible ADJ,
  including when the combination itself does not contain ADJ.
- Empty emotion groups have zero counts and undefined rates; unknown labels
  remain in the full Validation denominator. Future supervised experiments
  would still need their own known-label eligibility protocol.

Historical ADJ validation recomputes all token-derived coverage columns by
emotion, all diversity histograms, and per-utterance original/eligible counts.
The historical selected-target count is outside this coverage audit and is not
reselected. No old or new perturbation is needed to compute these statistics.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest \
  --import-mode=importlib text_pos_coverage_audit \
  text_adjective_masking_pilot/tests -q
```

Only this package, aggregate CSVs, the report and source/hash manifests belong
in Git. Keep source text, annotations, token-level records, plans, encoder
assets and raw media in their existing private storage.
