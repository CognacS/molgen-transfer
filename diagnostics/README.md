# Early transfer uniqueness check

`early_uniqueness.py` runs an isolated fine-tuning diagnostic from the original
ZINC raw/EMA pair on `total_200` (100 training molecules). It uses the existing
model and loss, AdamW, training seed 0, batch 100, and the configured continued
EMA policy. It saves raw/EMA checkpoint pairs at 0, 10, 100, and 1,000 optimizer
steps. Evaluation and early stopping are replaced by the explicitly bounded
diagnostic; there is no FCD calculation or full test evaluation.

Each EMA snapshot generates a retained bank of 1,000 graphs in one batch. A fifth
bank uses final raw parameters. Every bank replays sampling seed 20261124 inside
an isolated RNG context, preserving the training RNG stream. No diagnostic
metrics are sent to W&B. Existing experiment outputs are never overwritten.

Run from the repository root with the usual prepared datasets and checkpoints:

```sh
python -u diagnostics/early_uniqueness.py
```

Requires one CUDA GPU. Outputs are under `outputs/uniqueness_audit`; checkpoints
are under `checkpoints/uniqueness_audit`. These directories must not already exist.
Core can supply this standalone script as a versioned file input to the existing
training image; its checksum and the model code checksum are recorded in
`provenance.json`. This does not require packaging `outputs/minimal`.

`report.json` distinguishes full-graph topology uniqueness (all samples, exact
labeled isomorphism), valid full-molecule SMILES uniqueness, and the original
valid-largest-fragment uniqueness. Coordinates and stereochemistry do not
distinguish identities. Full graph topology retains formal charge and bond type.
Per-sample CSVs show connected components and identity matches; tensor-only PT
banks retain every sampled graph attribute, including generated coordinates.

ZINC comparisons use its training partition, with size-only, atom-only and joint
filters applied to complete molecules before fragment selection. Both the QM9
size range 1–9 and observed cohort support 7–9 are reported, using C/N/O/F atom
compatibility. Overlap tables distinguish sample frequencies from distinct
identities, and compare whole-molecule and largest-fragment identities separately.
The unfiltered ZINC corpus and actual QM9 training cohort are separate references.
Exact source identity overlap can test literal reuse; it does not establish or
exclude a broader distributional influence from pretraining.

Checkpoint metadata identifies this as a diagnostic rather than a resumable
standard experiment. Inference loading uses the existing model loader.

## Best-checkpoint structural audits

`graph_structure_metrics.py` measures complete sampled graphs, without chemical
sanitization or largest-fragment filtering. Full-graph identity preserves every
component, atom type, formal charge and bond type. A Weisfeiler–Lehman hash only
indexes candidates; exact labeled graph isomorphism verifies every duplicate.
Node ordering, coordinates and stereochemistry do not distinguish identities.

Reports include connected-component count per graph; component-size distribution
pooled across all fragments; the fraction of atoms belonging to each fragment
size; connected fraction; largest-fragment sizes and retained node fractions;
node-count distribution; pooled atom composition; per-graph atom counts and
composition frequencies; and full-graph uniqueness over all draws. Pooled atom
fractions weight atoms, while atom-presence fractions weight graphs. Histograms
retain counts, including zero counts per atom type within each graph.

`generate_best_graph_audit.py --spec inputs/audit_spec.json` runs inference only
from frozen best EMA checkpoint collections. Its specification lists each model's
checkpoint path, parent W&B ID, vocabulary and sampling seed. Each model generates
one saved batch of 1,000 graphs, with generation batch size 1,000. W&B generation
audit runs retain metrics under `audit/fresh_1000/`; completed parent runs also
receive these metrics in their summaries. Active training runs are not resumed or
modified by the audit. Current-best snapshots from active training are explicitly
marked provisional and logged to their separate generation audit runs.

Metrics computed from retained selected-best test samples use the separate
`audit/best_test/` prefix on the corresponding completed W&B runs. The native
full-QM9 baseline uses `audit/reference_best_test/` on the full-data fine-tuning
comparison run. Retained test banks have 10,000 draws; fresh audit banks have
1,000. Uniqueness is sample-count dependent, so comparisons must use the same
bank size. These structural metrics have an all-samples denominator, unlike the
existing uniqueness metric's valid-largest-fragment denominator.
