# Pipeline Examples

This directory contains example pipeline definitions for multi-stage SPINE processing.

## Pipeline Format

Pipelines are defined in YAML format with the following structure:

```yaml
workspace: null

defaults:
  profile: s3df_ampere
  time: "08:00:00"

stages:
  - name: stage_name
    config: path/to/config.yaml
    source: [input files or pattern]
    # source_list: /path/to/files.txt  # mutually exclusive with source
    # val_source / val_source_list are available for training stages
    # Composite datasets use named sources:
    # sources:
    #   primary: {source: /path/to/raw.root}
    #   cache: {source: /path/to/train/cache.spine-cache}
    # A joint dataset instead uses independent primary and secondary sources.
    # The primary drives task splitting; the complete secondary is shared.
    # sources:
    #   primary: {source_list: /path/to/primary.txt}
    #   secondary: {source_list: /path/to/secondary.txt}
    # validation_sources: ...         # same shape for validation
    # val_entry_fraction_range: [0.0, 0.5]  # validation-only partition
    # num_files: 2                           # resolved files, before task splitting
    # val_num_files: 1                       # resolved validation files
    # num_entries: 10000                     # exact main-dataset entry limit
    # val_num_entries: 1000                  # exact validation entry limit
    # entry_filter: /path/to/train-filter.yaml
    # val_entry_filter: /path/to/validation-filter.yaml
    # module_weight: {module: /path/to/checkpoint.ckpt}
    # weight_path: /path/to/composed.ckpt  # complete-model checkpoint
    # export_weights: /path/to/composed.ckpt  # terminal model-only stage
    # cache_repository: /path/to/train/cache.spine-cache
    # cache_stage: segmentation
    # set: [nested.config.key=value]
    profile: s3df_hopper    # optional stage override of the default
    ntasks: 4               # target tasks, or array concurrency with files_per_task
    files_per_task: 5       # optional, overrides even splitting and uses ntasks as concurrency cap
    depends_on: []          # optional list of stage names
```

`entry_fraction_range` and `val_entry_fraction_range` forward SPINE's
half-open fractional entry selectors. The generic full-chain pipelines retain
the entire validation source in their caches, validate training against
`[0.0, 0.5)`, and reserve `[0.5, 1.0)` for the final evaluation. Keeping the
derived caches complete preserves positional alignment for mixed datasets.
`num_files` and `val_num_files` truncate resolved source lists before scheduler
task splitting. For named mixed datasets, aligned targets are truncated together
while a shared `cache` repository remains scalar. For named joint datasets,
`num_files` restricts only the traversal-driving primary source. `num_entries` and
`val_num_entries` forward SPINE's exact entry-count limits;
they are mutually exclusive with the corresponding fractional selector.

Standalone `kind: filter` stages run the reusable `spine-filter` workflow
before raw data reaches the parser. A scan records per-source measurements;
its dependent build publishes a file-aware manifest and accepted-source list:

```yaml
- name: scan_train_filter
  kind: filter
  operation: scan
  config: filter/protodune-sp/space_points_260210.yaml
  source_list: /path/to/train.txt
  cache_dir: ${workspace}/filter/counts
  run_dir: ${workspace}/filter/train/scan
  workers: 16

- name: build_train_filter
  kind: filter
  operation: build
  depends_on: [scan_train_filter]
  config: filter/protodune-sp/space_points_260210.yaml
  source_list: /path/to/train.txt
  cache_dir: ${workspace}/filter/counts
  output: ${workspace}/filter/train/accepted.yaml
  output_source_list: ${workspace}/filter/train/accepted_files.txt
  run_dir: ${workspace}/filter/train/build
```

SPINE stages consume these artifacts through `entry_filter` and
`val_entry_filter`. Apply them whenever a stage reads the corresponding raw
LArCV domain; do not reapply them to compact cache repositories.

`ntasks` controls scheduler-array splitting and, when paired with
`files_per_task`, caps concurrent array tasks. `workers` belongs specifically
to `spine-filter scan` and controls source-file inspection processes within its
single CPU job. SPINE's `num_workers` independently controls DataLoader worker
processes inside one training or inference task.

## Usage

```bash
./submit.py \
  --pipeline pipelines/my_pipeline.yaml \
  --workspace /path/to/workflow
```

Pipeline settings resolve in this order: profile defaults, pipeline `defaults`,
stage fields, global CLI overrides, then stage-specific module-weight
overrides. For example, this runs every stage with the same checkout and
scheduler account while overriding any profiles in the YAML:

```bash
./submit.py --pipeline pipelines/my_pipeline.yaml \
  --workspace /path/to/workflow \
  --spine-path /path/to/spine --profile s3df_hopper --account my_account
```

Pipeline-wide CLI overrides are supported for software paths, profiles,
scheduler resources, and first-class SPINE runtime options. Data sources,
outputs, dependencies, and run lifecycle settings remain on their individual
stages. Unknown fields and unsupported pipeline CLI options are rejected rather
than ignored.

A pipeline can expose a one-checkpoint warm start by declaring how each
standalone training module maps back to the full-chain checkpoint namespace:

```yaml
- name: train_uresnet_ppn
  config: train/nd-lar/uresnet_ppn/train_260409.yaml
  stage: train
  run_dir: ${workspace}/train/uresnet_ppn
  warm_start:
    uresnet: uresnet_ppn.uresnet
    ppn: uresnet_ppn.ppn
```

Then one option initializes every training stage with such a declaration:

```bash
./submit.py --pipeline pipelines/nd-lar/full_chain_260924.yaml \
  --workspace /path/to/workflow \
  --warm-start /path/to/existing/full_chain.ckpt
```

All generic, ND-LAr, and ProtoDUNE-SP training pipelines provide these
declarations. Pipelines without training stages, such as production-only
inference workflows, intentionally do not accept a warm start.

Warm starts import parameters only; they do not restore optimizer, scheduler,
or iteration state. Cache, export, and evaluation stages are unaffected. On a
pipeline retry, a stage's own resumable checkpoint takes precedence over the
warm start. The cache stages still consume the weights newly produced by their
upstream training stages.

An existing checkpoint can initialize one destination module without editing
the stable pipeline document. Qualify each override by both stage and module:

```bash
./submit.py --pipeline pipelines/my_pipeline.yaml \
  --workspace /path/to/workflow \
  --stage-module-weight train_uresnet_ppn \
    uresnet_ppn=/path/to/uresnet_ppn.ckpt \
  --stage-module-weight train_graph_spice \
    graph_spice=/path/to/graph_spice.ckpt
```

The option may be repeated. It overrides a matching `module_weight` entry in
YAML and initializes parameters without requesting training-state resume.

To continue an interrupted workflow in the same workspace, cancel or confirm
termination of its old jobs and restart at the first failed stage:

```bash
./submit.py --pipeline pipelines/my_pipeline.yaml \
  --workspace /path/to/workflow \
  --from-stage cache_train_fragment_graphs
```

Earlier stages are treated as completed. Retry attempts preserve previous
scheduler artifacts, and training resumes the latest checkpoint when one is
available. An optional `--to-stage NAME` bounds the submitted range
inclusively.

See `icarus_production_example.yaml` for a complete example.

## Generic staged training

`generic/uresnet_ppn_to_graph_spice_240805.yaml` defines the first cached model
transition:

1. Train standalone UResNet-PPN and select `snapshot-best.ckpt`.
2. Materialize its canonical `seg_pred` and adapted `clust_label_adapt`
   products, together with `ppn_points`, into separate training and validation
   sharded cache repositories.
3. Train standalone Graph-SPICE from raw LArCV truth plus the aligned cache.

Each split has one logical `.spine-cache` repository. Every source and stage
owns an immutable HDF5 V2 shard internally, while downstream jobs consume the
repository as one input. This avoids copying prior stages or maintaining
physical cache-file lists.

Cache stages declare `cache_repository` and `cache_stage`. spine-prod generates
one publication identity per submission, registers its fence inside the
scheduled job after dependencies clear, and shares it across every array task
and scheduler chunk. It derives SPINE's completion barrier from the number of
source files assigned to the stage.

The generic pipelines define their train and validation inputs once under
`collections.splits`. A stage-level `for_each` expands cache templates into
independent, concretely named jobs before dependency validation and submission.
The full-chain workflow finishes with a CPU-only `export_weights` stage that
loads every standalone `snapshot-best.ckpt` and writes one directly runnable
full-chain checkpoint plus its SHA-256 sidecar. It then evaluates that exact
checkpoint on the held-out dataset and runs a dependent CPU-only report stage:

```yaml
- name: report_full_chain
  kind: report
  depends_on: [evaluate_full_chain]
  config: test/common/full_chain/report_v1.yaml
  input_dir: ${workspace}/metrics/full_chain/raw/latest
  output_dir: ${workspace}/metrics/full_chain/report/artifacts
  run_dir: ${workspace}/metrics/full_chain/report
  checkpoint: ${workspace}/weights/full_chain_240805.ckpt
  dataset: ${validation_source}
  dataset_selection:
    entry_fraction_range: [0.5, 1.0]
  profile: s3df_milano
```

`spine-report` recursively consumes every completed analyzer CSV shard. The
resolved report recipe records the dataset and hashes the composed checkpoint;
`summary.json` and plots are written beneath the stable artifact directory.

All maintained full-chain reporting pipelines share the SPINE 1.4.4 metric
recipe. Their evaluators emit node-aligned `shower_primary_eval` records using
the same target and purity policy as each model's shower objective. The report
retains the historical matched group-primary metric separately. Older model
revisions that disable closest-fragment targets keep that policy in evaluation.
Ghost-aware confusion records also provide overall semantic recall alongside
the existing conditional recall, without changing adapted-space clustering.

After updating an existing workspace, rerun evaluation and then reporting to
populate the new shower-node records; the existing weights remain usable.
This applies to every existing reporting pipeline. Detector inference support
alone does not imply a full-chain evaluation/report bundle is available.

The generic pipelines declare `workspace: null`; choose the shared output root
at launch with `--workspace /path/to/workflow`. They use SPINE's
target-qualified source overrides for the mixed Graph-SPICE dataset and
`--module-weight` for the cached segmentation jobs; it requires no generic
`--set` overrides. SPINE validates stored source provenance and fails rather
than silently pairing the wrong events.

To run against an unreleased checkout, pass `--spine-path /path/to/spine` when
submitting the pipeline. A stage-level `spine_path` remains available when only
one stage needs a different checkout.

## ProtoDUNE-SP staged training

`protodune-sp/full_chain_260210.yaml` extends the same cache-and-train model to
a chain with learned deghosting. It first scans the train and validation file
collections and rejects entries containing 500,000 or more reconstructed space
points. It then trains binary UResNet deghosting,
then materializes calibrated charge, the original-row mapping and raw
supervision exactly once. UResNet-PPN trains on that cached point domain, so
the expensive deghosting, calibration and LArCV parsing paths are not repeated
each epoch. The remaining Graph-SPICE and GrapPA transitions publish only their
new products to the split repositories.

The `260210` pipeline intentionally preserves the deployed model choices. It
is the reviewable baseline from which a new dated ProtoDUNE-SP revision can
adopt selected decisions from the generic `260828` study.

## ND-LAr staged training

The ND-LAr `250505`, `250515`, `260310`, and `260409` pipelines apply the same
five-model cached workflow to its busy images. Unlike ProtoDUNE-SP, they require
neither deghosting nor an entry-size filter. Each pipeline selects the exact
dated component composition used by its inference counterpart.

The first two training jobs use four GPUs with per-rank minibatches selected to
match the historical global A100 batch sizes. The three cached GrapPA jobs run
on one GPU and retain their historical global update sizes without repeatedly
loading the raw sparse images.

The two remaining inference releases still have canonical shared models and
appropriate component recipes but deliberately no stage-cache pipeline. The
`240819` release deploys 2x2 debug weights, while `250806` used stochastic event
overlay whose changing event identity is incompatible with aligned per-source
cache provenance.

ProtoDUNE-SP cache arrays partition only the authoritative `primary` LArCV
source. Every task receives the same scalar `cache` repository path, and the
cache reader projects its immutable source shards onto that task's raw-source
subset.

### Recovering the PPN cache transition

Caches produced before `ppn_points` was retained need only their segmentation
stage rebuilt. Preserve the trained UResNet-PPN and Graph-SPICE weights by
submitting the bounded cache pair first:

```bash
./submit.py --pipeline pipelines/generic/full_chain_240805.yaml \
  --workspace /path/to/workflow \
  --from-stage cache_train_segmentation \
  --to-stage cache_validation_segmentation \
  --spine-path /path/to/fixed/spine
```

After both jobs complete, continue from the failed transition without
resubmitting Graph-SPICE training:

```bash
./submit.py --pipeline pipelines/generic/full_chain_240805.yaml \
  --workspace /path/to/workflow \
  --from-stage cache_train_fragment_graphs \
  --spine-path /path/to/fixed/spine
```

## 2x2 staged training

`2x2/full_chain_240719.yaml` and `2x2/full_chain_240819.yaml` train the five
learned components of the corresponding supported inference releases. Their
inputs are the MPV/MPR v1 and v2 train/test file lists respectively. They use
split cache repositories, support full-chain warm starts, export the five best
component checkpoints, evaluate on the held-out test half, and publish a report.

The shared models preserve the deployed architectures and objectives. July
retains PPN endpoint classification and Graph-SPICE spatial size 6144; August
uses no endpoint classification and spatial size 320. Both use the 2x2 graph
limits, local-feature radii, and six-class interaction head. Neither requires
deghosting or ND-LAr's busy-event graph filters.

The training resource policy uses four A100 GPUs for each UResNet-backed
training job (UResNet-PPN and Graph-SPICE), one A100 for each GrapPA training
job, Adam at 0.001, and eight loader workers. UResNet-PPN permits 100 epochs;
the other models permit 50 epochs. All training recipes use integrated
validation, early stopping, and best-checkpoint selection.

Global batches are 512 for UResNet-PPN, 256 for Graph-SPICE and both fragment
GrapPAs, and 512 for interaction GrapPA. Across four GPUs, UResNet-PPN and
Graph-SPICE batches correspond to 128 and 64 events per rank, respectively.
Cache materialization uses 64 events per batch.

```bash
./submit.py --pipeline pipelines/2x2/full_chain_240819.yaml \
  --workspace /path/to/2x2-v2-training \
  --spine-path /path/to/spine
```

The validation half used during training is `[0.0, 0.5)`; final evaluation
uses `[0.5, 1.0)`. Cache stages retain all validation events so that the
Graph-SPICE mixed dataset remains aligned with its raw sources. Metric
evaluation omits optical flashes and hardware triggers, which are absent from
some MPV/MPR files and are not used by the metric post-processors or analyzers.

### Current 2x2 variant: `261007`

`2x2/full_chain_261007.yaml` is the new training candidate on MPV/MPR v2.
It adopts the current generic/ProtoDUNE-SP task policies and ND-LAr augmentation
and overlap supervision. The historical `240719` and `240819` variants retain
their deployed definitions.

Changes relative to `240819`:

| Area | `261007` update | Reference |
| --- | --- | --- |
| PPN targets | Explicit `restrict_to_clusters: true` | Current common PPN loss |
| Shower-primary targets | Explicit `use_closest: true`, with high-purity and predicted-group selection | Current common shower loss / generic `260828` |
| GrapPA features | Local direction and dE/dx radii change from `-1` to 5 voxels in all three branches | Current common networks |
| Interaction PID targets | Require particle-group IoU of at least 0.5 | ND-LAr `260924`, generic `260828`, ProtoDUNE-SP `260906` |
| Interaction-primary targets | Same overlap gate; only the fragment closest to the truth creation point is primary, other matched pieces receive secondary label 0 | Same current full-chain losses |
| Interaction grouping | Enable `grouping_through_track` in full-chain aggregation and cache production | ProtoDUNE-SP current full chain |
| Image training | Independent x/y/z reflections with probability 0.5 around the geometry center, plus automatic lattice period | ND-LAr `260924` pipeline |
| MPV/MPR evaluation truth | Remove empty neutrino inputs and use the multi-primary-group `nu_id` proxy | Current ND-LAr evaluation |

Interaction caches and their cached training loss share the exact overlap and
closest-primary policy. Standalone interaction models retain the ordinary
truth-group loss, as in the current generic recipes. Track training likewise
uses the standalone network, while cache and full-chain models enable group
materialization. The mixed Graph-SPICE training dataset applies reflections
after merging raw and cached products; validation remains unaugmented.

The report reuses the latest shared metric recipe: five-class and collapsed
shower/track semantic confusion, PPN distances in cm, fragment/particle/
interaction clustering, training-aligned shower-node primary classification,
the separate matched group-primary comparison, particle PID, primary and
orientation metrics. The MPV/MPR truth correction makes the neutrino-origin
quality cuts meaningful for this sample. All 2x2 revisions use the shared
reporting recipe while preserving their model-specific shower target policy.

The v2 dataset, `mr5-0` geometry, five-stage chain, Graph-SPICE spatial size 320,
2x2 graph-distance limits, six-class PID head, and shared training resources
are retained. Detector-specific deghosting, calibration, ND-LAr edge filters,
and ND-LAr graph-distance limits are not included.

```bash
./submit.py --pipeline pipelines/2x2/full_chain_261007.yaml \
  --workspace /path/to/2x2-current-training --spine-path /path/to/spine
```

Use a fresh workspace to build feature and target caches for this revision.
The pipeline exports `weights/full_chain_261007.ckpt` and evaluates that
checkpoint through `test/2x2/full_chain/evaluate_261007.yaml`. This revision
is available for training and evaluation only; it has no released inference
configuration.

## ProtoDUNE-VD staged training

`protodune-vd/full_chain_261014.yaml` is the current training candidate on
MPV/MPR v0. It uses 200 electrons/ADC before recombination, matching the inverse
VD MC calorimetry constant of 0.005 ADC/electron, and applies no additional
post-processing gain. Interaction PID and primary supervision require a
truth-group IoU of at least 0.5; only the matched piece closest to the creation
point is labeled primary. The orientation head is supervised from cached
endpoint targets. Its evaluator reports deghosting, segmentation, PPN,
clustering, PID, primary identification, and track orientation performance.
Use a new workspace for this revision so its calibrated caches are independent
of the historical recipes. It is not a released inference model.

`protodune-vd/full_chain_260118.yaml` and
`protodune-vd/full_chain_260128.yaml` train the six components used by the
corresponding released inference configurations on MPV/MPR v0. They share the
same model architecture and in-chain calibration, and select their respective
released post-processing recipes for evaluation.

Each pipeline scans the train and validation inputs, accepts entries with fewer
than 500,000 reconstructed space points, trains binary deghosting, and caches
collection-rescaled calibrated data with its original-row mapping. UResNet-PPN
trains from that point domain. Segmentation, fragment graphs, and particle
graphs are published successively into one cache repository per split.

The historical recipes retain `protodunevd_v5` geometry and calibration constants,
Graph-SPICE spatial size 6144, and five PID classes. Particle supervision reads
`particle_corrected` and `neutrino_mpv`. Interaction caches contain the PID,
primary, and edge targets configured by the released models; no orientation
loss is configured. The shared report evaluates deghosting and the standard
segmentation, PPN, clustering, and reconstructed-object metrics.

UResNet-backed training stages use four A100 GPUs. Deghosting uses a global
batch of 16 and 50 epochs; cached UResNet-PPN uses 32 events per rank and a
100-epoch limit; Graph-SPICE uses 32 events per rank and 50 epochs. The three
GrapPA stages use one A100 each, 50 epochs, and batches of 64 (shower), 128
(track), and 256 (interaction). All trainers use Adam at 0.001, validation-loss
early stopping, and best-checkpoint selection. Expandable segments remain
explicit opt-in.

All three VD pipelines allow 72 hours for UResNet-PPN training, 16 hours for
track GrapPA training, four hours for interaction GrapPA training and each cache
stage, and three hours for full-chain evaluation. The other stage limits are
unchanged.

```bash
./submit.py --pipeline pipelines/protodune-vd/full_chain_261014.yaml \
  --workspace /path/to/protodune-vd-training --spine-path /path/to/spine
```

All three pipelines support warm starts and stage-level recovery. They export the
six best component checkpoints into one full-chain checkpoint, evaluate that
checkpoint on `[0.5, 1.0)` of the validation source, and publish its metric
report. Training validation uses `[0.0, 0.5)`; cache stages retain the complete
accepted validation domain. The `260128` evaluator retains its released
post-processing gain correction. Released inference models and their
`latest` selection are unchanged.

## DUNE-HD staged training

`dune-hd-10kt-1x2x6/full_chain_261022.yaml` trains a new six-component candidate
on MPV/MPR v1, using `dune10kt_v4_1x2x6` geometry and six PID classes. The
released `260202`, `260510`, and `260626` inference configurations and their
`latest` selection remain unchanged. Use a new workspace for this candidate.

The candidate converts collection charge with `1 / 0.005045`, approximately
198.2160555 electrons/ADC, before modified-box recombination. This is the
inverse collection-plane `dune10kt_calorimetryalgmc.CalAreaConstants` value in
[the pinned DUNE calorimetry configuration](https://github.com/DUNE/dunesw/blob/61fa3cb5d95a4786a2cf674b9f5d6b0fc3f453cc/fcl/common/calorimetry_dune10kt.fcl).
Lifetime correction uses 10400 microseconds and drift velocity 0.160563 cm/us.
The candidate evaluator removes the historical compensating post-processing
gain. Interaction PID and primary targets require group IoU of at least 0.5,
primary matching selects the closest piece, and cached endpoint targets
supervise track orientation. FD-HD network architectures and graph distances
are retained.

The pipeline builds file-aware entry filters from measured space-point counts,
accepting fewer than 500,000 reconstructed points per event. No reference skip
list is hardcoded. It then trains deghosting, UResNet-PPN, Graph-SPICE, shower,
track, and interaction aggregation, with immutable cache stages between them.
Train and validation sources default to
`/sdf/data/neutrino/dune/sim/hd/mpvmpr_v1/{train,test}_file_list.txt`.
Training validation uses `[0.0, 0.5)` of the accepted validation domain;
full-chain evaluation uses `[0.5, 1.0)` of the validation source.

These resource settings are initial estimates pending the FD-HD smoke test:

| Trainer | A100 GPUs | Batch | Epoch limit | Time limit |
| --- | ---: | --- | ---: | --- |
| Deghosting | 4 | 12 global | 50 | 120 h |
| UResNet-PPN | 4 | 32 per rank | 100 | 72 h |
| Graph-SPICE | 4 | 32 per rank | 50 | 48 h |
| Shower GrapPA | 1 | 16 | 50 | 24 h |
| Track GrapPA | 1 | 32 | 50 | 16 h |
| Interaction GrapPA | 1 | 128 | 50 | 8 h |

The FD-HD smoke run exhausted GPU memory with four events per rank. All FD-HD
revisions therefore use three events per rank (12 global) for deghosting,
while retaining the 500,000-point filter. This reduced batch awaits validation.

Cache stages and raw metrics each allow eight hours; export and reporting allow
30 minutes. Cache batches are 4 for deghosting, 16 for segmentation and fragment
graphs, and 128 for particle graphs. Trainers use eight loader workers, Adam at
0.001, validation-loss early stopping, and best-checkpoint selection. The
pipeline supports the standard optional warm start, with no fixed pretrained
checkpoint or expandable-segment requirement.

```bash
./submit.py --pipeline pipelines/dune-hd-10kt-1x2x6/full_chain_261022.yaml \
  --workspace /path/to/dune-hd-training --spine-path /path/to/spine
```

The legacy pipelines preserve the released model and post-processing behavior:

| Pipeline revision | Training components | Default dataset | Calibration and evaluation |
| --- | --- | --- | --- |
| `260202` | February model | MPV/MPR v0 | Original gain 1000 and drift velocity 1.60563; February post-processing |
| `260510` | May model | MPV/MPR v1 | Original gain 1000 and drift velocity 0.160563; February post-processing |
| `260626` | May model | MPV/MPR v1 | Same training as May; June post-processing gain correction |

Each lives at `pipelines/dune-hd-10kt-1x2x6/full_chain_<revision>.yaml` and
supports the same filtering, cache stages, optional warm starts, and resource
budgets as the candidate. These are staged retraining recipes for the released
models, not reproductions of the original optimizer history. They retain the
historical interaction objectives without the candidate's IoU cuts or
orientation loss. February defaults to
`/sdf/data/neutrino/dune/sim/mpvmpr_v0/`; the v1 recipes use
`/sdf/data/neutrino/dune/sim/hd/mpvmpr_v1/`. Keep separate workspaces for
calibration revisions.

## SBND staged pipelines

`sbnd/full_chain_<model revision>.yaml` provides one training pipeline per model:
eight released model revisions and the `261029` candidate. I/O and post-processing
variants retain separate evaluation configs without duplicating training.

| Model/pipeline revisions | Dataset documented in the SBND inference README | Default site |
| --- | --- | --- |
| 240720, 240814 | MPV/MPR v01 | S3DF |
| 250328, 250901, 260304, 260316 | MPV/MPR v02 | S3DF |
| 260501, 260521, 261029 candidate | Gen-II sbndcode v10_14_02 | S3DF |

Inference-only revisions `240918`, `250818`, `260218`, and `261019` have evaluators
under `config/test/sbnd/full_chain/`, selecting models `240814`, `250328`,
`250901`, and `260521` respectively. Each historical pipeline evaluates the
same-dated inference recipe. The candidate evaluates October post-processing
with the compensating gain removed.

The source-list defaults are the exact train/test paths in
[`config/infer/sbnd/README.md`](../config/infer/sbnd/README.md). The pipeline's
`variables` block holds both paths; override them with `--source-list` and
`--val-source-list` for an alternate dataset/site.
All pipelines currently target S3DF. The documented MPV/MPR v02 and Gen-II
source lists are Polaris `/lus/eagle/` paths; override both with S3DF-accessible lists whose entries also point to local data before running.
No S3DF mirror paths are assumed.
Use a separate workspace for each revision. These recipes preserve released
architectures and objectives while using the current staged training protocol;
they do not reproduce the original optimizer history.

```bash
./submit.py --pipeline pipelines/sbnd/full_chain_261029.yaml \
  --workspace /path/to/sbnd-training --spine-path /path/to/spine
```

All recipes filter events with 500,000 or more reconstructed points, train six
components, export a full-chain checkpoint, and evaluate/report held-out events.
Training validation uses `[0.0, 0.5)` of the accepted validation domain; final
evaluation uses `[0.5, 1.0)` of the validation source. Optional warm starts use
the same module mapping as the other detector pipelines. SPINE 1.4.4 evaluates
the starting model before training by default.

The starting batches follow the historical
[SBND training configs](https://github.com/bear-is-asleep/sbnd_spine_train/tree/master),
normalizing their four-GPU global batches to per-GPU minibatches:

| Trainer | S3DF A100 GPUs | Batch per GPU | Global batch |
| --- | ---: | ---: | ---: |
| Deghosting | 4 | 4 | 16 |
| UResNet-PPN | 4 | 25 | 100 |
| Graph-SPICE | 4 | 50 | 200 |
| Shower GrapPA | 1 | 32 | 32 |
| Track GrapPA | 1 | 32 | 32 |
| Interaction GrapPA | 1 | 128 | 128 |

These are rough starting settings without a new SBND memory/throughput benchmark.
The cached training protocol and Gen-II dataset differ from the reference.
Image trainers use `s3df_ampere_full`, GrapPA/cache/evaluation stages use
`s3df_ampere`, and CPU utility stages use `s3df_milano`. Cache batches are unchanged.
Trainers use Adam at 0.001, up to 50 epochs (100 for candidate PPN), validation-loss
early stopping and best-checkpoint selection. Deghosting allows five days, matching
the existing ProtoDUNE/FD pipeline budgets. All other trainers allow three days,
anchored to the 72-hour requests in the reference SBND `train_*_full.sh` scripts.
These are initial scheduler budgets, not measured completion times; cached
GrapPA training also differs from the reference four-GPU training jobs.
Cache/evaluation allow eight hours and export/report allow 30 minutes.

Early models retain average charge rescaling; collection-only models retain
collection rescaling. Before May 2026, the deghosting cache's `data_calib` stores
rescaled charge through an identity calibration. May models retain their
original in-model calibration. October evaluation retains its compensating
post-processing gain. All versions retain five PID classes and orientation
supervision, including cached orientation targets.

Evaluation adds ghost-aware semantic confusion (including overall recall) and
training-aligned shower-primary records. The `240720`, `240814`, and `240918` evaluators retain
`use_closest: false`. Training evaluators omit optical/CRT input products and
flash/CRT matching, so these reports measure charge reconstruction rather than
optical matching performance. Production inference and latest selection remain
unchanged.

### SBND 261029 candidate

The candidate retains the May 21 networks, five PID classes, collection charge
rescaling, 5-voxel GrapPA features, track-based interaction grouping, current
restricted PPN/shower-primary objectives, and orientation supervision. It moves
the simulation gain correction before recombination: `1 / 0.02019` electrons/ADC
replaces the data gain 47.551. Candidate post-processing removes October's
compensating gain, while preserving the remaining reconstruction settings.

Reconstructed-particle PID/primary targets require truth-group IoU of at least
0.5. Primary supervision uses the closest matched piece and labels other pieces
secondary. The same objective produces cached targets and trains from them;
standalone truth-particle objectives remain separate. Candidate labels exclude
secondary/MPR PID and MPR primary labels consistently in training, caches and
evaluation, matching the other current detector recipes.

Image augmentation is disabled in the candidate pipeline pending further
validation. Optional SBND reflection/lattice modifiers remain available for
later use; none is applied by default. The PPN modifier preserves raw-to-cache
indices by moving the image frame with the reflected points. Cache production
and validation remain unaugmented. Candidate PPN has a 100-epoch
ceiling, and loaders use eight workers. The pipeline keeps filtering, initial
validation, optional warm starts, held-out evaluation, overall recall and
training-aligned shower reporting. No candidate weights are published and
production latest selection remains on `261019`.

### SBND interaction GrapPA augmentation family (`261204`)

`sbnd/grappa_inter_augment_exotic_261204.yaml` trains the exotic baseline with
one graph augmentation at a time. Launch it in the exotics workspace after
`full_chain_261120_exotic` has cached `particle_graphs_ancestry` for both
splits.

The trainer, `train_from_particle_cache_261204_exotic_ancestry`, is the exotic
baseline reading `particle_graphs_ancestry` with the ancestor groups loaded;
model, orientation, batch, seed and schedule are unchanged. A variant is one
mod plus a probability set by its stage, and every run trains from scratch
(the pipeline rejects `--warm-start`).

| Test | Stages | Mod | Probability set |
| --- | --- | --- | --- |
| Random node dropout | `train_grappa_inter_node_dropout_{p10,p50}` | `node_dropout_grappa_inter` | `augment.node_dropout.probability` |
| Random edge dropout | `train_grappa_inter_edge_dropout_{p10,p50}` | `edge_dropout_grappa_inter` | `augment.edge_dropout.probability` |
| Ancestor dropout | `train_grappa_inter_ancestor_dropout_{p10,p50}` | `augment_grappa_inter` | `augment.node_dropout.probability` |

Run any subset of variants:

```bash
./spine-prod/submit.py --pipeline spine-prod/pipelines/sbnd/grappa_inter_augment_exotic_261204.yaml \
  --workspace $WS --select-stage train_grappa_inter_ancestor_dropout_p10
```

Training logs, TensorBoard events and weights land in
`train/grappa_inter_<variant>`. To add a probability, add one entry to
`collections.probabilities`; to add an augmentation, add a mod under
`config/train/sbnd/modifier/` and one train template.

### SBND interaction GrapPA CNN encoder family (`261214`)

`sbnd/grappa_inter_cnn_encoder_261214.yaml` trains the sparse CNN node/edge
encoders on truth and on reco particles, each with three augmentation
settings. Launch it in the exotics workspace after `full_chain_261120_exotic`
has cached `particle_graphs_ancestry` for both splits.

Truth trainers (`train_261214_cnn`) build truth particle groups, graphs and
images live from the mixed lists, selected by the workspace's space-point
filters. Reco trainers (`train_reco_261214_cnn`) read the cached exotics
particle graphs (the augmentation family's trainer,
`train_from_particle_cache_261204_exotic_ancestry`) and encode the cached reco
particles from `data_calib`. Both use one network, `network_261214_cnn`: the
exotics graph (track-track edges up to 250 voxels) and six-class head, sparse
residual CNN node and edge encoders (`encoder_cnn_261214`, 64 features each)
and no orientation, which classifies start/end points that CNN encoders do not
produce. Both train 16 events per GPU, the most the edge CNN fits on an A100,
with three loader workers per rank to stay within the Polaris 4096-thread
per-user limit. Augmentation comes only from mods, and every run trains from
scratch (the pipeline rejects `--warm-start`).

| Augmentation | Truth stage | Reco stage | Mods |
| --- | --- | --- | --- |
| None | `train_grappa_inter_cnn_truth` | `train_grappa_inter_cnn_reco` | none |
| Lattice phase | `train_grappa_inter_cnn_truth_lattice` | `train_grappa_inter_cnn_reco_lattice` | `lattice_phase_grappa_inter:261214` |
| Lattice phase + ancestor dropout | `train_grappa_inter_cnn_truth_lattice_ancestor_p10` | `train_grappa_inter_cnn_reco_lattice_ancestor_p10` | `lattice_phase_grappa_inter:261214`, `augment_grappa_inter:261203` |

The lattice-phase mod shifts each node and edge image by an independent random
phase per axis during training (`period: auto`, 16 for depth 5). Truth
trainers derive ancestors live from the cluster labels; reco trainers read the
cached ancestor groups.

Each `evaluate_<run>` stage scores the run's best checkpoint on the held-out
half `[0.5, 1.0]` of the validation split, logging per-batch loss, accuracy and
count for PID, primary and edge grouping to CSV under `metrics/<run>`. Lattice
phase and dropout act only in training, so one evaluator per input
(`evaluate_261214_cnn`, `evaluate_reco_261214_cnn`) serves every variant. Truth
evaluations split the validation files over four packed single-GPU tasks; reco
evaluations shard the cache entries over the node's four GPUs.

```bash
./spine-prod/submit.py --pipeline spine-prod/pipelines/sbnd/grappa_inter_cnn_encoder_261214.yaml \
  --workspace $WS --select-stage train_grappa_inter_cnn_reco_lattice
```

Training logs, TensorBoard events and weights land in
`train/grappa_inter_cnn_<inputs>[_<augmentation>]`.

Every run has a node-only encoding (noe) twin, `train_grappa_inter_cnn_noe_<inputs>[_<augmentation>]`
with its `evaluate_*` stage, trained with `train_261214_cnn_noe` /
`train_reco_261214_cnn_noe` and scored with `evaluate_261214_cnn_noe` /
`evaluate_reco_261214_cnn_noe`. Their network, `network_261214_cnn_noe`, keeps
the CNN node encoder but appends each voxel's normalized absolute position to
its charge (`coord_conv`, `spatial_size: 6144` as the SBND chain's
Graph-SPICE), drops the edge encoder, and gives edges no features, so the GNN
edge MLP sees only the two node embeddings. Without per-pair edge images it
needs far less GPU memory, so it trains at the baseline's 128 events per GPU
(the edge CNN runs at 16). Its lattice phase uses the node-only mod
`lattice_phase_grappa_inter_noe:261214`; ancestor dropout uses the same
`augment_grappa_inter:261203`.

Every run also has a hybrid (geoe) twin,
`train_grappa_inter_cnn_geoe_<inputs>[_<augmentation>]` with its `evaluate_*`
stage, trained with `train_261214_cnn_geoe` / `train_reco_261214_cnn_geoe` and
scored with `evaluate_261214_cnn_geoe` / `evaluate_reco_261214_cnn_geoe`. Its
network, `network_261214_cnn_geoe`, is the node-only network with the
baseline's 19 geometric edge features restored (the closest voxel of each
particle to the other, their unit displacement and distance, and the
displacement's outer product): truth runs compute them live, reco runs read
the exotic baseline's cached `particle_graph_edge_features`, so only the node
encoder differs from the baseline. It shares the node-only mods and batch.

### SBND interaction GrapPA GNN capacity family (`261216`)

`pipelines/sbnd/grappa_inter_gnn_capacity_261216.yaml` tests whether the
message-passing GNN shared by the exotic baseline and the CNN hybrid limits
the edge and primary heads, which fit no better on training than on
validation. Each option changes only the GNN:

| Option | Change |
|---|---|
| `gnn_mp5` | five message-passing rounds (`num_mp`) instead of three |
| `gnn_w256` | edge, message and aggregation MLPs 256 wide instead of 128 |

Each is trained on two inputs, from scratch:

- `train_grappa_inter_<option>_baseline`: the exotic baseline
  (`train_from_particle_cache_261216_exotic_ancestry_<option>`, no mod).
- `train_grappa_inter_<option>_cnn_geoe_reco_lattice`: the reco hybrid with
  the node-only lattice mod (`train_reco_261216_cnn_geoe_<option>`), with its
  `evaluate_*` stage on the held-out validation half
  (`evaluate_reco_261216_cnn_geoe_<option>`).

Launch it with `--workspace` set to the `full_chain_261120_exotic` workspace,
e.g. `--select-stage train_grappa_inter_gnn_mp5_baseline`.

### SBND interaction GrapPA CNN encoder capacity family (`261221`)

`pipelines/sbnd/grappa_inter_cnn_capacity_261221.yaml` trains the reco hybrid
with lattice phase (`train_grappa_inter_cnn_geoe_reco_lattice`: CNN node
encoder, cached geometric edge features, default GNN) with a larger CNN node
encoder. Each option changes one setting of `encoder_cnn_261214`:

| Option | Change |
|---|---|
| `enc_f128` | 128 output features instead of 64 (GNN node input widens to match) |
| `enc_d6` | depth 6 instead of 5 (lattice period `auto` follows the stride, 32) |
| `enc_w48` | 48 initial filters instead of 32 |
| `enc_r3` | three residual blocks per level instead of two |

Each `train_grappa_inter_<option>_cnn_geoe_reco_lattice` stage uses
`train_reco_261221_cnn_geoe_<option>` with the node-only lattice mod and
expandable allocator segments, from scratch. A further stage,
`train_grappa_inter_enc_d6_gnn_mp5_cnn_geoe_reco_lattice`
(`train_reco_261226_cnn_geoe_enc_d6_gnn_mp5`), combines the depth-6 encoder
with the five message-passing rounds of `gnn_mp5`, the two changes that each
improved on the hybrid. The runs are scored by the charge-scale sensitivity
pipeline below, whose `runs` collection lists them, and on the GENIE samples.

### SBND interaction GrapPA charge-scale sensitivity (`261220`)

`pipelines/sbnd/grappa_inter_charge_scale_261220.yaml` measures how every
exotics interaction GrapPA run responds to the calorimetric detector variation
of `config/infer/sbnd/modifier/charge_scale` (`mod_charge_scale_260813`: a
point-charge response polynomial in ADC and 5.11% multiplicative smearing per
point). Launch it with `--workspace` set to the `full_chain_261120_exotic`
workspace.

1. `cache_validation_charge_scale_*` caches the exotics validation split again
   into `cache/validation_charge_scale.spine-cache`, with the variation ahead of
   the calibration in the deghosting stage
   (`deghosting_261220_exotic_charge_scale`). As in the full chain, the varied
   charge feeds segmentation, Graph-SPICE, the GrapPA shower/track particle
   graphs, their cached features and the CNN encoders' charge input. Source
   list, entry filter, task count, weights and GrapPA shower/track snapshots
   match the nominal validation cache, so both hold the same events in the same
   order; the smearing is drawn once, at cache time.
2. `validate_<run>_exotics` and `validate_<run>_exotics_charge_scale` validate
   every checkpoint on the first half of each cache (logs under
   `<run>/validation/<sample>/`). The two suites pair event by event, so the
   drift of each objective is their difference at each checkpoint.
3. `evaluate_logits_<run>_exotics[_charge_scale]` write raw node and edge logits
   with the cached targets for the best checkpoint on each held-out half, to
   `metrics/grappa_inter_logits/<sample>/<run>.h5`.

The `runs` collection lists every run that reads the `particle_graphs_ancestry`
cache (baseline and dropout family, CNN, node-only and hybrid reco runs, GNN
and CNN capacity runs); truth-input runs build their graphs live and are not affected
by the variation. Each run is scored with its own trainer through two train
mods: `standalone_validation_grappa_inter:261220` removes training, and
`grappa_inter_logits:261220` (or `grappa_inter_orient_logits:261220` for
networks with the orientation head) adds the HDF5 logit writer. The exotic
baseline, trained on `particle_aggregation`, uses the ancestry trainer. Add a
run with one `runs` entry.

### SBND interaction GrapPA GENIE validation (`261205`)

`sbnd/grappa_inter_genie_261205.yaml` validates the exotics interaction GrapPA
runs on two GENIE samples: `genie_full` (BNB full flux with cosmics) and
`genie_kaon` (kaon-exclusive). Launch it in the exotics workspace that holds the
training runs. Each sample is a list of merged LArCV files
(`datasets/v10_14_02/genie-full/files.txt`, `genie-kaon/files.txt`).

Each sample is cached in full, with no space-point filter, so no event-size
selection shapes the GENIE kinematics (the exotics splits drop events with 500k
points or more). Otherwise the stages are those of the exotics splits: the
frozen exotics deghosting, segmentation and Graph-SPICE stages, then `particle_graphs_ancestry` (the six-class particle graphs with
node membership and shapes for the CNN encoder) with the same GrapPA
shower/track snapshots, into `cache/<sample>.spine-cache`. The validation stages then run the
standalone validation of every checkpoint of each training run on the first
half of each cache, the same selection the in-training validation uses.

| Step | Stages |
| --- | --- |
| Cache a sample | `cache_<sample>_{deghosting,segmentation,fragment_graphs,particle_graphs_ancestry}` |
| Validate one run | `validate_<run>_<sample>`, run in `baseline`, `{node,edge,ancestor}_dropout_{p10,p50}` or any `model_runs` entry |

```bash
# Cache both samples (the stages chain through their dependencies)
./spine-prod/submit.py --pipeline spine-prod/pipelines/sbnd/grappa_inter_genie_261205.yaml \
  --workspace $WS --select-stage cache_genie_full_deghosting cache_genie_full_segmentation \
  cache_genie_full_fragment_graphs cache_genie_full_particle_graphs_ancestry

# Validate the baseline and ancestor dropout on both samples
./spine-prod/submit.py --pipeline spine-prod/pipelines/sbnd/grappa_inter_genie_261205.yaml \
  --workspace $WS --select-stage validate_baseline_genie_full validate_baseline_genie_kaon \
  validate_ancestor_dropout_p10_genie_full validate_ancestor_dropout_p10_genie_kaon
```

The `runs` collection holds the baseline network (exotic baseline and dropout
family), scored with the fixed validator and logit writer. The `model_runs`
collection holds every other network of the charge-scale sensitivity pipeline
(CNN, node-only and hybrid encoders, GNN and CNN capacity options). Each gets
`validate_<run>_genie_{full,kaon}` and `evaluate_logits_<run>_genie_{full,kaon}`,
scored with its own trainer and the `standalone_validation_grappa_inter` and
`grappa_inter[_orient]_logits` train mods as in that pipeline, which also writes
their exotics logits. They have no full-chain stages, since the full-chain
export builds the baseline interaction GrapPA.

```bash
./spine-prod/submit.py --pipeline spine-prod/pipelines/sbnd/grappa_inter_genie_261205.yaml \
  --workspace $WS --select-stage \
  evaluate_logits_{cnn_geoe_reco_lattice,gnn_mp5_cnn_geoe_reco_lattice}_genie_{full,kaon}
```

Each checkpoint gets one `inference_log-<iteration>.csv` under
`train/<run>/validation/<sample>/`, one-to-one with the in-training validation
points; `TrainDrawer` reads them with its default validation prefixes. A
validation stage needs its run to have checkpoints when submitted, and a rerun
validates only checkpoints without a complete log, so it can follow a run that
is still training.

Two evaluations score each run's `snapshot-best.ckpt` on the held-out half
`[0.5, 1.0]` of the exotics validation split and of each GENIE sample:

| Evaluation | Stages | Output |
| --- | --- | --- |
| GNN logits on the cached graphs | `evaluate_logits_<run>_<sample>` | `metrics/grappa_inter_logits/<sample>/<run>.h5`: raw node (`node_type_pred`, `node_primary_pred`, `node_orient_pred`) and edge (`edge_pred`) logits with the cached targets and validity masks |
| Standard full chain | `export_full_chain_<run>`, `evaluate_full_chain_<run>_<sample>`, `report_full_chain_<run>_<sample>` | `metrics/full_chain_<sample>/<run>/report/artifacts`: `spine-report` summary and plots |

Here `<sample>` is `exotics`, `genie_full` or `genie_kaon`. The logit files
hold the network output before any softmax or post-processing, for offline
confusion matrices from pooled counts, calibration and ROC curves. The full
chain uses the frozen exotics upstream with the run's interaction GrapPA and
the `full_chain_261120_exotic` evaluation and report configurations.

### Launch SBND on S3DF

Use the standard submit entry point with S3DF-local source lists:

```bash
python3 spine-prod/submit.py \
  --pipeline spine-prod/pipelines/sbnd/full_chain_261029.yaml \
  --workspace runs/smoke \
  --source-list /sdf/data/neutrino/sbnd/simulation/mpvmpr_v02_train/train_file_list.txt \
  --val-source-list /sdf/data/neutrino/sbnd/simulation/mpvmpr_v02_test/test_file_list.txt
```

These flags override `variables.train_source_list` and
`variables.validation_source_list` before collection/stage expansion, updating
filtering, training, caching, evaluation and report provenance consistently.
Each flag accepts one unqualified list path; pipelines must declare the
corresponding variable. Add `--spine-path /path/to/spine` or
`--warm-start /path/to/full_chain.ckpt` as needed. `--dry-run` generates jobs
without submitting. This launches the pipeline's configured training budgets;
`runs/smoke` is only the workspace name, not a shortened training mode.
The supplied lists choose the dataset; these example paths select MPV/MPR v02
rather than the candidate's default Gen-II dataset.
