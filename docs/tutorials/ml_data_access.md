# SHERA ML data access

This tutorial is for collaborators who want to use prepared SHERA ML data with
their own notebooks and models.  The reusable data layer can be used
independently of the dLuxShera optical model, independently of the current
pairwise CNN training code, and independently of the experiment campaign
machinery.

The goal is practical data plumbing: inspect a prepared dataset, read sharded
images efficiently, select samples by science and nuisance identity, form
controlled image differences, optionally sample pairs, and avoid obvious
train/test leakage.

## Install

From the repository root, create an environment and install the package in
editable mode.  The ``notebooks`` extra installs Jupyter support; the ``ml``
extra installs optional PyTorch helpers.

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[notebooks,ml]"
```

If you only need catalog and sharded-array access, PyTorch is not required:

```bash
python -m pip install -e ".[notebooks]"
```

## Prepared data handoff

The Git repository contains code, tests, notebooks, and metadata conventions;
large prepared image datasets are external data products and are not expected
to live in Git.  A collaborator needs access to a complete prepared dataset
directory, then should point ``PREPARED_ROOT`` at that directory itself, not at
its ``shards/`` subdirectory.

At a high level, the prepared root must contain:

```text
prepared_dataset/
  manifest.json
  vector_spaces.json
  index.jsonl
  array_shards_manifest.json
  shards/
```

Validate the handoff before building notebook logic around it:

```python
from pathlib import Path

from dluxshera.ml import load_sample_catalog

prepared_root = Path("/path/to/prepared_dataset")
catalog = load_sample_catalog(prepared_root)
catalog.summary()
```

## Core concepts

A **prepared dataset** is a directory optimized for ML access.  It contains
small metadata files plus sharded ``.npy`` image arrays:

```text
prepared_dataset/
  manifest.json
  vector_spaces.json
  index.jsonl
  array_shards_manifest.json
  shards/
    shard_00000.npy
    shard_00001.npy
```

A **sample** is one rendered image and its metadata row.  Each sample has a
stable ``sample_id``, a catalog row index for metadata arrays, and an
``array_index`` for image access.

A **science state/group** identifies the physical perturbation state.  All
nuisance realizations of the same physical state share the same science group.

A **nuisance state/group** identifies a registration/rendering nuisance
realization.  Different science states can be evaluated under the same nuisance
group.

Keeping science and nuisance identities separate is what lets you ask questions
such as "all nuisance realizations of this one science state" or "several
science states under the same nuisance realization."

A **pair** is an ordered comparison between two samples, A and B.  Pair utilities
are optional; direct catalog and image access is enough for many notebooks.

## Load a prepared catalog

```python
from pathlib import Path

from dluxshera.ml import load_sample_catalog

prepared_root = Path("/path/to/prepared_dataset")
catalog = load_sample_catalog(prepared_root)
```

The catalog is the high-level entry point for metadata and sample selection.  It
does not load the image shards into memory.

## Inspect the dataset

```python
catalog.summary()
```

Useful fields include:

```python
catalog.sample_count
catalog.sample_shape
catalog.science_dim
catalog.nuisance_dim
catalog.science_group_count
catalog.nuisance_group_count
catalog.parameter_labels
catalog.nuisance_labels
```

Inspect one sample:

```python
row = 0
catalog.sample_metadata(row)
```

The metadata record includes ``catalog_index`` for catalog arrays and
``array_index`` for sharded image reads.

## Read images efficiently

Use the catalog to open an ``ArrayShardReader``.  Shards are memory mapped and
cached lazily, so this does not load the full dataset into RAM.

```python
row = 0
array_index = int(catalog.array_indices[row])

with catalog.image_reader(cache_size=4) as reader:
    image = reader[array_index]
```

``reader[index]`` and ``reader.get(index)`` return independent array copies by
default.  ``reader.get(index, copy=False)`` returns a short-lived view into the
cached memory map; only use that when you know the view will not outlive cache
eviction or ``reader.close()``.

## Select controlled subsets

All nuisance realizations for one science state:

```python
science_id = catalog.science_groups[0]
rows = catalog.indices_for_groups(science_groups=[science_id])

for row in rows[:5]:
    print(catalog.sample_metadata(int(row)))
```

Multiple science states under one fixed nuisance realization:

```python
nuisance_id = catalog.nuisance_groups[0]
rows = catalog.indices_for_groups(nuisance_groups=[nuisance_id])

for row in rows[:5]:
    print(
        catalog.sample_ids[row],
        catalog.science_group_ids[row],
        catalog.nuisance_group_ids[row],
    )
```

Retrieve the corresponding images:

```python
array_indices = catalog.array_indices_for_groups(
    science_groups=[science_id],
    nuisance_groups=[nuisance_id],
)

with catalog.image_reader() as reader:
    images = [reader[int(array_index)] for array_index in array_indices[:4]]
```

## Build a difference image

For a fixed nuisance realization, choose two different science states:

```python
nuisance_id = catalog.nuisance_groups[0]
rows = catalog.indices_for_groups(nuisance_groups=[nuisance_id])

row_a = int(rows[0])
row_b = next(
    int(row)
    for row in rows[1:]
    if catalog.science_group_ids[row] != catalog.science_group_ids[row_a]
)

with catalog.image_reader() as reader:
    image_a = reader[int(catalog.array_indices[row_a])]
    image_b = reader[int(catalog.array_indices[row_b])]

difference = image_b - image_a
target_delta_z = catalog.fisher_scaled_deltas[row_b] - catalog.fisher_scaled_deltas[row_a]
```

This example does not prescribe a classifier or regression model.  It only shows
how to obtain a controlled image comparison and the corresponding science-vector
difference.

## Controlled pair sampling

``PairSampler`` draws ordered comparisons without constructing an O(N^2) table
of every possible pair.

```python
import numpy as np

from dluxshera.ml import PairPolicy, PairSampler, generate_split_registry

pair_demo_registry = generate_split_registry(
    catalog,
    seed=11,
    science_fractions={"train": 1.0},
    nuisance_fractions={"train": 1.0},
)
policy = PairPolicy(
    family_weights={"same_nuisance_different_science": 1.0},
    min_fisher_distance=0.0,
)
sampler = PairSampler(catalog, pair_demo_registry, policy)

record = sampler.sample_pair(np.random.default_rng(0))

with catalog.image_reader() as reader:
    image_a = reader[record.sample_a_index]
    image_b = reader[record.sample_b_index]

difference = image_b - image_a
```

Supported pair families include:

- ``same_nuisance_different_science``: same nuisance group, different science
  groups.
- ``different_nuisance_same_science``: same science group, different nuisance
  groups.  ``same_science_different_nuisance`` is accepted as an alias.
- ``different_science_different_nuisance``: both science and nuisance groups
  differ.
- ``identity``: a sample compared to itself, only when explicitly enabled.

Legacy aliases ``A``, ``B``, ``C``, and ``I`` map to those families.

Pair records use ordered target semantics: ``target_delta_z = z_B - z_A``.  For
same-science nuisance comparisons, the science target is zero and
``nuisance_delta`` records the nuisance-vector difference.

### Use every nuisance realization

Pair sampling normally restricts both axes to a split.  To use the full
nuisance-state dataset instead of one partition, pass ``"all"`` (``"any"`` and
``"*"`` are equivalent) as the nuisance split.  Science splitting still applies,
so this keeps science leakage control while exposing every nuisance realization:

```python
record = sampler.sample_pair(
    np.random.default_rng(0),
    science_split="train",
    nuisance_split="all",
)

rows = sampler.eligible_indices("train", "all")
```

Use this when a model should see the whole nuisance bank; it avoids having to
place every nuisance group in the ``"train"`` partition.  Keep an explicit
nuisance split instead whenever you need to measure generalization to unseen
nuisance realizations.

## Reproducible splits

``SplitRegistry`` separates science-state splits from nuisance-state splits.
This matters because each axis controls a different leakage question.

```python
from dluxshera.ml import generate_split_registry

split_registry = generate_split_registry(
    catalog,
    seed=11,
    science_fractions={"train": 0.8, "validation": 0.1, "test": 0.1},
    nuisance_fractions={"train": 0.8, "validation": 0.1, "test": 0.1},
    require_nonempty_nuisance_partitions=catalog.nuisance_group_count >= 3,
)

train_science = split_registry.science_groups("train")
validation_science = split_registry.science_groups("validation")
train_nuisance = split_registry.nuisance_groups("train")
```

For held-out science states under seen nuisance realizations, ask the sampler
for ``science_split="validation"`` and ``nuisance_split="train"``.  For a
stricter held-out-science and held-out-nuisance evaluation, use
``science_split="validation"`` and ``nuisance_split="validation"``.

If a prepared dataset contains only one or two nuisance realizations, nonempty
validation and test nuisance splits are impossible.  Sample with
``nuisance_split="all"`` so nuisance partitioning is bypassed, or set
``require_nonempty_nuisance_partitions=False`` for split inspection until a full
nuisance bank is available.

Persist split registries when results need to be reproduced:

```python
from dluxshera.ml import load_split_registry, write_split_registry

write_split_registry(Path("split_registry.json"), split_registry)
split_registry = load_split_registry(Path("split_registry.json"), catalog=catalog)
```

## Photon noise

``apply_photon_noise`` adds exact Poisson (photon) noise to any NumPy array of
expected counts.  It works directly on your own arrays; it does not need a
catalog, a pair sampler, PyTorch, or any of our training code.

```python
from dluxshera.ml import apply_photon_noise

noisy = apply_photon_noise(image, seed=42)
```

### Units and assumptions

- Stored images are **expected detected electron counts** per pixel, using the
  unity ``1 DN = 1 electron`` convention.  Total detected photons, exposure
  time, collecting area, throughput and quantum efficiency are already folded
  into the pixel values (``source.log_flux_total`` is
  ``log10(detected photons)`` over the modeled exposure).  So you do not
  supply exposure time or QE again for nominal photon noise.
- The output is one independent Poisson realization in the same count units,
  as ``float32`` with the input shape.  Zero stays exactly zero.
- Check on the local V3 nominal dataset (400 strided samples): image sums are
  0.66 to 0.87 of ``10**log_flux_total``, and ``log10(sum)`` rises with
  ``log_flux_total`` with slope 1.001.  The shortfall is consistent with the
  finite 160x160 detector field of view and PSF light falling outside it, but
  we did not independently establish that this is the complete explanation.
  No negative or nonfinite pixels were found (range 1.0 to 1.2e4).  This is a
  consistency check, not an absolute photometric calibration.
- Photon noise only: no Gaussian bright-image approximation, read noise, dark
  current or gain.  For detector effects use ``NoiseConfig`` with
  ``apply_pair_noise``, which is a separate, more general configuration.

### Apply noise before normalization and differencing

Poisson noise depends on the absolute count level, so apply it to the original
count-space images and only then normalize and difference:

```python
noisy_b = apply_photon_noise(image_b, seed=1)       # observation noisy (scale: your constant)
difference = noisy_b / scale - image_a / scale      # your own preprocessing
```

Signed difference images are not valid Poisson means.  Nonnegative normalized
intensities are mathematically valid Poisson means, but they generally
correspond to the wrong physical photon budget (values near 0 to 1 are treated
as about one photon) unless you first restore the count scale; see the
normalized example below.  Negative values raise an error by default
(``negative_policy="clip"`` clips them to zero, but that is rarely
scientifically meaningful for a difference image).  Nothing here detects or
rescales normalized input automatically.

### Examples

The snippets below share this setup.  ``image_a`` and ``image_b`` are 2-D
count-space arrays (for example read from ``catalog.image_reader()`` as above),
``batch`` stacks them along a new first axis, and ``scale`` and ``count_scale``
are your own normalization constants.

```python
import numpy as np
from dluxshera.ml import apply_photon_noise

rng = np.random.default_rng(2024)          # caller-owned generator
image = image_b
batch = np.stack([image_a, image_b])        # shape (N, H, W)
scale = count_scale = float(image_b.max())  # example normalization constant
normalized = image_b / count_scale
```

Keep a synthetic reference noiseless, noise only the observation:

```python
rng = np.random.default_rng(2024)
noisy_obs = apply_photon_noise(image_b, rng=rng)
difference = noisy_obs - image_a
```

Independent noise on both images (one generator, successive calls):

```python
noisy_a = apply_photon_noise(image_a, rng=rng)
noisy_b = apply_photon_noise(image_b, rng=rng)
```

A batch with shape ``(N, H, W)``; every element gets an independent draw:

```python
noisy_batch = apply_photon_noise(batch, rng=rng)
```

Vary the photon budget by scaling the input explicitly:

```python
noisy_10x = apply_photon_noise(image * 10.0, rng=rng)   # 10x more photons
noisy_01x = apply_photon_noise(image * 0.1, rng=rng)    # 10x fewer photons
```

This models a different detected-photon budget only if everything else is
unchanged.  It is not a full exposure-time change if other effects depend on
exposure (dark current, read-noise averaging, pointing or wavefront drift).

If you only have normalized images but know the count scale ``count_scale``
that was divided out (for example a global max), restore it first:

```python
noisy = apply_photon_noise(normalized * count_scale, rng=rng) / count_scale
```

This differs physically from ``apply_photon_noise(normalized, ...)``, which
would treat values near 0 to 1 as counts and produce mostly 0 or 1.  Per-image
normalization discards the count scale, and then you must supply a count
budget yourself.

Process a large dataset lazily, one image at a time:

```python
rng = np.random.default_rng(7)
with catalog.image_reader(cache_size=4) as reader:
    for row in rows:
        clean = reader[int(catalog.array_indices[row])]
        noisy = apply_photon_noise(clean, rng=rng)
        ...  # normalize, difference, and feed your classifier
```

### Reproducibility

- ``seed=`` and ``rng=`` are mutually exclusive.  Pass a caller-owned
  ``numpy.random.Generator`` for repeated sampling, since a fixed ``seed``
  applied to many images gives each the same noise pattern if the expected
  counts match.
- Results depend on the NumPy version and on the order of calls that share a
  generator.  Record both with your results.  Values are not bitwise
  comparable to our JAX reference noise stream, although the distribution is
  the same.

### Performance and large datasets

Lazy access keeps memory bounded, but it does not remove storage I/O or the
cost of drawing a Poisson sample for every pixel.  Both are paid again every
epoch if you add fresh noise during training.  Whether either matters depends
on your image size, storage, classifier speed and worker setup, so measure
before assuming a bottleneck.

**Prefer the standalone NumPy interface for CPU-side preprocessing.**
``apply_photon_noise`` draws with NumPy only.  Our JAX-based noise path adds
per-call dispatch and compilation, and in our own training experiments the
NumPy sampler was the faster way to produce the same noise distribution.
Importing ``dluxshera`` still initializes JAX (through dLux), so this removes
JAX from the sampling step but not from the import, and it does not guarantee
any particular end-to-end speedup.

**Process bounded batches.**  Read a manageable chunk, add noise, hand it to
your pipeline, and discard it.  A stacked call such as
``apply_photon_noise(batch, rng=rng)`` reduces Python overhead, but the
sampling cost is still per pixel, so it is not a large saving by itself.  Pick
a chunk size that fits comfortably in memory and measure it.

```python
import numpy as np
from dluxshera.ml import apply_photon_noise

rng = np.random.default_rng(7)
chunk = 32
with catalog.image_reader(cache_size=4) as reader:
    for start in range(0, len(rows), chunk):
        batch_rows = rows[start:start + chunk]
        clean = np.stack([reader[int(catalog.array_indices[int(r)])] for r in batch_rows])
        noisy = apply_photon_noise(clean, rng=rng)
        ...  # normalize, difference, feed your classifier
```

**Benchmark before a full run.**  Time reading and sampling separately, then
together, on a few dozen representative samples.  This is a preprocessing
benchmark, not a training benchmark: it excludes your model, GPU transfer and
loader overhead.

```python
import time
import numpy as np
from dluxshera.ml import apply_photon_noise

rng = np.random.default_rng(0)
sample = np.random.default_rng(1).choice(catalog.sample_count, size=64, replace=False)
indices = [int(catalog.array_indices[int(r)]) for r in sample]

with catalog.image_reader(cache_size=4) as reader:
    t0 = time.perf_counter()
    clean = [reader[i] for i in indices]
    t_read = time.perf_counter() - t0                       # storage I/O + copy

t0 = time.perf_counter()
noisy = [apply_photon_noise(img, rng=rng) for img in clean]
t_noise = time.perf_counter() - t0                          # sampling, data in memory

with catalog.image_reader(cache_size=4) as reader:
    t0 = time.perf_counter()
    for i in indices:
        apply_photon_noise(reader[i], rng=rng)
    t_both = time.perf_counter() - t0                       # combined

n = len(indices)
print(f"read {n/t_read:.0f}, noise {n/t_noise:.0f}, combined {n/t_both:.0f} images/s")
```

For scale, on one Apple M5 Max laptop with warm file caches, 160x160 ``float32``
images from the V3 nominal dataset gave roughly 1,400 images/s reading, 1,000
images/s sampling and 400 images/s combined for random samples.  Treat these as
an order-of-magnitude illustration for one machine, not a prediction: networked
or cold storage can be much slower, and a repeated first run can be dominated
by file-cache warming.

Measure I/O separately from sampling when diagnosing slow preprocessing.
Reads are memory-mapped one shard at a time with a small least-recently-used
cache (``cache_size``).  Random sample order over many shards defeats that
cache, so on slow or network-mounted storage consider reading samples sorted by
``array_index`` within a chunk, or a larger ``cache_size`` if memory permits.
We have not characterized these effects on your storage.

**Dynamic versus precomputed noise.**

| Approach | Compute | Storage | Reproducibility | Noise diversity |
|---|---|---|---|---|
| Dynamic: new noise every epoch | Sampling every epoch | None extra | Needs a recorded seed scheme | Highest |
| One fixed noisy dataset | Once | One extra copy | Exact once saved | One realization per sample |
| A small pool of K realizations per sample | Once, K times | K extra copies | Exact once saved | Limited to K |

Start with dynamic NumPy augmentation for noise-aware training, and consider
precomputation only if sampling is a measured bottleneck.  For evaluation-only
experiments, a fixed noisy realization is usually sufficient and gives every
model you compare identical inputs.  Save it with the seed and software
versions.  (In our own training experiments we kept a frozen noisy validation
set for model selection while training on fresh noise.)

**Multiple data-loader workers.**
- Benchmark worker counts.  In our local tests with JAX-backed noise, going from
  4 to 8 workers did not help, and more workers is not automatically faster.
- Do not give each worker a copy of the dataset.  Pass the catalog and indices,
  and open the image reader inside the worker.  A memory-mapped shard pickles
  by value, so sending an open reader to ``spawn`` or ``forkserver`` workers
  copies shard data.
- Never share one generator across processes: forked workers start with
  identical copies of its state and would produce the same noise.  Derive an
  independent stream per item, so results do not depend on worker count or
  batch order:

```python
def item_rng(base_seed, epoch, item_index):
    return np.random.default_rng([base_seed, epoch, item_index])

noisy = apply_photon_noise(clean, rng=item_rng(base_seed=7, epoch=3, item_index=row))
```

  Use ``torch.utils.data.get_worker_info()`` plus your own seed scheme if you
  prefer per-worker generators, and note that results then depend on how items
  are assigned to workers.
- With ``torch`` workers, the ``spawn`` and ``forkserver`` start methods are
  safer than ``fork`` for processes that have already imported JAX; JAX may
  deadlock in a forked child.  Our own multi-worker deadlock appeared only at
  production image sizes, not in tiny test images, so test workers at your real
  resolution.  If you choose ``forkserver``, do not preload ``__main__`` if it
  imports ``dluxshera`` at module level.
- Record the base seed, epoch scheme, sampling convention, worker count and
  NumPy version with your results.

**Where this guidance comes from.**  These points come from our own photon-noise
training experiments (S12).  We measured sampling, loading and worker behavior
on fixtures and on local data, and found that a per-pixel JAX sampler plus data
loading was far slower than we needed.  Many of those costs were specific to
our JAX-based path and our pair-sampling infrastructure and may not appear in
your pipeline.  Small-fixture speedups we measured do not carry over to full
training throughput; do not extrapolate them.  In a full run, GPU starvation by
CPU preprocessing is the thing to watch: if GPU utilization is low while CPU is
busy, preprocessing is the bottleneck.

## Optional PyTorch integration

The tutorial above does not require PyTorch.  If you want the repository to feed
pairs directly into a PyTorch training workflow, use:

```python
from dluxshera.ml.torch_data import DynamicPairDataset, PairManifestDataset
```

``DynamicPairDataset`` samples deterministic training pairs from a
``PairSampler``.  ``PairManifestDataset`` replays frozen validation/test pairs
from a pair manifest.

## Where to go deeper

- Prepared dataset infrastructure:
  [docs/dev/ml_prepared_dataset_wave1.md](../dev/ml_prepared_dataset_wave1.md)
- V3 training dataset workflow:
  [docs/dev/ml_training_dataset_v3.md](../dev/ml_training_dataset_v3.md)
- ML inverse-model design notes:
  [docs/dev/shera_ml_inverse_model_design.md](../dev/shera_ml_inverse_model_design.md)
- Current dated ML program status:
  [docs/dev/notes/ml_program_status_20260908.md](../dev/notes/ml_program_status_20260908.md)
