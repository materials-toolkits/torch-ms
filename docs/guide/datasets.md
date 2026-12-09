# Loading datasets

Every dataset is published on Hugging Face in the same HDF5 format and is used by its name. The
file is downloaded on the first call and cached by `huggingface_hub`.

From a name to the batches of a training, in the order of this page:

```{.python notest}
from torchms.data import Filter, LoaderSet, Source, auto_loader
from torchms.data.loader import Keep, Output, Part, Split, Unique
from torchms.graph.transforms import AddRadiusGraph

# 1. a pipeline of selections: without the failed calculations, one structure per group of
#    duplicates, then split at random
pipeline = Keep(
    Unique(
        Split(
            Part(Output("train"), 0.8),
            Part(Output("val"), 0.1),
            Part(Output("test"), 0.1),
            seed=0,
        )
    ),
    Filter(maximum={"total_energy": 0.0}),
)

# 2. the dataset by its name, with its pipeline: selected on the first call, then read from a
#    file of the cache
source = Source("lematerial", pipeline)

# 3. a loader per set: its parts, "<source>/<output>", its batch size, its graphs
train, val = auto_loader(
    source,
    [
        LoaderSet(128, parts=["lematerial/train"], transform=AddRadiusGraph(5.0), shuffle=True),
        LoaderSet(512, parts=["lematerial/val"], transform=AddRadiusGraph(5.0)),
    ],
)

for epoch in range(10):
    for structures in train:              # 128 crystals with their graph, on the GPU
        structures.graph.edge_index
        ...
```

A name is all a dataset needs: `auto_loader` gives its batches, a pipeline selects from it.

| Want | With | Section |
|---|---|---|
| Choose a dataset | its name, `"mp-20"` | [Names](#names) |
| The batches of a dataset | `auto_loader("mp-20", LoaderSet(128))` | [Training: `auto_loader`](#training-auto_loader) |
| Some structures, a training, a validation and a test set | a pipeline: `Keep`, `Split`, then `.select("mp-20")` | [Selecting structures: pipelines](#selecting-structures-pipelines) |
| The files a dataset was published in | `StandardSplit`, `Unique(child)`, `CoreMofVariant(child, variant)` | [Published files](#published-files) |
| Several datasets, train, val and test sets | a list of `Source`, a list of `LoaderSet` | [Several datasets and sets](#several-datasets-and-sets) |
| To look at a dataset, or to configure it yourself | `load_dataset` | [`load_dataset`](#load_dataset-looking-at-a-dataset-configuring-it-yourself) |

## Names

Each dataset is one file, `all.hdf5` in its repository, and its name gives every one of its
structures: `auto_loader("mp-20", LoaderSet(128))`, `pipeline.select("mp-20")`.

| Name | Kind | Structures | Published files, given back by | Page |
|---|---|---|---|---|
| `perov-5` | inorganic materials | 18,928 | `train`, `val`, `test`: `StandardSplit` | [Perov-5](../datasets/perov-5.md) |
| `carbon-24` | inorganic materials | 10,153 | `train`, `val`, `test`: `StandardSplit` | [Carbon-24](../datasets/carbon-24.md) |
| `mp-20` | inorganic materials | 45,229 | `train`, `val`, `test`: `StandardSplit` | [MP-20](../datasets/mp-20.md) |
| `mpts-52` | inorganic materials | 40,476 | `train`, `val`, `test`: `StandardSplit` | [MPTS-52](../datasets/mpts-52.md) |
| `alex-mp-20` | inorganic materials | 675,204 | `train`, `val`: `StandardSplit` | [Alex-MP-20](../datasets/alex-mp-20.md) |
| `materials-project` | inorganic materials | 271,325 | | [Materials Project](../datasets/materials-project.md) |
| `oqmd` | inorganic materials | 1,407,269 | `unique` (1,259,553): `Unique(child)` | [OQMD](../datasets/oqmd.md) |
| `lematerial` | inorganic materials | 5,335,299 | `unique` (4,927,038): `Unique(child)` | [LeMat-Bulk](../datasets/lematerial.md) |
| `qmof` | MOFs | 20,372 | | [QMOF](../datasets/qmof.md) |
| `core-mof` | MOFs | 19,081 | `asr`, `fsr`: `CoreMofVariant(child, variant)` | [CoRE MOF 2019](../datasets/core-mof.md) |
| `core-mof-2024` | MOFs | 4,488 | `asr`, `fsr`, `ion`, `ncr`: `CoreMofVariant(child, variant)` | [CoRE MOF 2024](../datasets/core-mof-2024.md) |
| `qm9` | molecules | 133,885 | | [QM9](../datasets/qm9.md) |
| `zinc250k` | molecules | 249,427 | | [ZINC250k](../datasets/zinc250k.md) |

- Names are not case sensitive and `_` is accepted for `-`. An unknown name raises a `KeyError`
  listing the valid ones.
- What a dataset was published in, several files, is a property of its structures, and a
  pipeline gives each file back: see [Published files](#published-files). The name of such a
  file, `"mp-20/train"`, raises a `KeyError` which writes the pipeline.
- **`core-mof` holds the same MOFs several times**, once per variant: keep one with
  `CoreMofVariant(child, variant)` before training on it.
- ZINC20 in 3D and the MOFs of the Cambridge Structural Database are not published: see
  [Datasets to build yourself](../datasets/local.md).

```python
from torchms.data import available_datasets, dataset_url

available_datasets()[:3]         # ['alex-mp-20', 'carbon-24', 'core-mof']
dataset_url("oqmd")
# 'https://huggingface.co/datasets/materials-toolkits/oqmd/resolve/main/all.hdf5'
```

## Training: `auto_loader`

`auto_loader` gives the batches of a training. It looks at the CPU cores, the RAM and the GPU
of the machine and loads the dataset the fastest way it can:

```{.python notest}
from torchms.data import LoaderSet, auto_loader
from torchms.data.augmentation import LatticeRotation
from torchms.graph.transforms import AddRadiusGraph

loader = auto_loader(
    "mp-20",
    LoaderSet(
        128,
        transform=AddRadiusGraph(5.0),   # optional: graphs, see the Graphs page
        augment=LatticeRotation(),       # optional: augmentations, before the graphs
        shuffle=True,
    ),
    device="cuda",                       # optional: the GPU by default if there is one
)

for epoch in range(10):
    for structures in loader:        # 128 crystals, already on the GPU
        structures.graph.edge_index  # with their graph, built on the GPU
        ...
```

The batches are [`Structures`](structures.md), already on the device, with their graphs if a
`transform` is given: there is nothing to move and nothing to build in the training loop. The
loader is iterated once per epoch and has a length. Setting it up takes about a second.

### What it loads

`auto_loader(sources, sets, device=None, probe=True)` takes what to load, then the loaders to
make. The sources are the name of a dataset or the path of an HDF5 file, a `Source`, a dataset
with its pipeline, or a list of them:

```{.python notest}
auto_loader("mp-20", LoaderSet(128))                     # every structure of a dataset
auto_loader("my_structures.hdf5", LoaderSet(128))        # a local file, the source "my_structures"
auto_loader(Source("mp-20", split), [LoaderSet(128, parts=["mp-20/train"]), ...])  # its parts
auto_loader([Source("mp-20", split), Source("qm9", clean)], {"train": ..., ...})   # several
```

The loaders come back in the shape of `sets`: one loader for a `LoaderSet`, a list in its
order for a list, a dict by name for a dict.

A `LoaderSet` holds what a loader is:

| Field | |
|---|---|
| `batch_size` | structures per batch |
| `parts` | the parts it takes, `"<source>/<output>"`, one after the other: see [Several datasets and sets](#several-datasets-and-sets). Without it, every source, which then have no pipeline |
| `ratio` | the parts in fixed shares in every batch, see [below](#a-fixed-share-of-each-part-in-every-batch) |
| `transform` | [graph transforms](graphs.md#graphs-as-transforms), chained with `Compose` |
| `augment` | [augmentations](augmentation.md), applied before the graphs |
| `shuffle`, `drop_last`, `generator` | as for a `DataLoader` |
| `epoch` | when an epoch of a `ratio` ends |
| `config` | a configuration of the loader instead of the one detected, see [What it chooses](#what-it-chooses) |

`device` is the device of the batches, the GPU by default if there is one. A revision of a
published dataset is given to its source, `Source("mp-20", revision="<commit>")`.

`auto_loader` does not drop structures: what is kept is chosen by a pipeline, see
[Selecting structures](#selecting-structures-pipelines).

### What it chooses

`print(loader.config)` says what was chosen and why:

```text
dataset on the GPU, 0 workers
graphs built by batches of 512 on the device
- dataset on the GPU: 9 MB is at most 20% of the 7.1 GB free on it
- no worker: the batches are taken from memory
- graphs built on the GPU by batches of 512, split in batches of 128: the smallest within
  10 % of the fastest measured
```

Structures per second arriving on the GPU in batches of 128 with their graphs, on 300,000
structures of LeMat-Bulk, on a desktop with an RTX 4060 and on a node with an H100:

| | RTX 4060 | H100 |
|---|---:|---:|
| `auto_loader`, radius graph | 338,893 | 882,202 |
| `auto_loader`, full chain | 179,125 | 387,454 |

The radius graph is `AddRadiusGraph(5)`; the full chain adds triplets and quadruplets with
their geometry.

How it chooses, how to change one of its choices, and the pieces to build a loader by hand
(`DataLoader`, `OnDevice`, `InMemoryDataset`) are in the design note
[Loader and graph construction](../design/loader.md).

## Selecting structures: pipelines

A pipeline of selections (`torchms.data.loader`) says which structures of a dataset are
used, and how they are split. It is made of nodes, each one given a selection of structures
and giving a part of it to each of its children; an `Output` names the selection given to it.
`select` takes the name of a dataset, a file or a dataset, and gives the selections by name:

```{.python notest}
from torchms.data import Filter
from torchms.data.loader import Keep, Output, Part, Split

pipeline = Keep(
    Split(
        Part(Output("train"), 0.8),
        Part(Output("val"), 0.1),
        Part(Output("test"), 0.1),
        seed=0,
    ),
    Filter(equal={"uncharacterized": 0}),
)
selections = pipeline.select("qm9")

selections["test"]                     # the indices of the test set in qm9
```

`auto_loader` takes the pipeline, `Source("qm9", pipeline)`, and gives the batches of its
parts, `"qm9/train"` (see [Several datasets and sets](#several-datasets-and-sets)). To look at
a part, cut the dataset by its indices:

```{.python notest}
dataset = load_dataset("qm9")
train = dataset.subset(pipeline.select(dataset)["train"])
```

| Node | Gives its children |
|---|---|
| `Keep(child, condition)` | one child: the structures which pass the condition |
| `Split(Part(child, fraction), ..., seed=0)` | a random part of the selection to each child, of its fraction |
| `StandardSplit(train, val, test)` | the published split of a benchmark, see [Published files](#published-files) |
| `Unique(child)`, `CoreMofVariant(child, variant)` | one child: the structures without their duplicates, of a variant of CoRE MOF, see [Published files](#published-files) |
| `ByProperty(name, Case(child, value), ...)` | each structure to the child of the value of one of its properties |
| `Branch(child, ...)` | the whole selection to every child: to name a selection and cut it again |
| `Output(name)` | no child: names the selection |

A node takes its children first, then its settings. A child which has a setting of its own,
its share of a `Split` or its value of a `ByProperty`, is given with it, in a `Part` or a
`Case`.

The selections are computed once and kept in a file, see
[Keeping the selections](#keeping-the-selections).

### Keeping structures: `Keep` and conditions

`Keep` keeps the structures which pass a condition. A condition is called on a batch of
structures and gives the mask of the ones kept: `Filter` of `torchms.data`, or one of your
own.

```{.python notest}
from torchms.data import Filter
from torchms.data.loader import Keep, Output

small = Keep(Output("small"), Filter(max_atoms=500, equal={"disorder": 0}))
small.select("core-mof")["small"]
```

A `Filter` keeps the structures which pass its settings:

| Setting | Keeps the structures |
|---|---|
| `min_atoms`, `max_atoms` | with a number of atoms in the range |
| `elements` | made only of these atomic numbers |
| `exclude_elements` | without these atomic numbers |
| `periodic` | `True`: crystals only, `False`: molecules only |
| `max_energy_above_hull` | not above this energy above the hull, in eV/atom |
| `minimum`, `maximum` | `{"band_gap": 0.5}`: a label or a named property above, below a value |
| `equal` | `{"disorder": 0}`: a label or a named property equal to a value |
| `known` | `("total_energy",)`: with a value for these labels or properties |

- A structure is kept if it passes **every** setting given.
- A name is one of the four labels (`total_energy`, `formation_energy_per_atom`,
  `energy_above_hull`, `band_gap`) or a named property of the dataset, listed on its page. An
  unknown name raises a `KeyError`.
- A structure without value for a label (`NaN`) does not pass a condition on it.

The filter to start from for each dataset is in
[Recommended filters](../datasets/index.md#recommended-filters).

For a condition a `Filter` cannot express, write a frozen dataclass called on the structures:

```{.python notest}
from dataclasses import dataclass

import torch

from torchms.data import Structures


@dataclass(frozen=True)
class SmallCell:
    volume: float = 100.0

    def __call__(self, structures: Structures) -> torch.Tensor:
        return structures.lattice.det().abs() < self.volume


pipeline = Keep(Output("small"), SmallCell())
```

A dataclass and not a function: its class and its settings are what the pipeline is, they
name the file of its selections and are written with it. `Keep` refuses a `lambda`. Its code is
tracked like the one of the nodes: when it changes, the selections are computed again.

### Splitting: `Split`

`Split` cuts its selection at random in parts of the fractions given, one child per part:

```{.python notest}
split = Split(
    Part(Output("train"), 0.8),
    Part(Output("val"), 0.1),
    Part(Output("test"), 0.1),
    seed=0,
)
```

- Every structure is in one part and only one.
- The same seed gives the same split, with the same version of PyTorch.
- After a `Keep`, it splits the structures kept: the indices are always positions in the
  dataset given to `select`.
- The split of a benchmark, the training, validation and test sets of mp-20 for instance, is
  given by `StandardSplit`: see [Published files](#published-files).
- Each part is a dataset, `selections.subset(name)`, named after its selection. To train,
  give the pipeline to `auto_loader` instead, `Source("qm9", pipeline)`, and the parts to its
  sets, `"qm9/train"`: see [Several datasets and sets](#several-datasets-and-sets).

### Keeping the selections

`select` keeps the selections in a JSON file: the indices of each one, the pipeline which made
them and the version of its code, its conditions included. The next call reads them from the
file, without reading the dataset; they are computed again when the code changed.

The file is chosen from the source given to `select`, and named after the pipeline: the digest
in its name is a hash of the pipeline, another pipeline (another seed, another filter) has its
own file.

| Source | File of its selections |
|---|---|
| a name, `"mp-20"` | `selections/<org>--<name>/<commit>/…` in the cache of torchms |
| a file, `"mp-20.hdf5"` | `mp-20.selections.<digest>.json`, next to the file |
| some rows of a file: a part, a subset | `mp-20.rows-<hash>.selections.<digest>.json`, next to the file |
| a file in a directory which cannot be written | `selections/local/<hash of its path>/…` in the cache of torchms |
| a dataset held in memory | none: computed at each call |

- The cache of torchms is `$TORCHMS_CACHE`, `~/.cache/torchms` by default. A dataset of
  Hugging Face has a directory per revision, and cleaning the cache of Hugging Face does not
  remove its selections.
- `cache="file.json"` keeps them in the file given, `cache=False` keeps nothing.
- The file records the number of structures of the dataset: `select` raises an error for a
  dataset of another size, or for a file made by another pipeline.
- The file read alone, `Selections.load(file)`, gives the same indices,
  `dataset.subset(selections["train"])` the part.

### Pipelines in YAML

`pipeline.save("pipeline.yaml")` writes a pipeline, `Node.load("pipeline.yaml")` reads it back.
A node is the import path of its class with its settings then its children, as its
constructor takes them (`child`, `nodes`, `parts` or `cases`), a condition the import path of
its class with the settings which differ from their defaults, an output its name:

```yaml
torchms.data.loader.node.Keep:
  condition:
    torchms.data.filters.Filter:
      maximum: {total_energy: 0.0}
  child:
    torchms.data.loader.property.Unique:
      child:
        torchms.data.loader.split.Split:
          seed: 0
          parts:
            - {node: train, fraction: 0.8}
            - {node: val, fraction: 0.1}
            - {node: test, fraction: 0.1}
```

Loading a pipeline imports the modules it names: load trusted files only.

A `Source` takes the path of the file in place of the pipeline. Here a file of your own,
`my_structures.hdf5`, with the pipeline `pipeline.yaml`:

```yaml
torchms.data.loader.node.Keep:
  condition:
    torchms.data.filters.Filter:
      max_atoms: 64
  child:
    torchms.data.loader.split.Split:
      seed: 0
      parts:
        - {node: train, fraction: 0.8}
        - {node: val, fraction: 0.1}
        - {node: test, fraction: 0.1}
```

```{.python notest}
from torchms.data import LoaderSet, Source, auto_loader
from torchms.graph.transforms import AddRadiusGraph

train, val = auto_loader(
    Source("my_structures.hdf5", "pipeline.yaml"),
    [
        LoaderSet(128, parts=["my_structures/train"], transform=AddRadiusGraph(5.0), shuffle=True),
        LoaderSet(512, parts=["my_structures/val"], transform=AddRadiusGraph(5.0)),
    ],
)
```

The parts are named after the stem of the file, `my_structures`, or after the name given,
`Source("my_structures.hdf5", "pipeline.yaml", name="data")`. The selections are kept next to
the file, in `my_structures.selections.<digest>.json`: a changed pipeline has another digest,
and its selections are computed again. The script
[`examples/pipeline/from_file.py`](https://github.com/materials-toolkits/torch-ms/blob/main/examples/pipeline/from_file.py)
runs this example, on your file or on example structures.

## Published files

Every dataset is one file. What its source published as several files is a property of its
structures, and a pipeline gives each file back:

| Datasets | Property | Values | Node |
|---|---|---|---|
| `perov-5`, `carbon-24`, `mp-20`, `mpts-52` | `split` | 0 `train`, 1 `val`, 2 `test` | `StandardSplit` |
| `alex-mp-20` | `split` | 0 `train`, 1 `val` | `StandardSplit` |
| `oqmd`, `lematerial` | `unique` | 1 for the structure kept among its duplicates, 0 for the others | `Unique(child)` |
| `core-mof` | `variant` | 0 `asr`, 1 `fsr` | `CoreMofVariant(child, variant)` |
| `core-mof-2024` | `variant` | 0 `asr`, 1 `fsr`, 2 `ion`, 3 `ncr` | `CoreMofVariant(child, variant)` |

They are the nodes of any pipeline: a `Keep` before them applies to every file, and they are
followed by other nodes. Their selections are kept like the ones of any pipeline.

### The split of a benchmark: `StandardSplit`

The training, validation and test sets of perov-5, carbon-24, mp-20, mpts-52 and alex-mp-20,
the ones their results are reported on. A child per part, in their order:

```{.python notest}
from torchms.data.loader import Output, StandardSplit

split = StandardSplit(Output("train"), Output("val"), Output("test"))
selections = split.select("mp-20")

len(selections["train"])     # 27,136 structures, the published train.hdf5
len(selections["test"])      # 9,046
```

- `alex-mp-20` has no test set: two children, `train` and `val`.
- A structure whose part has no child raises an error, nothing is dropped.
- A `Keep` before it filters every part the same way, but the parts are then not the ones of
  the benchmark: results are not comparable with the published ones.
- `StandardSplit` is a `ByProperty` on the property `split`: `ByProperty(name, values)` gives
  each structure to the child of the value of one of its properties, of any dataset.

### Without duplicates: `Unique`

OQMD and LeMat-Bulk hold structures which are the same material computed several times.
`Unique` keeps one of each group, the one of lowest energy per atom (see the pages of
[OQMD](../datasets/oqmd.md) and [LeMat-Bulk](../datasets/lematerial.md) for how a group is
made):

```{.python notest}
from torchms.data.loader import Output, Part, Split, Unique

unique = Unique(Output("unique"))
len(unique.select("lematerial")["unique"])       # 4,927,038 of 5,335,299

# without duplicates, then split at random: a duplicate is never on both sides
pipeline = Unique(Split(Part(Output("train"), 0.9), Part(Output("val"), 0.1), seed=0))
```

### A variant of CoRE MOF: `CoreMofVariant(child, variant)`

The structures of CoRE MOF are cleaned in several ways, each a variant of the same MOF:
`asr` (all solvent removed), `fsr` (free solvent removed) and, for CoRE MOF 2024, `ion` and
`ncr` (not computation-ready). **The file holds a MOF once per variant**: keep the variant
you want before anything else.

```{.python notest}
from torchms.data import Filter
from torchms.data.loader import Branch, CoreMofVariant, Keep, Output

asr = CoreMofVariant(Keep(Output("asr"), Filter(max_atoms=500)), "asr")
selections = asr.select("core-mof")

# several variants, each its own selection
both = Branch(
    CoreMofVariant(Output("asr"), "asr"), CoreMofVariant(Output("fsr"), "fsr")
)
```

## Several datasets and sets

To train on several datasets, each with its own pipeline, and to make the training, validation
and test loaders at once: give the sources in a list, then the sets. Here the published split
of MP-20 with QM9 split at random, and the molecules of ZINC250k in training only:

```{.python notest}
from torchms.data import Filter, LoaderSet, Source, auto_loader
from torchms.data.augmentation import LatticeRotation
from torchms.data.loader import Keep, Output, Part, Split, StandardSplit
from torchms.graph.transforms import AddRadiusGraph

split = StandardSplit(Output("train"), Output("val"), Output("test"))
clean = Keep(
    Split(
        Part(Output("train"), 0.8),
        Part(Output("val"), 0.1),
        Part(Output("test"), 0.1),
        seed=0,
    ),
    Filter(equal={"uncharacterized": 0}),
)

loaders = auto_loader(
    [
        Source("mp-20", split),                       # published, by its name
        Source("qm9", clean),
        Source("zinc250k"),                           # no pipeline: every structure
        Source("data/my_mofs.hdf5", clean),           # a local file: the source "my_mofs"
    ],
    {
        "train": LoaderSet(
            batch_size=128,
            ratio={"mp-20/train": 0.5, "qm9/train": 0.25, "zinc250k": 0.125, "my_mofs/train": 0.125},
            transform=AddRadiusGraph(5.0),
            augment=LatticeRotation(),
            shuffle=True,
        ),
        "val": LoaderSet(512, parts=["mp-20/val", "qm9/val", "my_mofs/val"],
                         transform=AddRadiusGraph(5.0)),
        "test": LoaderSet(512, parts=["mp-20/test"], transform=AddRadiusGraph(5.0)),
    },
)

for structures in loaders["train"]:
    crystal = structures.pbc.all(dim=1)       # (128,): False for the molecules
    structures.properties["homo"]             # NaN for the crystals
    structures.source                         # (128,): the position of its part in the set
```

**Sources.** `Source(dataset, pipeline=None, name=None, revision=None)`:

| Field | |
|---|---|
| `dataset` | the name of a published dataset, the path of an HDF5 file, or a dataset object without transform (one of `load_dataset`, an `InMemoryDataset`) |
| `pipeline` | a pipeline, or the path of its YAML file. It is selected once and kept, as by `select`. Without a pipeline, the source gives every structure |
| `name` | the name of the source in the parts: by default the name of a published dataset, `"mp-20"`, or the stem of a file, `"my_mofs"`. A dataset object is named, `Source(dataset, pipeline, name="mine")` |
| `revision` | the revision of a published dataset on Hugging Face |

Two sources of the same name are an error: name one of them.

**Parts.** A part is named `"<source>/<output>"`: a source and a selection of its pipeline,
`"mp-20/train"`. A source without a pipeline is named alone, `"zinc250k"`. Sets choose their
parts freely: a set can take `"mp-20/train"` with `"lematerial/unique"`.

**Sets.** A `LoaderSet` (see [What it loads](#what-it-loads)) gives at most one of `ratio` and
`parts`; without them it takes every source, which then have no pipeline. Fractions are
rounded so that they sum to the batch size: 0.33, 0.33 and 0.34 of 100 are 33, 33 and 34
structures.

- `auto_loader` returns the loaders in the shape of `sets`: here by name, `loaders["train"]`.
- The hardware is detected once, and where the datasets live (GPU, RAM or file) is decided
  for the structures of every set together. Several parts in a set are held in memory
  together: `auto_loader` raises an error if they do not fit.
- **A structure of a source in two sets is an error**: two outputs of a `Branch` which overlap,
  or a source without a pipeline in two sets. A set which reuses structures on purpose, the
  training set evaluated again, is made by another call.
- `loader.dataset.sources` names the parts of the set, `("mp-20/train", "qm9/train", ...)`,
  and `structures.source` gives the position of the part of each structure. A loss can route
  each structure to the head of its dataset, or take a label from some sources only:
  energies of different functionals are not compared.
- A batch has the properties of all the datasets, `NaN` for the structures of a dataset
  without them. The graph of a molecule has no periodic image: its `edge_shift` is zero. See
  [Periodicity](../design/periodicity.md).
- Unknown sources or outputs, a source with a pipeline named alone, an output asked of a source
  without one, raise an error listing what there is.

### A fixed share of each part in every batch

Without a ratio, the proportions in a batch are the sizes of the parts: the 27,136 crystals of
the training set of MP-20 would be drowned in the 249,427 molecules of ZINC250k. With
`ratio={"mp-20/train": 0.5, "zinc250k": 0.5}`, every batch of 128 holds 64 of each. Every batch
is full, and in a batch the structures are grouped by part, in the order of the ratio.

`epoch` says when an epoch ends:

| `epoch` | An epoch ends | Here |
|---|---|---|
| `"shortest"`, the default | when a part cannot fill its share any more. No structure is given twice, and with `shuffle=True` the larger part gives other structures at each epoch. | 424 batches: every crystal, 27,136 of the molecules |
| `"longest"` | when every structure of every part has been given. The smaller parts are gone through several times. | 3,898 batches: every molecule, the crystals about nine times |

### From a configuration file

Sources and sets are plain values, but for the transforms and the augmentations:

```yaml
sources:
  - {dataset: mp-20, pipeline: pipelines/mp20.yaml}
  - {dataset: zinc250k}
sets:
  train: {batch_size: 128, shuffle: true, ratio: {mp-20/train: 0.5, zinc250k: 0.5}}
  val: {batch_size: 512, parts: [mp-20/val]}
```

```{.python notest}
config = yaml.safe_load(open("train.yaml"))
graphs = AddRadiusGraph(5.0)

loaders = auto_loader(
    [Source(**source) for source in config["sources"]],
    {name: LoaderSet(**loader, transform=graphs) for name, loader in config["sets"].items()},
)
```

The pipeline files are the ones `pipeline.save("pipelines/mp20.yaml")` writes.

### Every structure of several datasets

A set without `parts` nor `ratio` takes every source, one after the other:
`auto_loader(["mp-20", "qm9"], LoaderSet(128, shuffle=True))` gives one loader of the
structures of both, `loader.dataset.sources == ("mp-20", "qm9")`. It is for sources without a
pipeline: with one, the set names the parts it takes.

## `load_dataset`: looking at a dataset, configuring it yourself

You do not need `load_dataset` to train or to select: `auto_loader` and `select` take the
name. It gives the dataset itself, for two things:

- to look at a dataset: its size, its properties, some of its structures;
- to choose yourself what is otherwise chosen for you: a revision or a token of Hugging Face,
  a transform, the way the dataset is read, your own `DataLoader`.

### Looking at a dataset

```{.python notest}
from torchms.data import load_dataset

dataset = load_dataset("mp-20")           # every structure of mp-20

one = dataset[0]             # a batch of one structure
last = dataset[-1]
batch = dataset[10:42]       # a slice
batch = dataset[[20, 3, 8]]  # a list or a tensor of indices, in any order

len(dataset)                 # number of structures
dataset.property_names()     # its named properties
```

A dataset returns batches of [`Structures`](structures.md), in the order of the indices asked.

### Configuring it yourself

A dataset you load is given to `select` as it is, and to `auto_loader` named in a `Source`:

```{.python notest}
from torchms.data import HDF5Dataset, LoaderSet, Source, auto_loader, load_dataset

dataset = load_dataset("oqmd", token="<token>")     # options of hf_hub_download
selections = pipeline.select(dataset)
loader = auto_loader(
    Source(dataset, pipeline, name="oqmd"), LoaderSet(128, parts=["oqmd/train"])
)

dataset = HDF5Dataset("my_structures.hdf5")                     # a local file
dataset = HDF5Dataset.from_hub("user/repository", "file.hdf5")  # any other repository
```

The files a dataset was published in before stay in its repository, read by
`HDF5Dataset.from_hub("materials-toolkits/mp-20", "train.hdf5")`: they hold the same
structures as the pipelines of [Published files](#published-files). To make such a file from
your own structures, see [Preprocessing your own data](preprocessing.md).

Structures are kept by a pipeline, `Keep(condition)`, and a dataset is cut by
`dataset.subset(indices)`: by the indices of a selection, for a part of a pipeline. A subset
stays where the dataset is, a dataset read from its file stays one (nothing is copied), a
dataset in memory stays in memory, on its CPU or its GPU.

```{.python notest}
organic = Keep(Output("organic"), Filter(elements=(1, 6, 7, 8)))
organic_part = dataset.subset(organic.select(dataset)["organic"])
first = dataset.subset(range(1000))
```

### Without `auto_loader`

A dataset is batched by a `DataLoader` of PyTorch, without sampler nor collate function: the
structures of a batch are read in one call. `OnDevice` moves its batches to a device and runs
the transform there:

```{.python notest}
from torch.utils.data import DataLoader
from torchms.data import OnDevice, load_dataset
from torchms.graph.transforms import AddRadiusGraph

loader = DataLoader(load_dataset("mp-20"), batch_size=128, shuffle=True, num_workers=4)
for structures in OnDevice(loader, "cuda", AddRadiusGraph(5.0)):
    ...
```

With workers, call `Hardware.allow_open_files()` of `torchms.data.loader` first, as
`auto_loader` does: the workers send their batches as open files, and the default limit of a
shell, often 1024, makes the loader fail with `received 0 items of ancdata` (see
[Open files](../design/loader.md#open-files)).

Several datasets in one loader, one after the other or in fixed shares, are made by
`auto_loader`: see [Loader and graph construction](../design/loader.md) for how it loads
them.
