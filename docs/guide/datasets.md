# Loading datasets

Every dataset is published on Hugging Face in the same HDF5 format and is used by its name. The
file is downloaded on the first call and cached by `huggingface_hub`.

From a name to the batches of a training, in the order of this page:

```{.python notest}
from torchms.data import Filter, auto_loader, load_dataset
from torchms.data.loader import Keep, Output, Split, Unique
from torchms.graph.transforms import AddRadiusGraph

# 1. a pipeline of selections: without the failed calculations, one structure per group of
#    duplicates, then split at random
pipeline = Keep(
    Unique(
        Split(
            Output("train"), Output("val"), Output("test"), ratios=(0.8, 0.1, 0.1), seed=0
        )
    ),
    Filter(maximum={"total_energy": 0.0}),
)

# 2. the dataset by its name, selected by the pipeline: computed on the first call, then
#    read from a file of the cache. A dataset per Output
outputs = load_dataset("lematerial", select=pipeline)

# 3. a loader per dataset: its batch size, its graphs
graphs = AddRadiusGraph(5.0)
train = auto_loader(outputs["train"], batch_size=128, transform=graphs, shuffle=True)
val = auto_loader(outputs["val"], batch_size=512, transform=graphs)

for epoch in range(10):
    for structures in train:              # 128 crystals with their graph, on the GPU
        structures.graph.edge_index
        ...
```

A name is all a dataset needs: `load_dataset` opens it, a pipeline selects from it,
`auto_loader` gives the batches of what it selected.

| Want | With | Section |
|---|---|---|
| Choose a dataset | its name, `"mp-20"` | [Names](#names) |
| Some structures, a training, a validation and a test set | a pipeline: `Keep`, `Split`, given to `load_dataset("mp-20", select=pipeline)` | [Selecting structures: pipelines](#selecting-structures-pipelines) |
| One set made of several selections | outputs of the same name, `Output("train")` twice | [Joining outputs by name](#joining-outputs-by-name) |
| One pipeline on several datasets | `load_dataset(["lematerial", "mp-20"], select=pipeline)`, `BySource` | [Several datasets in one pipeline](#several-datasets-in-one-pipeline) |
| The files a dataset was published in | `StandardSplit`, `Unique(child)`, `CoreMofVariant(child, variant)` | [Published files](#published-files) |
| The batches of a dataset | `auto_loader("mp-20", batch_size=128)` | [Training: `auto_loader`](#training-auto_loader) |
| Several datasets in one loader | `auto_loader(a, b, ...)`, in fixed shares with `shares=(0.5, 0.5)` | [Several datasets](#several-datasets) |
| Two datasets together in one share of every batch | an output of a pipeline on both | [Several datasets in one share](#several-datasets-in-one-share) |
| To look at a dataset, or to configure it yourself | `load_dataset` | [Looking at a dataset](#looking-at-a-dataset) |
| Your own CIF or VASP files | an HDF5 file of them | [Your own structures](preprocessing.md) |

## Names

Each dataset is one file, `all.hdf5` in its repository, and its name gives every one of its
structures: `load_dataset("mp-20")`, `auto_loader("mp-20", batch_size=128)`.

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

## Selecting structures: pipelines

A pipeline of selections (`torchms.data.loader`) says which structures of a dataset are
used, and how they are split. It is made of nodes, each one given a selection of structures
and giving a part of it to each of its children; an `Output` names the selection given to it.
`load_dataset(name, select=pipeline)` gives the dataset of each `Output`, by its name:

```{.python notest}
from torchms.data import Filter, load_dataset
from torchms.data.loader import Keep, Output, Split

pipeline = Keep(
    Split(
        Output("train"), Output("val"), Output("test"), ratios=(0.8, 0.1, 0.1), seed=0
    ),
    Filter(equal={"uncharacterized": 0}),
)
outputs = load_dataset("qm9", select=pipeline)

outputs["test"]                   # a dataset: the test set, a subset of qm9
len(outputs["test"]), outputs["test"][:4]
outputs.indices("test")           # its indices in qm9
list(outputs)                     # ['train', 'val', 'test']
```

`load_dataset` takes the name of a published dataset or the path of an HDF5 file. A dataset
already open, a file opened by `HDF5Dataset` or structures in memory in an `InMemoryDataset`,
is selected the same way: `dataset.select(pipeline)` gives the same outputs, and
`load_dataset(name, select=pipeline)` is `load_dataset(name).select(pipeline)`. Each output
is a dataset like any other: it is read, given to [`auto_loader`](#training-auto_loader), or
selected again.

| Node | Gives its children |
|---|---|
| `Keep(child, condition)` | one child: the structures which pass the condition |
| `Split(child, ..., ratios=(ratio, ...), seed=0)` | a random part of the selection to each child, of its ratio |
| `StandardSplit(train, val, test)` | the published split of a benchmark, see [Published files](#published-files) |
| `Unique(child)`, `CoreMofVariant(child, variant)` | one child: the structures without their duplicates, of a variant of CoRE MOF, see [Published files](#published-files) |
| `ByProperty(name, Case(child, value), ...)` | each structure to the child of the value of one of its properties |
| `BySource(Case(child, name), ...)` | each structure to the child of the dataset it comes from, in a pipeline on several datasets, see [Several datasets in one pipeline](#several-datasets-in-one-pipeline) |
| `Branch(child, ...)` | the whole selection to every child: to name a selection and cut it again |
| `Output(name)` | no child: names the selection, the dataset of `outputs[name]`. Outputs of the same name are one selection, see [Joining outputs by name](#joining-outputs-by-name) |

A node takes its children first, then its settings. The ratios of a `Split` are one per
child, in their order, and sum to 1. A child of a `ByProperty` is given with its value, in a
`Case`, and a child of a `BySource` with the name of its dataset.

The selections are computed once and kept in a file, see
[Keeping the selections](#keeping-the-selections).

### Keeping structures: `Keep` and conditions

`Keep` keeps the structures which pass a condition. A condition is called on a batch of
structures and gives the mask of the ones kept: `Filter` of `torchms.data`, or one of your
own.

```{.python notest}
from torchms.data import Filter, load_dataset
from torchms.data.loader import Keep, Output

small = Keep(Output("small"), Filter(max_atoms=500, equal={"disorder": 0}))
load_dataset("core-mof", select=small)["small"]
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

`Split` cuts its selection at random in parts of the ratios given, one child per part:

```{.python notest}
split = Split(
    Output("train"), Output("val"), Output("test"), ratios=(0.8, 0.1, 0.1), seed=0
)
```

- Every structure is in one part and only one.
- The same seed gives the same split, with the same version of PyTorch.
- After a `Keep`, it splits the structures kept: the indices are always positions in the
  dataset selected.
- The split of a benchmark, the training, validation and test sets of mp-20 for instance, is
  given by `StandardSplit`: see [Published files](#published-files).
- Each part is a dataset, `outputs["train"]`, given to `auto_loader` as it is.

### Joining outputs by name

Several `Output` nodes with the same name are one output: the structures which reach any of
them. Here the small structures are split at random, and every larger one goes to the
training set too:

```python
from torchms.data import Filter, load_dataset
from torchms.data.loader import Branch, Keep, Output, Split

pipeline = Branch(
    Keep(
        Split(Output("train"), Output("val"), ratios=(0.5, 0.5), seed=0),
        Filter(max_atoms=3),
    ),
    Keep(Output("train"), Filter(min_atoms=4)),     # the same name: joined to train
)
outputs = load_dataset("my_structures.hdf5", select=pipeline)

list(outputs)                     # ['train', 'val']
outputs.indices("train")          # the larger structures and the train of the small ones
```

- A structure which reaches several outputs of a name is in it once.
- The structures stay in the order of the dataset: the output is one set, not a list of
  parts. `structures.source` still says the dataset of each one, see
  [Several datasets in one pipeline](#several-datasets-in-one-pipeline).
- **A joined output can overlap the others.** The parts of a `Split` have no structure in
  common, but if an output is also given what goes to `val`, by a `Branch` or another
  `Keep`, `train` and `val` share these structures. Join what was cut apart, not what was
  given twice.
- The selection keeps a route per output, `outputs.selections.selections["train"].routes`;
  a pipeline without joined names has the same file as before.

### Several datasets in one pipeline

`load_dataset` takes a list of datasets: one dataset of their structures one after the
other, read in place from their files, nothing is copied. One pipeline selects from all of
them, and `BySource` gives each structure to the child of its dataset:

```python
from torchms.data import load_dataset
from torchms.data.loader import BySource, Case, Output, Split

both = load_dataset(["my_structures.hdf5", "my_molecules.hdf5"])
len(both), both.sources       # 7, ('my_structures.hdf5', 'my_molecules.hdf5')

pipeline = BySource(
    # the crystals split, every molecule in the training set
    Case(
        Split(Output("train"), Output("val"), ratios=(0.5, 0.5), seed=0),
        "my_structures.hdf5",
    ),
    Case(Output("train"), "my_molecules.hdf5"),
)
outputs = both.select(pipeline)
outputs["train"][:].source    # 0 for the crystals, 1 for the molecules
```

- **A dataset is named as it was given** to `load_dataset`: `"mp-20"`, or the path of a
  file. These are the names of `dataset.sources`, of `BySource` and of `loader.sources`.
- `structures.source` is the position of the dataset of each structure in
  `dataset.sources`, in every batch of the dataset and of its outputs.
- A label or a property of one dataset only is `NaN` for the structures of the others:
  `StandardSplit`, which reads `split`, is given the structures of mp-20 only, below a
  `BySource`.
- `BySource` reads nothing: where each structure comes from is known from the files. A
  dataset without a child raises an error, as for `ByProperty`; a name which is not a source
  raises one before anything is computed.
- The arguments of Hugging Face (`revision`, `token`) are the ones of one dataset: open
  each one, `load_dataset("mp-20", revision="...")` or `HDF5Dataset.from_hub(...)`, then
  join them with `HDF5Dataset.concat([a, b], names=["a", "b"])`.
- A dataset in memory is joined the same way, `InMemoryDataset.concat([a, b], ["a", "b"])`,
  and selected by `select`.

### Keeping the selections

`select` keeps the selections in a JSON file: the indices of each one, the pipeline which made
them and the version of its code, its conditions included. The next call reads them from the
file, without reading the dataset; they are computed again when the code changed.

The file is chosen from the dataset selected, and named after the pipeline: the digest in its
name is a hash of the pipeline, another pipeline (another seed, another filter) has its own
file.

| Dataset | File of its selections |
|---|---|
| a name, `load_dataset("mp-20", ...)` | `selections/<org>--<name>/<commit>/…` in the cache of torchms |
| a file, `load_dataset("mp-20.hdf5", ...)` | `mp-20.selections.<digest>.json`, next to the file |
| some rows of a file: an output, a subset | `mp-20.rows-<hash>.selections.<digest>.json`, next to the file |
| a file in a directory which cannot be written | `selections/local/<hash of its path>/…` in the cache of torchms |
| several datasets, `load_dataset(["lematerial", "mp-20"], ...)` | `selections/union/<hash of the datasets>/union.selections.<digest>.json` in the cache of torchms |
| a dataset held in memory | none: computed at each call |

- The cache of torchms is `$TORCHMS_CACHE`, `~/.cache/torchms` by default. A dataset of
  Hugging Face has a directory per revision, and cleaning the cache of Hugging Face does not
  remove its selections.
- `cache="file.json"` keeps them in the file given, a dataset in memory included;
  `cache=False` keeps nothing.
- The file records the number of structures of the dataset: `select` raises an error for a
  dataset of another size, or for a file made by another pipeline.
- The file read alone, `Selections.load(file)`, gives the same indices, `outputs.indices(name)`.
- The file of several datasets is named after them in their order, a published one by its
  repository and its revision: `["mp-20", "qm9"]` and `["qm9", "mp-20"]` have their own.

### Pipelines in YAML

`pipeline.save("pipeline.yaml")` writes a pipeline, `Node.load("pipeline.yaml")` reads it back.
A node is the import path of its class with its settings then its children, as its
constructor takes them (`child`, `nodes` or `cases`), a condition the import path of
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
          ratios: [0.8, 0.1, 0.1]
          seed: 0
          nodes: [train, val, test]
```

Loading a pipeline imports the modules it names: load trusted files only.

`select` takes the path of the file in place of the pipeline. Here a file of your own,
`my_structures.hdf5`, with the pipeline `pipeline.yaml`:

```yaml
torchms.data.loader.node.Keep:
  condition:
    torchms.data.filters.Filter:
      max_atoms: 64
  child:
    torchms.data.loader.split.Split:
      ratios: [0.8, 0.1, 0.1]
      seed: 0
      nodes: [train, val, test]
```

```{.python notest}
from torchms.data import auto_loader, load_dataset
from torchms.graph.transforms import AddRadiusGraph

outputs = load_dataset("my_structures.hdf5", select="pipeline.yaml")
train = auto_loader(
    outputs["train"], batch_size=128, transform=AddRadiusGraph(5.0), shuffle=True
)
val = auto_loader(outputs["val"], batch_size=512, transform=AddRadiusGraph(5.0))
```

The selections are kept next to the file, in `my_structures.selections.<digest>.json`: a
changed pipeline has another digest, and its selections are computed again. The pipeline and the loaders can also be written in one file, read by `DataConfig`: see
[From a configuration file](#from-a-configuration-file).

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
from torchms.data import load_dataset
from torchms.data.loader import Output, StandardSplit

split = StandardSplit(Output("train"), Output("val"), Output("test"))
outputs = load_dataset("mp-20", select=split)

len(outputs["train"])        # 27,136 structures, the published train.hdf5
len(outputs["test"])         # 9,046
```

- `alex-mp-20` has no test set: two children, `train` and `val`.
- A structure whose part has no child raises an error, nothing is dropped.
- A `Keep` before it filters every part the same way, but the parts are then not the ones of
  the benchmark: results are not comparable with the published ones.
- `StandardSplit` is a `ByProperty` on the property `split`: `ByProperty(name, Case(child,
  value), ...)` gives each structure to the child of the value of one of its properties, of
  any dataset.

### Without duplicates: `Unique`

OQMD and LeMat-Bulk hold structures which are the same material computed several times.
`Unique` keeps one of each group, the one of lowest energy per atom (see the pages of
[OQMD](../datasets/oqmd.md) and [LeMat-Bulk](../datasets/lematerial.md) for how a group is
made):

```{.python notest}
from torchms.data import load_dataset
from torchms.data.loader import Output, Split, Unique

unique = Unique(Output("unique"))
len(load_dataset("lematerial", select=unique)["unique"])    # 4,927,038 of 5,335,299

# without duplicates, then split at random: a duplicate is never on both sides
pipeline = Unique(Split(Output("train"), Output("val"), ratios=(0.9, 0.1), seed=0))
```

### A variant of CoRE MOF: `CoreMofVariant(child, variant)`

The structures of CoRE MOF are cleaned in several ways, each a variant of the same MOF:
`asr` (all solvent removed), `fsr` (free solvent removed) and, for CoRE MOF 2024, `ion` and
`ncr` (not computation-ready). **The file holds a MOF once per variant**: keep the variant
you want before anything else.

```{.python notest}
from torchms.data import Filter, load_dataset
from torchms.data.loader import Branch, CoreMofVariant, Keep, Output

asr = CoreMofVariant(Keep(Output("asr"), Filter(max_atoms=500)), "asr")
outputs = load_dataset("core-mof", select=asr)

# several variants, each its own selection
both = Branch(
    CoreMofVariant(Output("asr"), "asr"), CoreMofVariant(Output("fsr"), "fsr")
)
```

## Training: `auto_loader`

`auto_loader` gives the batches of a training. It looks at the CPU cores, the RAM and the GPU
of the machine and loads the dataset the fastest way it can:

```{.python notest}
from torchms.data import auto_loader
from torchms.data.augmentation import LatticeRotation
from torchms.graph.transforms import AddRadiusGraph

loader = auto_loader(
    "mp-20",
    batch_size=128,
    transform=AddRadiusGraph(5.0),   # optional: graphs, see the Graphs page
    augment=LatticeRotation(),       # optional: augmentations, before the graphs
    shuffle=True,
    device="cuda",                   # optional: the GPU by default if there is one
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

`auto_loader(*datasets, batch_size, ...)` makes one loader. It takes datasets first: the name
of a published dataset, the path of an HDF5 file, or a dataset, an output of a pipeline for
instance. Then the settings of the loader, by name:

```{.python notest}
auto_loader("mp-20", batch_size=128)                     # every structure of a dataset
auto_loader("my_structures.hdf5", batch_size=128)        # a local file
auto_loader(outputs["train"], batch_size=128)            # an output of a pipeline
auto_loader(mp20["train"], qm9["train"], batch_size=128) # several, see Several datasets
auto_loader(mp20["train"], qm9["train"], batch_size=128, shares=(0.5, 0.5))  # mixed
```

| Argument | |
|---|---|
| `batch_size` | structures per batch |
| `shares` | a share of every batch per dataset, see [Several datasets](#several-datasets) |
| `transform` | [graph transforms](graphs.md#graphs-as-transforms), chained with `Compose` |
| `augment` | [augmentations](augmentation.md), applied before the graphs |
| `shuffle`, `drop_last`, `generator` | as for a `DataLoader` |
| `epoch` | when an epoch of datasets in fixed shares ends, see [below](#a-fixed-share-of-each-dataset-in-every-batch) |
| `config` | a configuration of the loader instead of the one detected, see [What it chooses](#what-it-chooses) |
| `device` | the device of the batches, the GPU by default if there is one |
| `probe` | `False` not to measure the size of the large batches on the GPU |

`auto_loader` does not drop structures: what is kept is chosen by a pipeline, see
[Selecting structures](#selecting-structures-pipelines). A dataset with a transform is refused:
give the transform to `auto_loader`, which runs it where it is fastest.

### What it chooses

`print(loader)` says what was chosen and why:

```text
AutoLoader: 212 batches of 128 structures, 27136 structures by epoch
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

## Several datasets

Several datasets given to `auto_loader` make one loader of all of them. Here the published
split of MP-20 with QM9 split at random, the molecules of ZINC250k in training only, and a file
of your own:

```{.python notest}
from torchms.data import Filter, auto_loader, load_dataset
from torchms.data.augmentation import LatticeRotation
from torchms.data.loader import Keep, Output, Split, StandardSplit
from torchms.graph.transforms import AddRadiusGraph

split = StandardSplit(Output("train"), Output("val"), Output("test"))
clean = Keep(
    Split(
        Output("train"), Output("val"), Output("test"), ratios=(0.8, 0.1, 0.1), seed=0
    ),
    Filter(equal={"uncharacterized": 0}),
)

mp20 = load_dataset("mp-20", select=split)             # published, by its name
qm9 = load_dataset("qm9", select=clean)
mofs = load_dataset("data/my_mofs.hdf5", select=clean)  # a local file
graphs = AddRadiusGraph(5.0)

# in every batch: 64 crystals of mp-20, 32 molecules of qm9, 16 of zinc250k, 16 MOFs
train = auto_loader(
    mp20["train"],
    qm9["train"],
    "zinc250k",                                         # every structure of a dataset
    mofs["train"],
    batch_size=128,
    shares=(0.5, 0.25, 0.125, 0.125),                   # one per dataset, in their order
    transform=graphs,
    augment=LatticeRotation(),
    shuffle=True,
)

# one after the other, each structure once per epoch
val = auto_loader(mp20["val"], qm9["val"], mofs["val"], batch_size=512, transform=graphs)
test = auto_loader(mp20["test"], batch_size=512, transform=graphs)

for structures in train:
    crystal = structures.pbc.all(dim=1)       # (128,): False for the molecules
    structures.properties["homo"]             # NaN for the crystals
    structures.source                         # (128,): its dataset in train.sources
```

- Without `shares`, the datasets are one after the other. With them, every batch holds a
  fixed share of each, one share per dataset in their order: fractions summing to 1, or
  numbers of structures summing to the batch size. Fractions are rounded so that they sum to
  the batch size: 0.33, 0.33 and 0.34 of 100 are 33, 33 and 34 structures.
- The datasets of a loader are held in memory together, on the GPU if they fit there, in RAM
  otherwise: `auto_loader` raises an error if they do not fit. Each call decides for its own
  datasets, from the memory free when it is called: make the loader of training first.
- `structures.source` gives the dataset of each structure, its position in
  `loader.sources`: one per dataset of the call, in their order, and one per dataset of an
  output of a pipeline on several (see
  [Several datasets in one share](#several-datasets-in-one-share)). A loss can route each
  structure to the head of its dataset, or take a label from some datasets only: energies of
  different functionals are not compared.
- A batch has the properties of all the datasets, `NaN` for the structures of a dataset
  without them. The graph of a molecule has no periodic image: its `edge_shift` is zero. See
  [Periodicity](../design/periodicity.md).
- The outputs of a `Split` or a `StandardSplit` have no structure in common: the training,
  validation and test sets made from them do not overlap. The outputs of a `Branch` can, and a
  dataset given to two loaders is in both: that is what evaluating the training set again
  does.

### A fixed share of each dataset in every batch

Without shares, the proportions in a batch are the sizes of the datasets: the 27,136 crystals
of the training set of MP-20 would be drowned in the 249,427 molecules of ZINC250k. With
`auto_loader(mp20["train"], "zinc250k", batch_size=128, shares=(0.5, 0.5))`, every batch holds
64 of each.
Every batch is full, and in a batch the structures are grouped by dataset, in the order of the
call.

`epoch` says when an epoch ends:

| `epoch` | An epoch ends | Here |
|---|---|---|
| `"shortest"`, the default | when a dataset cannot fill its share any more. No structure is given twice, and with `shuffle=True` the larger dataset gives other structures at each epoch. | 424 batches: every crystal, 27,136 of the molecules |
| `"longest"` | when every structure of every dataset has been given. The smaller ones are gone through several times. | 3,898 batches: every molecule, the crystals about nine times |

### Several datasets in one share

A share is given to a dataset. For several datasets in one share, mixed by their sizes
inside it, give the share to one dataset made of them: the output of
[a pipeline on several datasets](#several-datasets-in-one-pipeline). Here the small
structures of LeMat-Bulk and the training set of MP-20 are half of every batch together,
and the molecules of QM9 the other half:

```{.python notest}
from torchms.data import Filter, auto_loader, load_dataset
from torchms.data.loader import BySource, Case, Keep, Output, Split, StandardSplit

crystals = BySource(
    Case(Keep(Output("train"), Filter(max_atoms=16)), "lematerial"),     # A
    Case(StandardSplit(Output("train"), Output("val"), Output("test")), "mp-20"),  # B
)
molecules = Split(Output("train"), Output("val"), ratios=(0.9, 0.1), seed=0)  # C

ab = load_dataset(["lematerial", "mp-20"], select=crystals)
c = load_dataset("qm9", select=molecules)

# in every batch: 64 of A and B together, 64 of C
train = auto_loader(
    ab["train"], c["train"], batch_size=128, shares=(0.5, 0.5), shuffle=True
)
train.sources              # ('lematerial', 'mp-20', 'qm9'), by structures.source
```

- `ab["train"]` is one dataset, so one share: the outputs named `train` below both cases are
  [joined](#joining-outputs-by-name).
- Inside its half, A and B are in the proportions of their sizes, which vary from batch to
  batch with `shuffle=True`: here mostly LeMat-Bulk. For a fixed share of each, give them to
  `auto_loader` as two datasets, `shares=(0.25, 0.25, 0.5)`.
- `structures.source` still tells the three datasets apart: 0, 1 and 2 by `train.sources`.
- `epoch="shortest"` ends the epoch with the share which runs out first: A and B together, or
  C.

The same with files of your own, the crystals of `my_structures.hdf5` split, every molecule of
`my_molecules.hdf5` for training, together half of every batch of 4:

```python
from torchms.data import auto_loader, load_dataset
from torchms.data.loader import BySource, Case, Output, Split

pipeline = BySource(
    Case(
        Split(Output("train"), Output("val"), ratios=(0.5, 0.5), seed=0),
        "my_structures.hdf5",
    ),
    Case(Output("train"), "my_molecules.hdf5"),
)
mine = load_dataset(["my_structures.hdf5", "my_molecules.hdf5"], select=pipeline)

train = auto_loader(
    mine["train"], "structures.hdf5", batch_size=4, shares=(0.5, 0.5), device="cpu"
)
train.sources   # ('my_structures.hdf5', 'my_molecules.hdf5', 'structures.hdf5')
```

### From a configuration file

`DataConfig` reads the data of a training from one YAML file: the datasets, each with its
pipeline written in place, then the loaders, each with the outputs it takes.

```yaml
datasets:
  mp20:                         # a name of yours, used by the loaders
    source: mp-20               # a published name, or the path of an HDF5 file
    select:                     # the pipeline, as pipeline.save writes it
      torchms.data.loader.StandardSplit:
        nodes: [train, val, test]
  qm9:
    source: qm9                 # no select: every structure, the output "all"

loaders:
  train:
    batch_size: 128
    shuffle: true
    datasets:                   # a dataset above, one of its outputs, its share
      - {dataset: mp20, output: train, share: 0.75}
      - {dataset: qm9, share: 0.25}
    augment:                    # dataclasses with their settings, in order
      - torchms.data.augmentation.LatticeRotation: {}
      - torchms.data.augmentation.AtomPermutation: {}
    transform:                  # one dataclass, or a list of them
      torchms.graph.transforms.AddRadiusGraph: {radius: 5.0}
  val:
    batch_size: 512
    datasets:
      - {dataset: mp20, output: val}
    transform:
      torchms.graph.transforms.AddRadiusGraph: {radius: 5.0}
```

```{.python notest}
config = DataConfig.load("train.yaml")
loaders = config.make_loaders()
train, val = loaders["train"], loaders["val"]
```

| Key | What it is |
|---|---|
| `datasets.<name>.source` | the argument of `load_dataset`: a published name or a path, or a list of them, [one dataset](#several-datasets-in-one-pipeline) |
| `datasets.<name>.select` | the pipeline, [as YAML writes it](#pipelines-in-yaml). Without it, the output `all` |
| `datasets.<name>.revision` | the revision of a published dataset, not of a list |
| `loaders.<name>.datasets` | the outputs given to `auto_loader`: `dataset`, `output` and `share` |
| `loaders.<name>.transform`, `augment` | the transform and the augmentations of the loader, see below |
| `loaders.<name>.batch_size`, `shuffle`, `drop_last`, `epoch` | the arguments of `auto_loader` |

- **A pipeline is written once, under its dataset.** Every loader that takes an output of it
  shares the same selection, so the parts of a `Split` given to `train` and `val` can't
  overlap. Each dataset is selected once, and its selections are kept next to its file.
- **Shares:** give every dataset of a loader a share, to mix them in fixed shares of every
  batch, or give none, to take them one after the other.
- **Order:** the loaders are made in the order of the file, the training loader first. It
  is placed first, while the most memory is free.
- **Transforms and augmentations are written as the conditions of `Keep`:** the import path
  of a dataclass with its settings, read strictly. A list of them is a `Compose`, applied in
  order. Each loader has its own: augmentations on `train` only, the graphs on every loader.
  A YAML anchor writes the same one once: `transform: &graphs {...}`, then
  `transform: *graphs`.
- **What belongs to the machine stays in Python:** the generator, the device and `probe` are
  given to `make_loaders`.
- **Errors at load time.** `DataConfig.load` checks the file before anything is downloaded,
  and raises `InvalidConfig` with the path of what is wrong: an unknown field, an unknown
  dataset, an output its pipeline doesn't have
  (`"loaders.train.datasets[0].output": the dataset "mp20" has no output "tset"`), shares
  that don't sum to 1, or shares on some datasets only.
- **Loading a file imports the modules** its pipelines name: load trusted files only.

[Several datasets in one share](#several-datasets-in-one-share) is written with a list as
`source`: its pipeline joins the outputs `train` of both datasets, and the loader gives the
joined output one share.

```yaml
datasets:
  crystals:
    source: [lematerial, mp-20]           # one dataset of both, named as written
    select:
      torchms.data.loader.BySource:
        cases:
          - value: lematerial              # A: the small structures of LeMat-Bulk
            node:
              torchms.data.loader.Keep:
                condition:
                  torchms.data.Filter: {max_atoms: 16}
                child: train
          - value: mp-20                   # B: the training set of MP-20
            node:
              torchms.data.loader.StandardSplit:
                nodes: [train, val, test]
  qm9:
    source: qm9                            # C
    select:
      torchms.data.loader.Split:
        ratios: [0.9, 0.1]
        seed: 0
        nodes: [train, val]

loaders:
  train:
    batch_size: 128
    shuffle: true
    datasets:
      - {dataset: crystals, output: train, share: 0.5}   # A and B together
      - {dataset: qm9, output: train, share: 0.5}
  val:
    batch_size: 512
    datasets:
      - {dataset: crystals, output: val}
      - {dataset: qm9, output: val}
```

[`examples/pipeline/joined.py`](https://github.com/materials-toolkits/torch-ms/blob/main/examples/pipeline/joined.py)
reads the same configuration on files of example structures,
[`joined.yaml`](https://github.com/materials-toolkits/torch-ms/blob/main/examples/pipeline/joined.yaml).

In a file of hyperparameters, the configuration is one section among the others, read by
`section`. Nested sections are joined by dots, and the errors name the whole path,
`"data.loaders.train.datasets[0].output"`:

```yaml
# hyperparameters.yaml
model: {hidden: 64}
optimizer: {lr: 0.001}
data:
  datasets: {...}
  loaders: {...}
```

```{.python notest}
data = DataConfig.load("hyperparameters.yaml", section="data")
loaders = data.make_loaders()
```

The other sections are yours to read, with `yaml.safe_load`. A YAML anchor can be shared
between sections, a radius of the model reused by the transform of a loader, since the
file is read at once.

A configuration built in Python is written by `config.save("train.yaml")`:

```python
from torchms.data.loader import DatasetConfig, LoaderSettings, Output, StandardSplit, Take
from torchms.models.m3gnet import M3GNet

split = StandardSplit(Output("train"), Output("val"), Output("test"))
train = LoaderSettings(
    128, (Take("mine", "train"),), transform=M3GNet.transform(), shuffle=True
)
config = DataConfig({"mine": DatasetConfig("my_structures.hdf5", split)}, {"train": train})
config.save("train.yaml")
assert DataConfig.load("train.yaml") == config
```

The transform of a model, `M3GNet.transform()`, is written as the list of its dataclasses.
A transform which is not a dataclass, a function for instance, cannot be written:
`save` raises a `ValueError`. Define it as a dataclass in a module, and name it by its
import path.

[`examples/pipeline/from_file.py`](https://github.com/materials-toolkits/torch-ms/blob/main/examples/pipeline/from_file.py)
reads [`train.yaml`](https://github.com/materials-toolkits/torch-ms/blob/main/examples/pipeline/train.yaml).

## `load_dataset`: looking at a dataset, configuring it yourself

`load_dataset(name)` gives the dataset itself, every structure of it, and
`load_dataset(name, select=pipeline)` its outputs. You need neither to train on every
structure, `auto_loader("mp-20", ...)` takes the name. The dataset itself is there:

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

The arguments of `hf_hub_download` are given to `load_dataset`, and a dataset you open
yourself is selected by `dataset.select` and given to `auto_loader` as it is:

```{.python notest}
from torchms.data import HDF5Dataset, auto_loader, load_dataset

dataset = load_dataset("oqmd", revision="<commit>", token="<token>")  # of hf_hub_download
outputs = load_dataset("oqmd", select=pipeline, token="<token>")      # the same, selected

dataset = HDF5Dataset("my_structures.hdf5")                     # a local file
dataset = HDF5Dataset.from_hub("user/repository", "file.hdf5")  # any other repository
outputs = dataset.select(pipeline)
loader = auto_loader(outputs["train"], batch_size=128)
```

The files a dataset was published in before stay in its repository, read by
`HDF5Dataset.from_hub("materials-toolkits/mp-20", "train.hdf5")`: they hold the same
structures as the pipelines of [Published files](#published-files). To make such a file from
your own CIF or VASP files, see [Your own structures](preprocessing.md).

A dataset is also cut by `dataset.subset(indices)`, which an output is. A subset stays where
the dataset is, a dataset read from its file stays one (nothing is copied), a dataset in
memory stays in memory, on its CPU or its GPU.

```{.python notest}
organic = dataset.select(Keep(Output("organic"), Filter(elements=(1, 6, 7, 8))))["organic"]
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
`auto_loader`: see [Several datasets](#several-datasets), and
[Loader and graph construction](../design/loader.md) for how it loads them.
