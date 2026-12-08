# Loading datasets

Every dataset is published on Hugging Face in the same HDF5 format and is loaded by name. The
file is downloaded on the first call and cached by `huggingface_hub`.

From a name to the batches of a training, in the order of this page:

```{.python notest}
from torchms.data import Filter, auto_loader, load_dataset
from torchms.data.selection import Leaf, Split, Unique
from torchms.graph.transforms import AddRadiusGraph

# 1. load a dataset, here without the failed calculations
dataset = load_dataset("lematerial", filter=Filter(maximum={"total_energy": 0.0}))

# 2. a pipeline of selections: one structure per group of duplicates, then split at random.
#    Computed on the first call, then read from a file of the cache.
pipeline = Unique(children=(
    Split((0.8, 0.1, 0.1), seed=0, children=(Leaf("train"), Leaf("val"), Leaf("test"))),
))
selections = pipeline.select(dataset)
train = selections.subset("train")

# 3. batches of 128 crystals with their graph, on the GPU
loader = auto_loader(train, batch_size=128, transform=AddRadiusGraph(5.0), shuffle=True)

for epoch in range(10):
    for structures in loader:
        structures.graph.edge_index
        ...
```

On LeMat-Bulk, 5.3 million structures, the filter takes about 3 seconds and setting up the
loader 8, on a desktop with an RTX 4060; the training set is then 3.9 million structures held
on the GPU.

| Step | With | Section |
|---|---|---|
| Choose a dataset | its name, `"mp-20"` | [Names](#names) |
| Load it | `load_dataset`, `HDF5Dataset` | [Loading a dataset](#loading-a-dataset) |
| Keep some structures | `Filter` | [Filtering a dataset](#filtering-a-dataset) |
| Make a training, a validation and a test set | `Split`, `StandardSplit` | [Splitting a dataset](#splitting-a-dataset) |
| Get the files a dataset was published in | `StandardSplit`, `Unique`, `CoreMofVariant` | [Published files](#published-files) |
| Get batches for a training | `auto_loader` | [Training: `auto_loader`](#training-auto_loader) |
| Train on several datasets | a list of sources, `counts` | [Several datasets](#several-datasets-crystals-and-molecules-together) |

Filtering and splitting are optional: a name can go straight to `auto_loader`.

## Names

Each dataset is one file, `all.hdf5` in its repository, and `load_dataset("mp-20")` gives
every one of its structures.

| Name | Kind | Structures | Published files, given back by | Page |
|---|---|---|---|---|
| `perov-5` | inorganic materials | 18,928 | `train`, `val`, `test`: `StandardSplit` | [Perov-5](../datasets/perov-5.md) |
| `carbon-24` | inorganic materials | 10,153 | `train`, `val`, `test`: `StandardSplit` | [Carbon-24](../datasets/carbon-24.md) |
| `mp-20` | inorganic materials | 45,229 | `train`, `val`, `test`: `StandardSplit` | [MP-20](../datasets/mp-20.md) |
| `mpts-52` | inorganic materials | 40,476 | `train`, `val`, `test`: `StandardSplit` | [MPTS-52](../datasets/mpts-52.md) |
| `alex-mp-20` | inorganic materials | 675,204 | `train`, `val`: `StandardSplit` | [Alex-MP-20](../datasets/alex-mp-20.md) |
| `materials-project` | inorganic materials | 271,325 | | [Materials Project](../datasets/materials-project.md) |
| `oqmd` | inorganic materials | 1,407,269 | `unique` (1,259,553): `Unique` | [OQMD](../datasets/oqmd.md) |
| `lematerial` | inorganic materials | 5,335,299 | `unique` (4,927,038): `Unique` | [LeMat-Bulk](../datasets/lematerial.md) |
| `qmof` | MOFs | 20,372 | | [QMOF](../datasets/qmof.md) |
| `core-mof` | MOFs | 19,081 | `asr`, `fsr`: `CoreMofVariant` | [CoRE MOF 2019](../datasets/core-mof.md) |
| `core-mof-2024` | MOFs | 4,488 | `asr`, `fsr`, `ion`, `ncr`: `CoreMofVariant` | [CoRE MOF 2024](../datasets/core-mof-2024.md) |
| `qm9` | molecules | 133,885 | | [QM9](../datasets/qm9.md) |
| `zinc250k` | molecules | 249,427 | | [ZINC250k](../datasets/zinc250k.md) |

- Names are not case sensitive and `_` is accepted for `-`. An unknown name raises a `KeyError`
  listing the valid ones.
- What a dataset was published in, several files, is a property of its structures, and a node
  of a pipeline gives each file back: see [Published files](#published-files). The name of
  such a file, `"mp-20/train"`, raises a `KeyError` which names its node.
- **`core-mof` holds the same MOFs several times**, once per variant: take one with
  `CoreMofVariant` before training on it.
- ZINC20 in 3D and the MOFs of the Cambridge Structural Database are not published: see
  [Datasets to build yourself](../datasets/local.md).

```python
from torchms.data import available_datasets, dataset_url

available_datasets()[:3]         # ['alex-mp-20', 'carbon-24', 'core-mof']
dataset_url("oqmd")
# 'https://huggingface.co/datasets/materials-toolkits/oqmd/resolve/main/all.hdf5'
```

## Loading a dataset

`load_dataset` gives the dataset itself, to read structures by their indices:

```{.python notest}
from torchms.data import load_dataset

dataset = load_dataset("mp-20")           # every structure of mp-20

one = dataset[0]             # a batch of one structure
last = dataset[-1]
batch = dataset[10:42]       # a slice
batch = dataset[[20, 3, 8]]  # a list or a tensor of indices, in any order

len(dataset)                 # number of structures
```

A dataset returns batches of [`Structures`](structures.md), in the order of the indices asked.

### Other files

A local file, a file of any other repository, or another version of a published one:

```{.python notest}
from torchms.data import HDF5Dataset

dataset = HDF5Dataset("my_structures.hdf5")
dataset = HDF5Dataset.from_hub("user/repository", "file.hdf5")
dataset = load_dataset("oqmd", revision="main")      # options of hf_hub_download
```

The files a dataset was published in before stay in its repository, read by
`HDF5Dataset.from_hub("materials-toolkits/mp-20", "train.hdf5")`: they hold the same
structures as the pipelines of [Published files](#published-files).

To make such a file from your own structures, see
[Preprocessing your own data](preprocessing.md).

## Filtering a dataset

A `Filter` keeps the structures which pass its settings. It is given when a dataset is loaded,
or applied to a dataset already loaded:

```{.python notest}
from torchms.data import Filter, load_dataset

dataset = load_dataset("qm9", filter=Filter(equal={"uncharacterized": 0}))
dataset = load_dataset("core-mof", filter=Filter(max_atoms=500, equal={"disorder": 0}))

organic = dataset.filter(Filter(elements=(1, 6, 7, 8)))   # a dataset already loaded
```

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

The result is a dataset of the structures kept, in their order. It is read, split and given to
`auto_loader` like any other.

A filter keeps the same structures wherever the dataset is, and leaves it there: a dataset
read from its file stays one (nothing is copied), a dataset in memory stays in memory, on its
CPU or its GPU.

For a condition a `Filter` cannot express, `dataset.filter` takes any function from
`Structures` to a mask of the structures to keep, and `dataset.subset` the indices themselves:

```{.python notest}
small_cells = dataset.filter(lambda structures: structures.lattice.det().abs() < 100.0)
first = dataset.subset(range(1000))
```

The filter to start from for each dataset is in
[Recommended filters](../datasets/index.md#recommended-filters).

## Splitting a dataset

A split is a pipeline of selections (`torchms.data.selection`): a `Split` node cuts the
dataset at random in parts of the fractions given, and each `Leaf` names a part. `select`
gives the selections of the parts, by name, and `subset` the part of the dataset of each one:

```{.python notest}
from torchms.data import Filter, load_dataset
from torchms.data.selection import Leaf, Split

dataset = load_dataset("qm9", filter=Filter(equal={"uncharacterized": 0}))

split = Split((0.8, 0.1, 0.1), seed=0, children=(Leaf("train"), Leaf("val"), Leaf("test")))
selections = split.select(dataset)

train = selections.subset("train")
val = selections.subset("val")
selections["test"]                     # the indices of the test set
```

- Every structure is in one part and only one.
- The split of a benchmark, the training, validation and test sets of mp-20 for instance, is
  given by `StandardSplit`: see [Published files](#published-files).
- The same seed gives the same split, with the same version of PyTorch.
- Filter first, then split: the indices are positions in the dataset given to `select`, here
  the molecules the filter kept.
- Each part is a dataset: it is read and given to `auto_loader` like any other. It is named
  after its selection: a loader of several parts gives their names in
  `loader.dataset.sources`, `("train_a", "train_b")`, and the source of each structure in
  `structures.source`.

### Keeping a split

`select` keeps the selections in a JSON file: the indices of each part, the pipeline which
made them and the version of its code. The next call reads them from the file and computes
nothing; they are computed again when the code of the pipeline changed.

The file is chosen from the dataset given to `select`, and named after the pipeline: the
digest in its name is a hash of the pipeline, another pipeline (another seed for instance) has
its own file.

| Dataset | File of its selections |
|---|---|
| a file read whole | `mp-20.selections.<digest>.json`, next to the file |
| some rows of a file: filtered, or a subset | `mp-20.rows-<hash>.selections.<digest>.json`, next to the file |
| downloaded from Hugging Face (`load_dataset`) | `selections/<org>--<name>/<commit>/…` in the cache of torchms |
| a file in a directory which cannot be written | `selections/local/<hash of its path>/…` in the cache of torchms |
| held in memory | none: computed at each call |

- The hash of the rows is the one of the rows kept, in their order: the same filter on the
  same file reuses its file, another filter has its own.
- The cache of torchms is `$TORCHMS_CACHE`, `~/.cache/torchms` by default. A dataset of
  Hugging Face has a directory per revision, and cleaning the cache of Hugging Face does not
  remove its selections.
- `cache="file.json"` keeps them in the file given, `cache=False` keeps nothing.
- The file records the number of structures of the dataset: `select` raises an error for a
  dataset of another size, or for a file made by another pipeline.
- The file read alone, `Selections.load(file)`, has the indices only: bind it to its dataset
  to get the parts, `selections.bind(dataset).subset("train")`.

!!! note "Filter in the pipeline, or when loading"
    A filter given to `load_dataset` runs at each call, a `Filter` node of the pipeline is
    computed once and kept with the selections. A file given with `cache=` after a filter must
    be read after the same filter: the size of the dataset is checked, not the filter.

## Published files

Every dataset is one file. What its source published as several files is a property of its
structures, and a node of a pipeline gives each file back:

| Datasets | Property | Values | Node |
|---|---|---|---|
| `perov-5`, `carbon-24`, `mp-20`, `mpts-52` | `split` | 0 `train`, 1 `val`, 2 `test` | `StandardSplit` |
| `alex-mp-20` | `split` | 0 `train`, 1 `val` | `StandardSplit` |
| `oqmd`, `lematerial` | `unique` | 1 for the structure kept among its duplicates, 0 for the others | `Unique` |
| `core-mof` | `variant` | 0 `asr`, 1 `fsr` | `CoreMofVariant` |
| `core-mof-2024` | `variant` | 0 `asr`, 1 `fsr`, 2 `ion`, 3 `ncr` | `CoreMofVariant` |

The nodes are the ones of any pipeline: a filter before them applies to every file, and they
are followed by other nodes. Their selections are kept like the ones of any pipeline (see
[Keeping a split](#keeping-a-split)).

### The split of a benchmark: `StandardSplit`

The training, validation and test sets of perov-5, carbon-24, mp-20, mpts-52 and alex-mp-20,
the ones their results are reported on. A child per part, in their order:

```{.python notest}
from torchms.data import load_dataset
from torchms.data.selection import Leaf, StandardSplit

dataset = load_dataset("mp-20")

split = StandardSplit(children=(Leaf("train"), Leaf("val"), Leaf("test")))
selections = split.select(dataset)

train = selections.subset("train")      # 27,136 structures, the published train.hdf5
test = selections.subset("test")        # 9,046
```

- `alex-mp-20` has no test set: two children, `train` and `val`.
- A structure whose part has no child raises an error, nothing is dropped.
- A filter of the whole dataset filters every part the same way, but the parts are then not
  the ones of the benchmark: results are not comparable with the published ones.
- `StandardSplit` is a `ByProperty` on the property `split`: `ByProperty(name, values)` gives
  each structure to the child of the value of one of its properties, of any dataset.

### Without duplicates: `Unique`

OQMD and LeMat-Bulk hold structures which are the same material computed several times.
`Unique` keeps one of each group, the one of lowest energy per atom (see the pages of
[OQMD](../datasets/oqmd.md) and [LeMat-Bulk](../datasets/lematerial.md) for how a group is
made):

```{.python notest}
from torchms.data import load_dataset
from torchms.data.selection import Leaf, Split, Unique

dataset = load_dataset("lematerial")                 # 5,335,299 structures

unique = Unique(children=(Leaf("unique"),))
dataset_unique = unique.select(dataset).subset("unique")   # 4,927,038

# without duplicates, then split at random: a duplicate is never on both sides
pipeline = Unique(children=(
    Split((0.9, 0.1), seed=0, children=(Leaf("train"), Leaf("val"))),
))
```

### A variant of CoRE MOF: `CoreMofVariant`

The structures of CoRE MOF are cleaned in several ways, each a variant of the same MOF:
`asr` (all solvent removed), `fsr` (free solvent removed) and, for CoRE MOF 2024, `ion` and
`ncr` (not computation-ready). **The file holds a MOF once per variant**: take the variant
you want before anything else.

```{.python notest}
from torchms.data import Filter, load_dataset
from torchms.data.selection import Branch, CoreMofVariant, Leaf

dataset = load_dataset("core-mof", filter=Filter(max_atoms=500))

asr = CoreMofVariant("asr", children=(Leaf("asr"),))
train = asr.select(dataset).subset("asr")

# several variants, each its own selection
both = Branch(children=(
    CoreMofVariant("asr", children=(Leaf("asr"),)),
    CoreMofVariant("fsr", children=(Leaf("fsr"),)),
))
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

The source is the name of a dataset, the path of an HDF5 file, or a dataset, such as a part
given by a pipeline:

```{.python notest}
auto_loader("mp-20", batch_size=128)                   # every structure of a dataset
auto_loader("my_structures.hdf5", batch_size=128)      # a local file
auto_loader(selections.subset("train"), batch_size=128)   # a part, see Splitting a dataset
auto_loader("mp-20", batch_size=128, filter=Filter(max_energy_above_hull=0.0))
```

| Argument | |
|---|---|
| `batch_size` | structures per batch |
| `transform` | [graph transforms](graphs.md#graphs-as-transforms), chained with `Compose` |
| `augment` | [augmentations](augmentation.md), applied before the graphs |
| `filter` | a [`Filter`](#filtering-a-dataset), applied before everything else |
| `shuffle`, `drop_last`, `generator` | as for a `DataLoader` |
| `device` | device of the batches, the GPU by default if there is one |
| `counts`, `epoch` | for a list of sources, see [below](#a-fixed-share-of-each-dataset-in-every-batch) |

### What it chooses

`print(loader.config)` says what was chosen and why:

```text
device cuda, dataset on the GPU, 0 workers
batches of 128, built by 512 on the device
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

## Several datasets, crystals and molecules together

Give a list of sources. The datasets are loaded together in memory and, with `shuffle=True`,
every batch mixes their structures. Here the training set of MP-20 and QM9:

```{.python notest}
from torchms.data import auto_loader, load_dataset
from torchms.data.selection import Leaf, StandardSplit

split = StandardSplit(children=(Leaf("train"), Leaf("val"), Leaf("test")))
mp20 = split.select(load_dataset("mp-20"))

loader = auto_loader(
    [mp20.subset("train"), "qm9"],
    batch_size=128,
    transform=AddRadiusGraph(5.0),
    shuffle=True,
)

for structures in loader:
    crystal = structures.pbc.all(dim=1)       # (128,): False for the molecules
    structures.properties["homo"]             # NaN for the crystals
    structures.source                         # (128,): 0 for the crystals, 1 for qm9
```

- A source is a name, a file, or a dataset: a part given by a pipeline for instance.
- `filter` takes one filter for all the sources, or a list with one per source (`None` for a
  source which is not filtered).
- A batch has the properties of all the datasets, `NaN` for the structures of a dataset
  without them.
- `structures.source` gives the source of each structure, its position in the list, and
  `loader.dataset.sources` their names: `("train", "qm9")`, a part being named after its
  selection. A loss can route
  each structure to the head of its dataset, or take a label from some sources only:
  energies of different functionals are not compared.
- The graph of a molecule has no periodic image: its `edge_shift` is zero. See
  [Periodicity](../design/periodicity.md).
- The datasets are held in memory together: `auto_loader` raises an error if they do not fit.

### A fixed share of each dataset in every batch

With a list alone, the proportions in a batch are the sizes of the datasets: the 27,136
crystals of the training set of MP-20 are drowned in the 249,427 molecules of ZINC250k.
`counts` gives the number of structures of each source in every batch:

```{.python notest}
loader = auto_loader(
    [mp20.subset("train"), "zinc250k"],
    batch_size=128,
    counts=[64, 64],                   # 64 crystals and 64 molecules in every batch
    transform=AddRadiusGraph(5.0),
    shuffle=True,
)
```

- `counts` must sum to `batch_size`. Every batch is full.
- In a batch the structures are grouped by source, in the order of the list: here the 64
  crystals, then the 64 molecules.

`epoch` says when an epoch ends:

| `epoch` | An epoch ends | Here |
|---|---|---|
| `"shortest"`, the default | when a source cannot fill its share any more. No structure is given twice, and with `shuffle=True` the larger source gives other structures at each epoch. | 424 batches: every crystal, 27,136 of the molecules |
| `"longest"` | when every structure of every source has been given. The smaller sources are gone through several times. | 3,898 batches: every molecule, the crystals about nine times |

### Without `auto_loader`

`InMemoryDataset.concat` makes one dataset from several, and `mix` one with a fixed share of
each:

```{.python notest}
from torchms.data import InMemoryDataset, load_dataset, mix

crystals = InMemoryDataset.from_hdf5(mp20.subset("train"))
molecules = InMemoryDataset.from_hdf5(load_dataset("qm9"))

together = InMemoryDataset.concat([crystals, molecules])
for structures in together.batches(128, shuffle=True):
    ...

mixed = mix([crystals, molecules], [64, 64], epoch="shortest")
for structures in mixed.batches(128, shuffle=True):
    ...
```

The source of a structure is kept there too: `structures.source` is the position of its
dataset, and `together.sources` their names, the paths of their files unless
`from_hdf5(..., name="mp-20")` names them. A dataset already combined keeps its sources when
it is combined again: they come after the ones of the datasets before it.
