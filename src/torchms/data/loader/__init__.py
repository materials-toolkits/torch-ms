"""From a dataset to its batches: pipelines of selections, and auto_loader.

A pipeline of nodes says which structures of a dataset are used and how they
are split: dataset.select(pipeline) gives its outputs, each one a dataset.
auto_loader gives the batches of datasets, loaded the fastest way the
hardware allows.

Named selections
----------------

A selection is a set of structures of a dataset: the indices of its structures,
in ascending order. A pipeline makes several named selections in one call,
one per Output node, and keeps them. dataset.select gives the dataset of each
one, and load_dataset(..., select=pipeline) does the same from a published
dataset by its name or from a file.

```python
from torchms.data import Filter, auto_loader, load_dataset
from torchms.data.loader import Keep, Output, Split, Unique

pipeline = Keep(
    Unique(
        Split(Output("train"), Output("val"), Output("test"), ratios=(0.8, 0.1, 0.1))
    ),
    Filter(max_atoms=64),
)

# computed once, then read from the file of the selections
outputs = load_dataset("lematerial", select=pipeline)
outputs["train"]              # a dataset: a subset of lematerial
outputs.indices("train")      # its indices in lematerial
train = auto_loader(outputs["train"], batch_size=128, shuffle=True)
val = auto_loader(outputs["val"], batch_size=512)
```

A pipeline is made of nodes, each one a step of the selections below it: a
node is given a selection and gives each of its children a part of it. Its
method assign says which children each structure goes to, as one mask per
child; a structure can go to several children or to none. A node reads its
selection batch by batch with a DataLoader, and assign is given the
structures of each batch.

The nodes are:

* Keep: one child, the structures which pass a condition;
* Branch: the whole selection to every child, without reading it;
* Split: a random part of the selection to each child, in given ratios,
  without reading it: training, validation and test sets for instance;
* ByProperty: each structure to the child of the value of one of its
  properties;
* BySource: each structure to the child of the dataset it comes from, in a
  pipeline on several datasets (see "Several datasets" below);
* StandardSplit, Unique, CoreMofVariant: the published files of a dataset
  (see "Published files" below);
* Output: no child, names the selection given to it, which dataset.select
  gives as a dataset. Outputs of the same name are one selection: the
  structures which reach any of them, each one once.

Conditions and nodes: what Keep keeps is a condition, a frozen dataclass
called on the structures of a batch which gives the mask of the structures
kept: Filter of torchms.data, or one of your own (see torchms.data.filters).
A node of another kind, which gives parts to several children, is a subclass
of Node with its own assign.

Several datasets: load_dataset(["lematerial", "mp-20"], select=pipeline) is
one pipeline on both, one dataset of their structures read from their files
(HDF5Dataset.concat). BySource cuts it by dataset, and an output of both, two
Outputs of the same name below the cases, is one dataset: one share of the
batches of auto_loader, where Structures.source still says the dataset of
each structure, named by loader.sources.

```python
pipeline = BySource(
    Case(Keep(Output("train"), Filter(max_atoms=16)), "lematerial"),
    Case(StandardSplit(Output("train"), Output("val"), Output("test")), "mp-20"),
)
crystals = load_dataset(["lematerial", "mp-20"], select=pipeline)
# both datasets together half of every batch, qm9 the other half
train = auto_loader(crystals["train"], "qm9", batch_size=128, shares=(0.5, 0.5))
```

Published files: every published dataset is one file. What was published as
several files is a property of its structures, which a node gives back:

| Datasets | Property | Node |
|---|---|---|
| perov-5, carbon-24, mp-20, mpts-52, alex-mp-20 | split | StandardSplit(...) |
| lematerial, oqmd | unique | Unique(child) |
| core-mof, core-mof-2024 | variant | CoreMofVariant(child, "fsr") |

The published split of mp-20, after the same filter for every part:

```python
pipeline = Keep(
    StandardSplit(Output("train"), Output("val"), Output("test")), Filter(max_atoms=12)
)
outputs = load_dataset("mp-20", select=pipeline)
```

The pipeline is computed node by node: a node goes through all the structures
of its selection before its children are computed. The structures are read as
auto_loader reads them (see LoaderConfig): the dataset is put once on the GPU
or in RAM if it fits there, read from its file by workers otherwise.

Composition of indices: every selection holds positions in the dataset
selected. assign only gives masks, one column per structure of the
selection of the node in its order; Node.evaluate turns them into positions in
the selection and composes them with it, as indices[local]. A node never sees
nor composes indices, so a node deep in the pipeline is written as if it were
given a whole dataset.

The selections of a pipeline are kept in a JSON file of their own:
mp-20.selections.<digest>.json, where the digest is a hash of the routes of
the pipeline (see Node.routes, Node.digest). A published dataset has its
files in the cache of torchms, a file has them next to it, some rows of a
file a file of their rows, and a dataset in memory none: see
Selections.default_file. Pipelines switched between experiments have files of
their own, and a pipeline which changes gets a new file. The file is saved
with the pipeline and the version of its code, the code of its conditions
included (see Node.code): the selections are computed again when the file
of one of these modules changed.

A pipeline is saved to a YAML file and loaded from it (Node.save, Node.load).
Each node is written as the import path of its class, with its settings then
its children as its constructor takes them (child, nodes or cases), a
condition as the import path of its class with the settings which differ from
their defaults, and an output as its name:

```yaml
torchms.data.loader.node.Keep:
  condition:
    torchms.data.filters.Filter:
      max_atoms: 20
  child:
    torchms.data.loader.node.Branch:
      nodes:
        - filtered
        - torchms.data.loader.split.Split:
            ratios: [0.8, 0.1, 0.1]
            seed: 0
            nodes: [train, val, test]
```

The path of a class exported by this package, torchms.data.loader.Split
for instance, is loaded as well. Loading a pipeline imports the modules it
names: load trusted files only.

Loaders
-------

auto_loader takes datasets and makes one loader: see torchms.data.loader.auto.
Several datasets are one after the other, or mixed in fixed shares of every
batch, auto_loader(a, b, batch_size=128, shares=(0.5, 0.5)). It detects the
hardware (hardware), chooses where the datasets live and the size of the
batches the graphs are built on (config), and gives the batches on the device
with their graphs (on_device).

The modules of the package:

* node: Node, the base of the nodes, with Output, Branch and Keep;
* split: Split;
* property: ByProperty and BySource, and StandardSplit, Unique and
  CoreMofVariant;
* selections: Selection and Selections, the selections and their file, the
  routes of a selection by the outputs of its name;
* outputs: Outputs, the outputs of a pipeline as datasets;
* auto: auto_loader and AutoLoader;
* data_config: DataConfig, the datasets and the loaders of a training in one
  YAML file;
* config: LoaderConfig, how a dataset is loaded, and the rules choosing it;
* hardware: Hardware, the CPU cores, the RAM and the GPU detected;
* on_device: OnDevice, a loader whose batches are moved to a device and
  transformed there.
"""

from torchms.data.loader.auto import AutoLoader, auto_loader
from torchms.data.loader.config import LoaderConfig
from torchms.data.loader.data_config import (
    DataConfig,
    DatasetConfig,
    LoaderSettings,
    Take,
)
from torchms.data.loader.hardware import Hardware, detect_hardware
from torchms.data.loader.node import Branch, Keep, Node, Output
from torchms.data.loader.on_device import OnDevice
from torchms.data.loader.outputs import Outputs
from torchms.data.loader.property import (
    ByProperty,
    BySource,
    Case,
    CoreMofVariant,
    StandardSplit,
    Unique,
)
from torchms.data.loader.selections import Selection, Selections
from torchms.data.loader.split import Split

__all__ = [
    "AutoLoader",
    "Branch",
    "ByProperty",
    "BySource",
    "Case",
    "CoreMofVariant",
    "DataConfig",
    "DatasetConfig",
    "Hardware",
    "Keep",
    "LoaderConfig",
    "LoaderSettings",
    "Node",
    "OnDevice",
    "Output",
    "Outputs",
    "Selection",
    "Selections",
    "Split",
    "StandardSplit",
    "Take",
    "Unique",
    "auto_loader",
    "detect_hardware",
]
