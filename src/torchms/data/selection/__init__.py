"""Named selections of the structures of a dataset, made by a pipeline of nodes.

A selection is a set of structures of a dataset: the indices of its structures,
in ascending order. A pipeline makes several named selections in one call.

A pipeline is made of nodes, each one a step of the selections below it: a
node is given a selection and gives each of its children a part of it. Its
method assign says which children each structure goes to, as one mask per
child; a structure can go to several children or to none. A node reads its
selection batch by batch with a DataLoader, and assign is given the
structures of each batch.

The nodes are:

* Filter: one child, the structures which pass a condition (mask);
* Branch: the whole selection to every child, without reading it;
* Split: a random part of the selection to each child, in given fractions,
  without reading it: training, validation and test sets for instance;
* ByProperty: each structure to the child of the value of one of its
  properties;
* StandardSplit, Unique, CoreMofVariant: the files a dataset was published
  in, by a property of its structures (see "Published files" below);
* Leaf: no child, names the selection given to it, which Node.select returns.

A new behaviour is a subclass of Node or of Filter, with its own assign.

```python
pipeline = SomeFilter(children=(
    Branch(children=(
        Leaf("filtered"),
        Split((0.8, 0.1, 0.1), children=(Leaf("train"), Leaf("val"), Leaf("test"))),
    )),
))

# kept in mp-20.selections.<digest>.json, next to mp-20.hdf5
selections = pipeline.select(HDF5Dataset("mp-20.hdf5"))
selections["train"]         # indices of structures of the dataset
selections.subset("train")  # the part of the dataset, named "train"
loader = auto_loader(selections.subset("train"), batch_size=128)
```

Published files: every published dataset is one file. What was published as
several files is a property of its structures, which a node gives back:

| Datasets | Property | Node |
|---|---|---|
| perov-5, carbon-24, mp-20, mpts-52, alex-mp-20 | split | StandardSplit |
| lematerial, oqmd | unique | Unique |
| core-mof, core-mof-2024 | variant | CoreMofVariant |

The published split of mp-20, after the same filter for every part:

```python
dataset = load_dataset("mp-20")
pipeline = MaxAtoms(12, children=(
    StandardSplit(children=(Leaf("train"), Leaf("val"), Leaf("test"))),
))
```

The pipeline is computed node by node: a node goes through all the structures
of its selection before its children are computed. The structures are read as
auto_loader reads them (see LoaderConfig): the dataset is put once on the GPU
or in RAM if it fits there, read from its file by workers otherwise.

Composition of indices: every selection holds positions in the dataset given
to Node.select. assign only gives masks, one column per structure of the
selection of the node in its order; Node.evaluate turns them into positions in
the selection and composes them with it, as indices[local]. A node never sees
nor composes indices, so a node deep in the pipeline is written as if it were
given a whole dataset.

The selections of a pipeline are kept in a JSON file of their own, next to the
file of the dataset by default: mp-20.selections.<digest>.json, where the
digest is a hash of the routes of the pipeline (see Node.routes, Node.digest).
Some rows of a file, a filtered dataset, have a file of their rows, a dataset
of Hugging Face has its files in the cache of torchms, and a dataset in memory
none: see Selections.default_file.
Pipelines switched between experiments have files of their own, and a
pipeline which changes gets a new file. The file is saved with the pipeline
and the version of its code (see Node.code): the selections are computed again
when the code changed, a commit or a change not committed yet.

A pipeline is saved to a YAML file and loaded from it (Node.save, Node.load).
Each node is written as the import path of its class, with its settings and
its children; a leaf is written as its name:

```yaml
myproject.nodes.MaxAtoms:
  max_atoms: 20
  children:
    - torchms.data.selection.node.Branch:
        children:
          - filtered
          - torchms.data.selection.split.Split:
              fractions: [0.8, 0.1, 0.1]
              seed: 0
              children: [train, val, test]
```

The path of a class exported by this package, torchms.data.selection.Split
for instance, is loaded as well. Loading a pipeline imports the modules it
names: load trusted files only.

The modules of the package:

* node: Node, the base of the nodes, with Leaf, Branch and Filter;
* split: Split;
* property: ByProperty;
* published: StandardSplit, Unique, CoreMofVariant;
* selections: Selection and Selections, the selections and their file.
"""

from torchms.data.selection.node import Branch, Filter, Leaf, Node
from torchms.data.selection.property import ByProperty
from torchms.data.selection.published import CoreMofVariant, StandardSplit, Unique
from torchms.data.selection.selections import Selection, Selections
from torchms.data.selection.split import Split

__all__ = [
    "Branch",
    "ByProperty",
    "CoreMofVariant",
    "Filter",
    "Leaf",
    "Node",
    "Selection",
    "Selections",
    "Split",
    "StandardSplit",
    "Unique",
]
