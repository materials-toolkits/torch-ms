# Your own structures

torchms trains on an HDF5 file, or on structures held in memory. Your own CIF or VASP files
are converted to one once, then loaded, selected and given to `auto_loader` like a published
dataset:

```
CIF or VASP files  →  an HDF5 file  →  load_dataset("mine.hdf5", select=pipeline)  →  auto_loader
```

| Your structures | Converted by | Section |
|---|---|---|
| a folder of CIF files, one or more structures each | `CifDataset("cifs/")`, written by `HDF5Dataset.from_structures` | [A folder of CIF files](#a-folder-of-cif-files) |
| POSCAR or CONTCAR files of VASP | `VaspDataset("calculations/")`, written the same way | [VASP files](#vasp-files) |
| one large CIF file, with a data block per structure | the command `preprocessing` | [One large CIF file](#one-large-cif-file) |
| structures built in Python, without file | `InMemoryDataset(Structures.collate(...))` | [In memory, without file](#in-memory-without-file) |

## Why a file

`CifDataset` and `VaspDataset` are datasets of PyTorch, but they parse a file at each read.
`load_dataset`, `dataset.select` and `auto_loader` refuse them, with the conversion in the
error, for three reasons:

- **Parsing is the slow part.** A pipeline reads every structure, a loader reads them again at
  each epoch: from the files, each epoch would parse them all again. Written once, they are
  parsed once.
- **The selections are kept next to the file.** A pipeline keeps its selections in
  `mine.selections.<digest>.json`, next to the HDF5 file, with its number of structures. A
  folder has no such file, and a file of the folder changed would leave the selections wrong
  without a word.
- **The loader chooses where the dataset lives.** On the GPU, in RAM or read from its file by
  workers, see [What it chooses](datasets.md#what-it-chooses): this needs an HDF5 file or
  structures in memory.

## A folder of CIF files

```python
from torch.utils.data import DataLoader

from torchms.data import CifDataset, HDF5Dataset, auto_loader, load_dataset
from torchms.data.loader import Output, Part, Split

# 1. every *.cif of the folder, not of its subfolders, parsed once in 4 processes
cifs = CifDataset("cifs/")
HDF5Dataset.from_structures("mine.hdf5", DataLoader(cifs, batch_size=256, num_workers=4))

# 2. selected, then loaded, as a published dataset
split = Split(Part(Output("train"), 0.8), Part(Output("val"), 0.2), seed=0)
outputs = load_dataset("mine.hdf5", select=split)
train = auto_loader(outputs["train"], batch_size=128, shuffle=True)
```

- A file is read as `parse_cif` reads it (see [Reading CIF](structures.md#reading-cif)): a
  structure per data block, of any space group. A file of several blocks gives several
  structures, `len(cifs)` is the number of files.
- The `DataLoader` only parses in parallel: its batches are written in the order of the files,
  sorted by name. `HDF5Dataset.from_structures("mine.hdf5", cifs)` does the same in one
  process.
- A file which cannot be read stops the conversion with its error. The command
  [`preprocessing`](#one-large-cif-file) skips such blocks instead, with a warning.

Labels are read from these tags of a block when present, `NaN` otherwise:

| Tag | Field | Unit |
|---|---|---|
| `_energy_total` | `total_energy` | eV |
| `_formation_energy_per_atom` | `formation_energy_per_atom` | eV/atom |
| `_energy_above_hull` | `energy_above_hull` | eV/atom |
| `_band_gap` | `band_gap` | eV |

Numbers must be in fixed-point notation (`0.00001`, not `1e-05`). Other labels are added as
for VASP files, below.

## VASP files

```python
from torch.utils.data import DataLoader

from torchms.data import HDF5Dataset, VaspDataset

# POSCAR*, CONTCAR*, *.vasp and *.poscar, in the folder and all its subfolders
calculations = VaspDataset("calculations/")
HDF5Dataset.from_structures("relaxed.hdf5", DataLoader(calculations, batch_size=256))
```

- `calculations.files` lists the files read, sorted: the order of the structures in the HDF5
  file. `VaspDataset(folder, patterns=("CONTCAR",))` reads only the relaxed structures.
- VASP 5 and 6 files name their elements. The ones of VASP 4 do not: give them,
  `VaspDataset(folder, species=["Na", "Cl"])`.
- **POSCAR and CONTCAR files hold no energy**: it is in the OUTCAR or the `vasprun.xml` of
  the calculation. Read it with the tool of your choice, then give it to the structures before
  they are written:

```python
import dataclasses

import torch

from torchms.data import HDF5Dataset, Structures, VaspDataset

calculations = VaspDataset("calculations/", patterns=("CONTCAR",))
structures = Structures.collate([calculations[i] for i in range(len(calculations))])

# one energy per file of calculations.files, read from its OUTCAR (ase.io.read, ...)
energies = torch.tensor([-6.81, -6.86, -6.83])
structures = dataclasses.replace(
    structures,
    total_energy=energies,                                # one of the four labels
    properties={"magnetic_moment": torch.zeros(3)},       # any other, by name
)
HDF5Dataset.from_structures("relaxed.hdf5", structures)
```

The four labels a model or a filter reads are `total_energy`, `formation_energy_per_atom`,
`energy_above_hull` and `band_gap`; any other is a named property, read by
`structures.properties["magnetic_moment"]` and by a `Filter(maximum={"magnetic_moment": 1.0})`.

## In memory, without file

Structures built in Python, or a few hundred files parsed in a second, need no file:

```python
from pathlib import Path

from torchms.data import InMemoryDataset, Structures, auto_loader, parse_cif
from torchms.data.loader import Output, Part, Split

texts = [path.read_text() for path in sorted(Path("cifs").glob("*.cif"))]
dataset = InMemoryDataset(Structures.collate([parse_cif(text) for text in texts]))

split = Split(Part(Output("train"), 0.8), Part(Output("val"), 0.2), seed=0)
outputs = dataset.select(split, cache="mine.selections.json")
train = auto_loader(outputs["train"], batch_size=128, shuffle=True)
```

A dataset in memory has no file to keep its selections next to: without `cache`, they are
computed again at each call. With it, the file given keeps them, and is checked against the
number of structures. `HDF5Dataset.from_structures("mine.hdf5", dataset.structures)` writes
the dataset when it is worth keeping.

## One large CIF file

```bash
uv run preprocessing structures.cif structures.hdf5
```

For a CIF file of thousands to millions of data blocks, the output of the converters below
for instance: the command reads it in chunks, in parallel, without holding it in memory. The
labels are the ones of [the table above](#a-folder-of-cif-files). A block which cannot be
read is skipped with a warning.

### Filters

```bash
uv run preprocessing structures.cif filtered.hdf5 \
    --max-atoms 64 \
    --exclude-elements He Ne Ar Kr Xe \
    --max-energy-above-hull 0.1
```

`--max-energy-above-hull 0` keeps stable structures, `0.1` stable and meta-stable ones;
structures without energy above the hull are dropped by this filter. From Python, any function
returning a mask of the structures to keep can be used, and `Filter` has more settings than the
command line: see [Keeping structures](datasets.md#keeping-structures-keep-and-conditions). The same filter can
be given when a dataset is loaded instead, which keeps the file complete:

```python
from torchms.data.filters import Filter
from torchms.data.preprocessing import Preprocessing, preprocessing

preprocessing(
    Preprocessing(
        source="structures.cif",
        destination="filtered.hdf5",
        filter=Filter(max_atoms=64, exclude_elements=(2, 10, 18, 36, 54)),
    )
)
```

### Speed and order

`--num-workers 4` parses in parallel. Structures are then **not** written in the order of the
CIF file; keep the default single process when the order matters, for example to match the
rows of the source.

### Writing the CIF file

`scripts/_cif_writer.py` writes blocks in the expected format:

```{.python notest}
from _cif_writer import write_block

with open("structures.cif", "w") as fp:
    write_block(fp, "my-id", lattice, fractional, ["Na", "Cl"], total_energy=-7.5)
```

Converters exist for the sources of the published datasets:

| Script | Source |
|---|---|
| `csv_to_cif.py` | CSV with a CIF column: MP-20, Carbon-24, Perov-5, MPTS-52, Alex-MP-20 |
| `materials_project_to_cif.py` | summary collection of the Materials Project open data |
| `oqmd_extract.py`, `oqmd_to_cif.py` | SQL dump of OQMD, without MySQL server |
| `lematerial_to_cif.py` | LeMat-Bulk on Hugging Face |

## Rebuilding the published datasets

Each build script downloads the source, converts it, and **checks every structure of the
result against the source** before finishing.

```bash
uv run python scripts/build_cdvae.py datasets              # Perov-5, Carbon-24, MP-20
uv run python scripts/build_materials_project.py datasets
uv run python scripts/build_oqmd.py datasets               # 21 GB download
uv run python scripts/build_oqmd.py datasets --unique
uv run python scripts/build_lematerial.py datasets
uv run python scripts/build_lematerial.py datasets --unique
uv run python scripts/build_lematerial.py datasets --hull
uv run python scripts/build_energy_correction.py datasets  # energy estimator
uv run python scripts/validate_energy.py datasets
```

## Publishing

```bash
hf upload user/repository structures.hdf5 --repo-type dataset
```

then `HDF5Dataset.from_hub("user/repository", "structures.hdf5")`.
