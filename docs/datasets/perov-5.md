# Perov-5

Perovskites with 5 atoms per cell, as released with CDVAE. The original data comes from
Castelli et al. (2012).

| Part, `split` | Structures |
|---|---|
| `train`, 0 | 11,356 |
| `val`, 1 | 3,787 |
| `test`, 2 | 3,785 |
| total | 18,928 |

```{.python notest}
from torchms.data import LoaderSet, Source, auto_loader
from torchms.data.selection import Leaf, StandardSplit

# the published split, selected from the name: every structure is in one file
split = StandardSplit(children=(Leaf("train"), Leaf("val"), Leaf("test")))
train, val, test = auto_loader(
    Source("perov-5", split),
    [
        LoaderSet(128, parts=["perov-5/train"], shuffle=True),
        LoaderSet(512, parts=["perov-5/val"]),
        LoaderSet(512, parts=["perov-5/test"]),
    ],
)
```

The dataset is one file: each structure has the property `split`, the part its source put it
in, 0 for `train`, 1 for `val` and 2 for `test`. `StandardSplit` gives the parts back, see
[Published files](../guide/datasets.md#published-files). The files of the parts,
`train.hdf5`, `val.hdf5`, `test.hdf5`, stay in the repository.

## Labels

| Field | Source column | Note |
|---|---|---|
| `formation_energy_per_atom` | `heat_ref` | heat of formation, copied unchanged |
| `band_gap` | `ind_gap` | indirect band gap, copied unchanged |
| `total_energy`, `energy_above_hull` | – | `NaN` |

The source has two heats of formation (`heat_all`, `heat_ref`) and two gaps (`dir_gap`,
`ind_gap`). `heat_ref` is the one used by CDVAE; the indirect gap is the smallest one.
`heat_all` and `dir_gap` are not stored.

!!! note "Units"
    Values are copied from the source without conversion. They are consistent with eV/atom
    and eV, but this was not checked against the original publication.

## Filters

**No filter is needed**: every structure has its two labels and 5 atoms.

The recommended filter is none: the published split as it is, see above.

| Filter | Keeps, of `train` / `val` / `test` |
|---|---|
| none | 11,356 / 3,787 / 3,785 |
| `Filter(minimum={"band_gap": 1e-6})`, the perovskites with a gap | 441 / 143 / 151 |
| `Filter(maximum={"formation_energy_per_atom": 0.0})`, a negative heat of formation | 37 / 15 / 22 |

Most perovskites of this dataset are metals with a positive heat of formation: the two filters
above keep very little, and are there to study these structures, not to train on them.

See [Keeping structures](../guide/datasets.md#keeping-structures-keep-and-conditions) for every setting.

## Source and checks

- `https://github.com/txie-93/cdvae/tree/main/data/perov_5`
- Built by `scripts/build_cdvae.py`. Same number of rows as the source, labels equal to their
  column row by row, 300 structures per split compared with pymatgen.
- Repository: [materials-toolkits/perov-5](https://huggingface.co/datasets/materials-toolkits/perov-5)
