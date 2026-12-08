# Carbon-24

Carbon structures with 6 to 24 atoms per cell, as released with CDVAE. The original data comes
from the AIRSS carbon data of C. J. Pickard (2020).

| Part, `split` | Structures |
|---|---|
| `train`, 0 | 6,091 |
| `val`, 1 | 2,032 |
| `test`, 2 | 2,030 |
| total | 10,153 |

```{.python notest}
from torchms.data import LoaderSet, Source, auto_loader
from torchms.data.selection import Leaf, StandardSplit

# the published split, selected from the name: every structure is in one file
split = StandardSplit(children=(Leaf("train"), Leaf("val"), Leaf("test")))
train, val, test = auto_loader(
    Source("carbon-24", split),
    [
        LoaderSet(128, parts=["carbon-24/train"], shuffle=True),
        LoaderSet(512, parts=["carbon-24/val"]),
        LoaderSet(512, parts=["carbon-24/test"]),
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
| `total_energy` | `energy_per_atom` × number of atoms | eV |
| others | – | `NaN` |

The total energy is stored in 32 bits: the energy per atom recovered from it is accurate to
about 1e-5 eV/atom.

!!! warning "Energy scale"
    Energies are around -154 eV/atom. Carbon is at -9.2 eV/atom in LeMat-Bulk: the two
    are computed differently and cannot be compared, and the energy estimator of
    [Energy above the hull](../guide/energy.md) is not on the scale of this dataset.

## Filters

**No filter is needed**: every structure has its total energy, 6 to 24 atoms, and only carbon.

The recommended filter is none: the published split as it is, see above.

A filter on the number of atoms, `Filter(max_atoms=12)` for instance, is the only one which
selects something here: the three other labels are `NaN` for every structure.

See [Keeping structures](../guide/datasets.md#keeping-structures-keep-and-conditions) for every setting.

## Source and checks

- `https://github.com/txie-93/cdvae/tree/main/data/carbon_24`
- Built by `scripts/build_cdvae.py`, with the same checks as [Perov-5](perov-5.md).
- Repository: [materials-toolkits/carbon-24](https://huggingface.co/datasets/materials-toolkits/carbon-24)
