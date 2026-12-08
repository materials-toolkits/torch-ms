# M3GNet

`M3GNet` is the M3GNet potential `M3GNet-PES-MatPES-PBE-2025.2`
([matgl](https://github.com/materialsvirtuallab/matgl), BSD 3-Clause,
[arXiv:2202.02450](https://arxiv.org/abs/2202.02450)), in `torchms/models/m3gnet/`. Atoms closer
than 5 Å are bonded; a bond is updated from the angles it forms with the other bonds of its
atom of at most 4 Å (`triplets` with a mask), in a basis of spherical Bessel functions and
spherical harmonics. matgl builds these functions with sympy; they are computed here with
torch, their roots included. Forces and stress are not included.

| | |
|---|---|
| Class | `torchms.models.M3GNet` |
| Predicts | total energy in eV, one per structure, in double precision |
| Source | [matgl](https://github.com/materialsvirtuallab/matgl) 4.1.0 |
| License | BSD 3-Clause |
| Paper | [arXiv:2202.02450](https://arxiv.org/abs/2202.02450) |
| Weights | `m3gnet-matpes-pbe-2025.2`, official |
| Transform | `AddRadiusGraph(5.0, self_images=True)`, `AddTriplets(radius=4.0)` |
| Largest difference with the original | 1.6e-6 eV/atom |

```{.python notest}
from torchms.data import LoaderSet, auto_loader
from torchms.models import M3GNet

model = M3GNet.from_pretrained(device="cuda")
loader = auto_loader("mp-20", LoaderSet(128, transform=M3GNet.transform()), device="cuda")

for structures in loader:                  # on the GPU, with the graph built there
    energy = model(structures)             # (128,), eV
```

## Comparison with the original

| Against matgl 4.1.0, 40 structures | |
|---|---|
| Edges and angles of each structure (128,348 angles) | identical |
| Roots of the spherical Bessel functions | identical |
| Largest difference of energy | 1.6e-6 eV/atom |
| Mean difference of energy | 4.6e-7 eV/atom |

The model knows 89 elements, H to Bi and Ac to Pu: a structure with another element raises an
error.
