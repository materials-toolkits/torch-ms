# e3nn layers

`torchms.models.layers.e3nn` has the equivariant operations of
[e3nn](https://github.com/e3nn/e3nn) (MIT) which pretrained models use, written with torch
alone, so that a model trained with e3nn loads its weights as they are.

| Name | What it does |
|---|---|
| `Irrep`, `Irreps` | representations of O(3), a degree and a parity, repeated: `Irreps.parse("32x0e+8x1o")` |
| `wigner_3j` | the Wigner 3j symbols of e3nn, which couple two representations into a third |
| `Linear` | mixes the channels of each representation, normalized by the number of inputs |
| `TensorProduct` | couples two features with the Wigner 3j symbols, along paths "uvu" (the channels of the first input kept) or "uvw" (all mixed) |
| `Gate` | activates the scalars, and multiplies each other representation by an activated scalar |

```python
import torch
from torchms.models.layers.e3nn import Irreps, Linear

irreps = Irreps.parse("4x0e+2x1o")
linear = Linear(irreps, Irreps.parse("3x0e+1x1o"))

linear(torch.randn(5, irreps.dim)).shape    # torch.Size([5, 6])
```

The values of a representation of degree l are in the order of the spherical harmonics of
e3nn, `spherical_harmonics` of [the bases](bases.md); the Wigner 3j symbols are computed from
the Clebsch-Gordan coefficients of `clebsch_gordan`, in double precision. The weights of a
layer are one flat vector laid out as e3nn lays it out, and the normalizations are the
default ones of e3nn 0.5.6, "component" and "element".

The symbols and the harmonics are compared with e3nn up to l = 4, and each layer of
[NequIP](nequip.md) with the e3nn layer it replaces, on what that one received and returned
in the published model. Each layer is also tested to be equivariant with random weights.
Only what the pretrained models use is written: the other connection modes of the tensor
products and the other normalizations of e3nn are not.
