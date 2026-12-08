# NequIP

`NequIP` is the NequIP-OAM foundation models ([nequip](https://github.com/mir-group/nequip),
MIT, [arXiv:2607.28461](https://doi.org/10.48550/arXiv.2607.28461)), in
`torchms/models/nequip/`: four sizes, S, M, L and XL, trained on OMat24, then fine-tuned on
sAlex and MPtrj. XL, the largest and most accurate, is the default. Its graph has pairs only,
the atoms closer than 6 Å, and its features are equivariant: 320 scalars, 96 vectors and
tensors up to l = 4 per atom. In each of its six layers, an atom
sums over its neighbours the tensor product of their features with the spherical harmonics
of the edge (l ≤ 4), with weights given by a network of the length of the edge; a linear
layer, a self-connection which depends on the element, and a gate follow. The energy of an
atom is linear in the scalars of the last layer, scaled and shifted per element, plus the
repulsion of Ziegler, Biersack and Littmark between the nuclei.

| | |
|---|---|
| Class | `torchms.models.NequIP` |
| Predicts | total energy in eV, one per structure, in double precision |
| Source | [nequip](https://github.com/mir-group/nequip) 0.15.0 and e3nn 0.5.6, the versions of the package |
| License | MIT; weights CC BY 4.0 |
| Paper | [arXiv:2607.28461](https://doi.org/10.48550/arXiv.2607.28461) |
| Weights | `nequip-oam-xl` (default), `nequip-oam-l`, `nequip-oam-m`, `nequip-oam-s`, official (`mir-group/NequIP-OAM-XL:0.1`... of nequip.net, [Zenodo 18775904](https://doi.org/10.5281/zenodo.18775904)) |
| Transform | `AddRadiusGraph(6.0, self_images=True)`, 4.5 Å for S: `NequIP.transform(model.config)` |
| Largest difference with the original | 3.3e-6 eV/atom (XL) to 4.9e-6 (S), in single precision |

```{.python notest}
from torchms.data import LoaderSet, auto_loader
from torchms.models import NequIP

model = NequIP.from_pretrained(device="cuda")
loader = auto_loader("mp-20", LoaderSet(128, transform=NequIP.transform()), device="cuda")

for structures in loader:                  # on the GPU, with the graph built there
    energy = model(structures)             # (128,), eV
```

The other sizes are loaded by name, with the graph of their configuration:

```{.python notest}
small = NequIP.from_pretrained("nequip-oam-s")
transform = NequIP.transform(small.config)   # radius of 4.5 Å
```

| Weights | Layers | Harmonics | Features of a layer | Radius | Parameters |
|---|---|---|---|---|---|
| `nequip-oam-s` | 2 | l ≤ 1, all even | 128x0e+64x1e | 4.5 Å | 0.6 M |
| `nequip-oam-m` | 4 | l ≤ 2 | 128x0e+64x1o+32x2e | 6 Å | 3.2 M |
| `nequip-oam-l` | 6 | l ≤ 3 | 128x0e+64x1o+32x2e+32x3o | 6 Å | 9.6 M |
| `nequip-oam-xl` | 6 | l ≤ 4 | 320x0e+96x1o+64x2e+32x3o+32x4e | 6 Å | 32.1 M |

The sizes are the same network: `config.yaml` has the values of XL, and `variants` what each
other size changes, read by `Config.for_weights` and `NequIP.for_weights`. S declares its
vectors even ("1e"), as if invariant under the inversion: its harmonics have the same values,
and only the paths of its tensor products follow from this parity.
## The rewrite

The modules of `NequIP` are named as nequip names them (`layer0_convnet.conv.linear_1`,
`per_type_energy_scale_shift`...), and their tensors load by name from the package. The
equivariant operations of e3nn, its linear layers, tensor products, gates and Wigner 3j
symbols, are written with torch in [`torchms.models.layers.e3nn`](e3nn.md), each one
compared with e3nn on what it received and returned in the published model.

**The weights are read without nequip and e3nn.** nequip publishes its models as packages of
`torch.package`: a zip of pickles, the storages of their tensors, and the code of nequip and
e3nn their classes come from. Importing the package runs that code.
`torchms.models.estimator.reader.read_package` unpickles the model with every class replaced
by a placeholder, the same restricted unpickler as for [MACE](mace.md), and reads the storages
from the archive; the code of the package is never read. It is tested on packages written by
`torch.package`, one of them a pickle which runs a function when imported as usual. The loading
checks the versions and the elements of the package, the class of every module of the network,
and the representations of each layer.

**Precision as nequip.** The published model computes in single precision. The vectors and
the lengths of the edges, the Bessel functions, the scales and shifts of the energy and the
repulsion are in double precision, then cast as in nequip.

## Comparison with the original

| Against nequip 0.15.0 and e3nn 0.5.6, 40 structures | S | M | L | XL |
|---|---|---|---|---|
| Edges of each structure | identical | identical | identical | identical |
| Largest difference of energy, eV/atom | 4.9e-6 | 4.7e-6 | 4.5e-6 | 3.3e-6 |
| Mean difference of energy, eV/atom | 7.5e-7 | 6.7e-7 | 6.3e-7 | 6.3e-7 |
| Rewrite in double precision against nequip, eV/atom | 6.7e-6 | 5.8e-6 | 5.3e-6 | 3.6e-6 |

For XL, the features after each of the six layers of the first structure are within 1e-5 of
their largest value, and each e3nn layer of its second and last layers within 1e-5 of its
largest output. The difference is the rounding of single precision: the rewrite in double
precision (`model.double()`) is as far from nequip as the rewrite in single precision. The
package of L was written by nequip 0.14.0, on a GPU: nequip itself needs its storages mapped to
the CPU to load it on a computer without GPU, which the reference script does; the rewrite
does not read the code of the package and loads it anywhere.
The energy is invariant to the permutations of the atoms, the rotations of the lattice and the
changes of its basis, tested with random weights and with the pretrained ones, and extensive,
tested with random weights. Each layer of `torchms.models.layers.e3nn` is also tested to be
equivariant.

## Behaviours kept from nequip

- The weights of a tensor product on an edge come from a network of 8 Bessel functions of
  the length, times a polynomial cutoff, times 0.1745 (`edge_factor`).
- The features are multiplied by 1 / sqrt of the mean number of neighbours before the tensor
  product, not after the sum over the neighbours.
- The repulsion of an edge goes half to each of its atoms, times the cutoff of the edge, and is
  added after the scale and shift of the energy.
- The first layer has no self-connection.

## Limits

- Forces, stress and virials, the GPU kernels of OpenEquivariance and cuEquivariance, the
  ghost atoms of LAMMPS, compilation and training are not included.
- The largest tensors are the messages of the edges, the tensor products before the sum over
  the neighbours (18848 values per edge from the second layer on): about 7 MB per atom for a
  crystal of 46 neighbours per atom, 1.6 GB for a supercell of 216 atoms of zincblende.
- The four NequIP-OAM models are ported; the NequIP-MP-L model, trained on MPtrj alone, and the
  Allegro models, another network, are not.
