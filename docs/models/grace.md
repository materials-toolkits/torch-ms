# GRACE

`GRACE` is GRACE-2L-OAM-L, the graph atomic cluster expansion with two layers
([tensorpotential](https://github.com/ICAMS/grace-tensorpotential) of ICAMS, **Academic
Software Licence**, [Phys. Rev. X 14, 021036](https://doi.org/10.1103/PhysRevX.14.021036)), in
`torchms/models/grace/`. Upstream it is called GRACE-2L-OMAT-large-ft-AM: trained on OMat24,
then fine-tuned on sAlex and MPtrj. Its graph has pairs only, the atoms closer than 6 Å. In
each layer an atom sums over its neighbours a radial function times the spherical harmonics
of the direction (l ≤ 4) times a feature of the neighbour: its element in the first layer, the
equivariant features of the first layer in the second one. Products of up to four of these
sums are coupled with Clebsch-Gordan coefficients and reduced linearly to fewer channels;
the invariants of both layers give the energy of each atom through a small network.

| | |
|---|---|
| Class | `torchms.models.GRACE` |
| Predicts | total energy in eV, one per structure, in double precision |
| Source | [tensorpotential](https://github.com/ICAMS/grace-tensorpotential) 0.6.2.2, commit `52e6145` |
| License | **Academic Software Licence**: academic, non-commercial use only, see below |
| Paper | [Phys. Rev. X 14, 021036](https://doi.org/10.1103/PhysRevX.14.021036) |
| Weights | `grace-2l-oam-l`, official (checkpoint of TensorFlow, Hugging Face `AMS-ICAMS-RUB/grace-foundation-models`, revision `9b5fcdf`) |
| Transform | `AddRadiusGraph(6.0, self_images=True)` |
| Largest difference with the original | 2.2e-10 eV/atom, in double precision |

```{.python notest}
from torchms.data import LoaderSet, auto_loader
from torchms.models import GRACE

model = GRACE.from_pretrained(device="cuda")
loader = auto_loader("mp-20", LoaderSet(128, transform=GRACE.transform()), device="cuda")

for structures in loader:                  # on the GPU, with the graph built there
    energy = model(structures)             # (128,), eV
```

**License.** tensorpotential and the weights of GRACE are under the Academic Software
Licence (ASL) of ACEworks GmbH: use is allowed for academic, non-commercial purposes only,
and the licence is reciprocal, like the GPL v2. The code of `torchms/models/grace/` is derived
from tensorpotential and is distributed under the ASL, whose text is
`torchms/models/grace/LICENSE`; it cannot be relicensed with the rest of torchms. Commercial
use needs a licence from ACEworks GmbH. The shared code it uses, the reader of checkpoints of
TensorFlow and the spherical harmonics and Clebsch-Gordan coefficients of
`torchms.models.layers.basis`, was written from their formats and from the standard formulas,
not from tensorpotential.

## The rewrite

The modules of `GRACE` are named after the instructions of tensorpotential: `R`, `A`, `A1`,
`AA`, `I1`, `rho`, `YI`, `B`, `I2`... Their parameters are the variables of the checkpoint, which
load by name: `model/instructions/A/lin_transform/w` is `A.lin_transform.w`.

| Instructions | Here | What it does |
|---|---|---|
| `RadialBasis` | `chebyshev_basis` | Chebyshev polynomials of the distance times the polynomial cutoff of power 16 |
| `R`, `R1` | `RadialFunctions` | network of the basis, one function per channel and degree |
| `Y` | `real_spherical_harmonics` | real harmonics up to l = 4, z as polar axis, of norm 2l+1 |
| `A`, `B0` | `SingleParticleBasis` | sum over the neighbours of R Y times the embedding of their element |
| `YI` | `Message` | sum over the neighbours of R Y times their features `I`, coupled |
| `A1`, `AA1`, `B1`... | `Collector` | linear mixing of the channels of a feature, plus the ones of another (FCRight2Left) |
| `AA`, `AAA`, `AAAA`, `BB`... | `Product` | product of two features, coupled with Clebsch-Gordan coefficients |
| `I1`, `I`, `rho`, `B`, `I2` | `Reduction` | linear reduction to fewer channels, with weights per element for `I1`, `rho`, `I2` |
| `I_nl_LN`, `I_0_LN` | `RMSNorm` | normalization of the invariants by their root mean square |
| `LinMLPOut2ScalarTarget`, `TrainableShiftTarget` | `Readout`, `Shift` | energy of an atom, and of its element |

**The tables of the products are built here.** Which functions are coupled to which, and with
which coefficient, is decided by tensorpotential when the model is built, with sympy and pandas,
and is not in the checkpoint; the weights only fit this order of the functions.
`torchms/models/grace/couplings.py` rebuilds these tables with numpy: the Clebsch-Gordan
coefficients of `clebsch_gordan` turned into the ones of real harmonics, the groups of
functions sorted as pandas sorts them, the products of a feature with itself merged. Two tables
of tensorpotential are values of `config.yaml`: the factors of the coefficients
(`CG_normalization_dict`) and, for each product, the couplings it leaves out because they are
linearly dependent on the others (the entries of `EXCLUSION_HIST_LIST` which apply to it: 47
for `AAA`, 30 for `AAAA`, 7 and 5 for `BBB` and `BBBB`). The tests compare every table with the
ones tensorpotential built, index for index; the coefficients differ by 2e-16 at most.

**The weights are read without TensorFlow.** The checkpoint is a tensor bundle of TensorFlow:
an index, a sorted table of LevelDB whose values are protocol buffers, and a file of values.
`torchms.models.estimator.tensor_bundle` reads both with the standard library and numpy;
it is tested on a small checkpoint TensorFlow wrote, with every type it reads. `model.yaml`,
stored with the checkpoint, has the instructions of tensorpotential and their arguments:
they are checked against `config.yaml`, and an instruction added or removed, another degree or
another element refuses the weights.

## Comparison with the original

| Against tensorpotential 0.6.2.2, 40 structures, double precision | |
|---|---|
| Edges of each structure | identical |
| Tables of the products | identical; coefficients within 2e-16 |
| Largest difference of energy | 2.2e-10 eV/atom |
| Mean difference of energy | 3.0e-11 eV/atom |
| Outputs of `A`, `I`, `rho`, `YI`, `B`, `I2` and the norms, first structure | within 1e-9 of their largest value |

Both compute in double precision, the precision of the published weights. The energy is
invariant to the permutations of the atoms, the rotations of the lattice and the changes of
its basis, tested with random weights and with the pretrained ones, and extensive, tested
with random weights.

## Behaviours kept from tensorpotential

- The length of a bond is `sqrt(r² + 1e-10)`, as in tensorpotential.
- A product of a feature with itself couples each pair of groups of functions once, and
  adds the coefficients of the pairs of functions (a, b) and (b, a).
- The coefficients of the couplings missing from the table of factors, the ones whose degrees
  have an odd sum (l1 = l2 = 1 to l = 1, in `BB`), are not scaled.
- `I_nl_LN` normalizes all the invariants of the first layer but the first one, which goes
  to the energy linearly; `I_0_LN` normalizes all of them.

## Differences with tensorpotential

- The harmonics are evaluated at the unit vector of the bond. tensorpotential divides the
  bond by its length with the 1e-10 above, and evaluates them at a vector of norm
  `r / sqrt(r² + 1e-10)`: the harmonics differ by 6e-11 at most on the bonds of the first
  structure.
- tensorpotential gives an atom without neighbour a fictitious neighbour beyond the cutoff.
  It contributes zero: here the atom has no edge, with the same energy.

## Limits

- Forces, stress, virials, the uncertainty of the predictions (the mixtures of gaussians of
  the checkpoint), LoRA and training are not included.
- Only GRACE-2L-OAM-L is ported. The other models of the same family with two layers
  (GRACE-2L-OMAT-L, the medium ones) have the same instructions with other degrees and
  sizes: they need their own `config.yaml`. GRACE-1L and GRACE-3L have other instructions.
- The largest tensor of the model is the product of the harmonics of each edge and the
  features of its neighbour in `YI`, before the sum over the neighbours: about 4 MB per atom
  in double precision for a crystal of 46 neighbours per atom (a supercell of 216 atoms of
  zincblende takes 0.9 GB and 0.5 s on a CPU).
