# Models

`torchms.models` has supervised models, which predict the energy of a structure, generative
models, which generate structures, and layers: what they share and what a new model can be
built from. Every model takes a batch of `Structures` and reads the graph attached to it:
**no model builds its graph**, each one gives the transform which does, `Model.transform()`.

See [Using models](../guide/models.md) to load and run them.

## Supervised models

Models which predict a property of a structure: its energy.

Models published by other projects, **rewritten** with PyTorch and the graphs of
`torchms.graph`, for inference only. Each rewrite loads the published weights and was
compared once with the original code, on the same 40 structures (253 for orb-v3).

| Model | Class | Predicts | Source | Weights | Largest difference with the original |
|---|---|---|---|---|---|
| [orb-v3](orb.md) | `OrbV3` | total energy | orb-models 0.7.0, Apache-2.0 | official | 2.7e-5 eV/atom below 120 neighbours |
| [MACE](mace.md) | `MACE` | total energy | mace 0.3.16, MIT | official | 5e-15 eV/atom, double precision |
| [M3GNet](m3gnet.md) | `M3GNet` | total energy | matgl 4.1.0, BSD 3-Clause | official | 1.6e-6 eV/atom |
| [CHGNet](chgnet.md) | `CHGNet` | total energy | chgnet 0.4.2, modified BSD | official | 4.1e-6 eV/atom |
| [MatterSim](mattersim.md) | `MatterSim` | total energy | mattersim 1.2.5, MIT | official, 1M and 5M | 1.9e-6 eV/atom |
| [ALIGNN](alignn.md) | `ALIGNN` | formation energy | alignn 2026.8.11, NIST | official | 4.8e-7 eV/atom with the same 12 neighbours |
| [GRACE](grace.md) | `GRACE` | total energy | tensorpotential 0.6.2.2, **Academic Software Licence** | official, GRACE-2L-OAM-L | 2.2e-10 eV/atom, double precision |
| [NequIP](nequip.md) | `NequIP` | total energy | nequip 0.15.0, MIT | official, NequIP-OAM S, M, L and XL | 3.3e-6 eV/atom (XL) to 4.9e-6 (S) |

Forces, stress, magnetic moments and training are not included. orb-v3 is the model of the
[energy estimator](../guide/energy.md); the other ones are not used by it. GRACE is under a
licence which allows academic, non-commercial use only, and its directory is distributed
under that licence: see its page.

## Generative models

Models which generate structures.

| Model | Class | Generates | Source | Weights | Largest difference with the original |
|---|---|---|---|---|---|
| [ADiT](adit.md) | `ADiT` | crystals of at most 20 atoms and molecules of at most 29, of given numbers of atoms, with their elements | ADiT `b9ce505`, **CC BY-NC 4.0** | of the first author, on QM9 and MP-20 | 9.5e-6 on the scores of the elements |
| [CDVAE](cdvae.md) | `CDVAE` | crystals of at most 20 atoms, from a latent vector | cdvae `f857f59`, MIT | **third party** | 4.0e-5 on the latent mean |
| [CrystalFlow](crystalflow.md) | `CrystalFlow` | the lattice and the coordinates of a crystal, from its composition; under a pressure | CrystalFlow `v1.0.0-alpha.1`, MIT | official, on MP-20, MPTS-52 and MP-CALYPSO-60 | 1.6e-6 on the network |
| [CrystalFlow](crystalflow.md) | `CrystalFlowGeneration` | crystals of given numbers of atoms, with their elements; towards a formation energy | CrystalFlow `v1.0.0-alpha.1`, MIT | official, on MP-20 | 1.4e-5, 2.5e-4 at the time 1 within its rounding |
| [DiffCSP](diffcsp.md) | `DiffCSP` | the lattice and the coordinates of a crystal, from its composition | DiffCSP `7121d15`, MIT | official | 7.6e-6 on the noise of the lattice |
| [DiffCSP](diffcsp.md) | `DiffCSPGeneration` | crystals of given numbers of atoms, with their elements | DiffCSP `7121d15`, MIT | official | 5.7e-6 on the noise of the lattice |
| [DiffCSP++](diffcsp_pp.md) | `DiffCSPPlusPlus` | the lattice and the coordinates of a crystal of a space group, from its elements on Wyckoff positions | DiffCSP-PP `e82e7ff`, MIT | official, on MP-20, MPTS-52, Perov-5 and Carbon-24 | 2.3e-6 on the network |
| [DiffCSP++](diffcsp_pp.md) | `DiffCSPPlusPlusGeneration` | crystals of a space group on Wyckoff positions, with their elements | DiffCSP-PP `e82e7ff`, MIT | official, on MP-20 and Perov-5 | 9.6e-6 on the noise of the elements |
| [FlowMM](flowmm.md) | `FlowMM` | crystals of given numbers of atoms, with their elements | FlowMM `6a96aec`, **CC BY-NC 4.0** | **third party**, on MP-20 | 2.9e-6 on the velocity of the bits; near the time 1, as near to the original in double precision as the original |
| [MatterGen](mattergen.md) | `MatterGen` | crystals of given numbers of atoms, with their elements, without condition | MatterGen `9242366`, MIT | official, base model, on Alex-MP-20 or MP-20 | steps identical; the network as near to the original in double precision as the original (1.6e-2) |
| [MatterGen](mattergen.md#conditioned-on-a-chemical-system) | `MatterGenChemicalSystem` | crystals of given numbers of atoms and given elements | MatterGen `9242366`, MIT | official, fine-tuned on a chemical system | guidance and steps identical; the network within its rounding |
| [MatterGen](mattergen.md#conditioned-on-a-space-group) | `MatterGenSpaceGroup` | crystals of given numbers of atoms, towards a space group | MatterGen `9242366`, MIT | official, fine-tuned on a space group | guidance and steps identical; the network within its rounding |
| [MatterGen](mattergen.md#conditioned-on-a-band-gap) | `MatterGenBandGap` | crystals of given numbers of atoms, towards a band gap | MatterGen `9242366`, MIT | official, fine-tuned on the band gap from DFT | guidance and steps identical; the network within its rounding |
| [MatterGen](mattergen.md#conditioned-on-a-magnetic-density) | `MatterGenMagneticDensity` | crystals of given numbers of atoms, towards a magnetic density | MatterGen `9242366`, MIT | official, fine-tuned on the magnetic density from DFT | guidance and steps identical; the network within its rounding |
| [MatterGen](mattergen.md#conditioned-on-a-chemical-system-and-the-energy-above-the-hull) | `MatterGenChemicalSystemEnergyAboveHull` | crystals of given numbers of atoms and elements, towards an energy above the hull | MatterGen `9242366`, MIT | official, fine-tuned on both | guidance and steps identical; the network within its rounding |
| [MatterGen](mattergen.md#conditioned-on-a-bulk-modulus) | `MatterGenBulkModulus` | crystals of given numbers of atoms, towards a bulk modulus | MatterGen `9242366`, MIT | official, fine-tuned on the bulk modulus from a machine-learned potential | guidance and steps identical; the network within its rounding |
| [MatterGen](mattergen.md#conditioned-on-a-magnetic-density-and-the-hhi-score) | `MatterGenMagneticDensityHHIScore` | crystals of given numbers of atoms, towards a magnetic density and an HHI score | MatterGen `9242366`, MIT | official, fine-tuned on both | guidance and steps identical; the network within its rounding |

These are rewrites too, compared with the original code as the supervised models. ADiT
generates crystals and molecules with one model, reads no graph, and its code is under a
license which forbids commercial use. The
weights of CDVAE and of FlowMM were not trained by their authors, who publish none: see
their pages. FlowMM is also under a license which forbids commercial use. DiffCSP
has two models with their own weights, one which is given the elements and one which
generates them. Of MatterGen every published model is rewritten: the base model, trained on Alex-MP-20
or on MP-20 alone, and the ones conditioned on a chemical system, a space group, the band
gap, the magnetic density, a chemical system with the energy above the hull, the bulk
modulus, and the magnetic density with the HHI score. Its network amplifies the rounding of single precision a
thousand times, see its page. Their training is not included.

## Pretrained models

What the pretrained models of both kinds have in common. None of the projects they come from
is a dependency. The differences of the tables above are the ones of the page of each model,
which says on which structures they hold: orb-v3, ALIGNN, CDVAE and MatterGen keep a fixed number of
nearest neighbours, which is not defined when several neighbours are at the same distance.

### Graphs

| Model | Transform |
|---|---|
| orb-v3 | `AddRadiusGraph(6.0)`, `KeepNearestNeighbors(120)` |
| MACE | `AddRadiusGraph(6.0)` |
| M3GNet | `AddRadiusGraph(5.0)`, `AddTriplets(radius=4.0)` |
| MatterSim | `AddRadiusGraph(5.0)`, `AddTriplets(radius=4.0)` |
| CHGNet | `AddRadiusGraph(6.0)`, `AddTriplets(radius=3.0, strict=True)`, `AddBonds()` |
| ALIGNN | `AddRadiusGraph(5.0)`, `KeepNearestNeighbors(12)`, `AddLineGraph(radius=3.5, backtrack=True)` |
| GRACE | `AddRadiusGraph(6.0)` |
| NequIP | `AddRadiusGraph(6.0)`, 4.5 Å for S |
| ADiT | none: its transformers read every atom of a structure |
| CDVAE, encoder | a graph of bonds given with the structures, then `AddLineGraph(backtrack=True, same_atom=False)` |
| CDVAE, decoder | `AddRadiusGraph(7.0)`, `KeepNearImages(1)`, `KeepNearestNeighbors(20)`, `MirrorEdges()`, `AddTriplets()`, `AddBonds()` |
| CrystalFlow | `AddCompleteGraph(self_loops=True)` |
| DiffCSP | `AddCompleteGraph(self_loops=True)` |
| DiffCSP++ | `AddCompleteGraph(self_loops=True)`, built by `sample` |
| FlowMM | `AddCompleteGraph(self_loops=False)` |
| MatterGen and its fine-tuned models | `AddRadiusGraph(7.0, max_image_shift=5)`, `KeepNearestNeighbors(50)`, `MirrorEdges()`, `AddTriplets()`, `AddBonds()` |

Every radius graph has `self_images=True`. See [Graphs](../guide/graphs.md) for the
transforms.

### Files of a model

Each pretrained model is a directory of `torchms/models/`:

| File | Content |
|---|---|
| `model.py` | the network, a subclass of `PretrainedModel`. It has no value of its own |
| `config.py` | `Config`, a frozen dataclass with the fields of `config.yaml`: what the model and its layers are built from |
| `config.yaml` | the files of its weights with their SHA-256, the radii of its graph, its hyperparameters, and the arguments checked in the weights of the project it comes from |
| `LICENSE` | the license of the project it is derived from |

Weights are downloaded on the first use to `~/.cache/torchms` (`$TORCHMS_CACHE`) and checked
against their SHA-256.

The class is called `Config` in every model and every layer, and is named by its module:
`m3gnet.Config`, `cdvae.Config`, `gemnet.Config`. See
[Using models](../guide/models.md#configuration-of-a-model).

## Layers

`torchms.models.layers` has what several models share, and what a new model can be built
from.

| Layer | Content | Used by |
|---|---|---|
| [Bases](bases.md) | radial bases, bases of angles, of fractional coordinates and of a time, spherical harmonics, Clebsch-Gordan coefficients, smooth cutoffs | every model |
| [CSPNet](cspnet.md) ([arXiv:2309.04475](https://arxiv.org/abs/2309.04475)) | network on every pair of atoms of a structure and their fractional coordinates, one vector per atom and one matrix per structure | DiffCSP and DiffCSP++, CrystalFlow and FlowMM (their layers) |
| Schedules (`torchms.models.layers.schedules`) | the normal noise of a lattice with a cosine schedule, the noise of fractional coordinates wrapped around the cell, and the steps of a predictor-corrector | DiffCSP, DiffCSP++ |
| [DimeNet++](dimenet.md) ([arXiv:2011.14115](https://arxiv.org/abs/2011.14115)) | network on the bonds of a graph and their angles, one vector per structure | CDVAE (encoder) |
| [GemNet-T](gemnet.md) ([arXiv:2106.08903](https://arxiv.org/abs/2106.08903)) | network on the edges of a symmetric graph and their triplets, one vector per atom and one matrix per structure | CDVAE (decoder), MatterGen |
| [`LineGraphNetwork`](line-graph-network.md) | network of the energy on pairs, triplets and quadruplets, with their angles and dihedral angles | no model of the library |
| [`EquivariantNetwork`](equivariant-network.md) | network of the energy on pairs only, with products of sums of spherical harmonics | no model of the library |
| [e3nn](e3nn.md) | equivariant linear layers, tensor products and gates of e3nn, and its Wigner 3j symbols | NequIP |

Each network takes its hyperparameters as the `Config` of its module, a frozen dataclass,
and reads the graph it is given. The first four have no default value.
The last two were written for this library, as the two ways recent models have terms on more
than two atoms (the first as ALIGNN, M3GNet, CHGNet or DPA-3, the second as MACE). They are
not these models, have no pretrained weights and were not trained here: their accuracy is
not measured. Each one reads the graph of its `transform()`, which depends on its
arguments: the radius, and the order of `LineGraphNetwork`.

The other blocks of a pretrained model stay in its directory: they are named after the
project they come from, to load its weights.

## Energy estimator

`torchms.models.estimator` has `EnergyEstimator`, which corrects the energy of a pretrained
model it is given (orb-v3 for the hull of LeMat-Bulk) and compares it to a convex hull, and what the pretrained models share to load their weights.
See [Energy above the hull](../guide/energy.md) and the
[design note](../design/estimator.md).
