---
title: Turbulence modelling - which model to take
nav: Choosing a model
section: Turbulence modelling
order: 0
---

> **In short.** Without a model the solver resolves every eddy the mesh can hold. When the mesh cannot hold them all, the k-omega SST model gives the mean flow,
> and large eddy simulation gives the large eddies in time.

| Model | Setting | Meshes | Bodies and walls | Status |
|---|---|---|---|---|
| none: laminar flow, or every eddy resolved | default | all | all | |
| [k-omega SST]({{root}}turbulence/sst.html) | `turbulence_model = "sst"` | 2-D and 3-D, uniform and adaptive | wall law; bodies move in 2-D | |
| [Smagorinsky]({{root}}turbulence/les.html#fixed-smagorinsky-model) | `use_les = true` | 3-D, uniform and adaptive | resolved shear or [wall model]({{root}}turbulence/les.html#equilibrium-wall-model) | |
| [WALE]({{root}}turbulence/les.html#wale-model) | `les_model = "wale"` | 3-D, uniform and adaptive | the same; no eddy viscosity in a laminar layer | |
| [Dynamic mixed (DMM-1)]({{root}}turbulence/les.html#dynamic-mixed-model) | `les_model = "dmm1"` | 3-D, uniform | none: periodic boxes only | **experimental**, for research |

**The mean flow or the eddies.** SST models all of the turbulence. It is the one for the lift, drag and wall shear of a body at a high Reynolds number, at the cost of a laminar run
on the same mesh plus two equations. LES resolves the eddies that carry most of the energy, so it needs a 3-D mesh fine enough for them and a run long enough for averages.

**Between the LES models.** Smagorinsky is the default. WALE leaves laminar layers alone, so take it for the flow past a body whose layer is still laminar. The dynamic mixed model is
there for studies of subgrid models, not for applications.

All of them need `use_viscous = true`. The keys are in the [parameter list]({{root}}guide/parameters.html).
