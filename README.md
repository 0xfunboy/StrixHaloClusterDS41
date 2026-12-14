# DeepSeek V4.1 Flash on two Strix Halo nodes

This repository runs the **DS41-Q2-001** experiments on paired AMD Strix Halo
systems. The resident reference uses **DSpark K2**. The E1 configuration
is a separate comparator. The [model profile](model-profile.json) names the
serving model, engine preset and shared resource group.

## Reproduce the setup

1. Read the [model boundary](docs/reorganization/MODEL_BOUNDARY.md) before
   using a pair that already hosts another model. The two nodes share one
   resource group and the profile disables automatic switching.
2. Check [config.json](config.json) and the [K2 preset](runtime/ds41/presets/dspark-k2-gfx1151.md)
   against the model files and topology of the target machines.
3. Follow the [runtime notes](runtime/ds41/README.md) for the numerical checks,
   benchmark conditions and rollback options for individual optimizations.

## Read the results

The runtime combines tensor parallelism for dense and attention work with
expert parallelism for routed experts. The [K2 comparison](runtime/ds41/results/attempt042-dspark-k2-vs-k1-final.md)
and [K3 comparison](runtime/ds41/results/attempt044-dspark-k3-vs-k2-final.md)
record the conditions for each decision. Changes to the common frontend
do not establish new hardware performance results.

## Related projects

The [HaloClu GLM deployment](https://github.com/0xfunboy/StrixHaloClusterGLM)
provides the shared Go workspace and frontend. Its GLM launch settings belong
to that model family. The [Kirei HIP integration](https://github.com/0xfunboy/StrixHaloClusterDS41Kirei)
explores a separate DeepSeek runtime on the same pair of machines.

[Shared core](docs/reorganization/COMMON_CORE.md) · [Workspaces](WORKSPACES.md) ·
[Protected edits](docs/PROTECTED_WORKSPACES.md) · [Conversations](docs/CONVERSATIONS.md) ·
[Options](docs/OPTIONS.md) · [Contributing](CONTRIBUTING.md)

## Licensing

[License](LICENSE.md) · [Scope and attribution](LICENSING.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
