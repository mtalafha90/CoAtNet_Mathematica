# CoAtNetVariants

## Usage

- `CoAtNetVariants[]` gives the list of named CoAtNet variants.

## Details & Options

- Use any of the names with `CoAtNet` or `CoAtNetConfig`.
- CoAtNet-0 to CoAtNet-4 are the variants from the CoAtNet paper, from smallest to largest.
- CoAtNet-Nano is not in the paper. It is a very small network for tests and quick experiments.
- CoAtNet-Nano-rw, CoAtNet-0-rw, CoAtNet-1-rw and CoAtNet-2-rw reproduce the CoAtNet networks of the PyTorch library timm, which differ from the paper in several details. They exist so that timm's ImageNet weights can be used; see `CoAtNetPretrained`.

## Basic Examples

List the variants:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
CoAtNetVariants[]
```

Expected: `{"CoAtNet-0", "CoAtNet-1", "CoAtNet-2", "CoAtNet-3", "CoAtNet-4", "CoAtNet-Nano", "CoAtNet-Nano-rw", "CoAtNet-0-rw", "CoAtNet-1-rw", "CoAtNet-2-rw"}`.

## Applications

Show the number of channels in each part of every variant:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
Dataset[AssociationMap[
  AssociationThread[{"Stem", "Stage 1", "Stage 2", "Stage 3", "Stage 4"}, CoAtNetConfig[#]["Channels"]] &,
  CoAtNetVariants[]]]
```

Expected: a table with one row for each variant.

## See Also

[`CoAtNet`](CoAtNet.md), [`CoAtNetConfig`](CoAtNetConfig.md), [`CoAtNetParameterCount`](CoAtNetParameterCount.md)
