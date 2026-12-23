# CoAtNetVariants

## Usage

- `CoAtNetVariants[]` gives the list of named CoAtNet variants.

## Details & Options

- Use any of the names with `CoAtNet` or `CoAtNetConfig`.
- CoAtNet-0 to CoAtNet-4 are the variants from the CoAtNet paper, from smallest to largest.
- CoAtNet-Nano is not in the paper. It is a very small network for tests and quick experiments.

## Basic Examples

List the variants:

```wolfram
Needs["CoAtNet`"];
CoAtNetVariants[]
```

Expected: `{"CoAtNet-0", "CoAtNet-1", "CoAtNet-2", "CoAtNet-3", "CoAtNet-4", "CoAtNet-Nano"}`.

## Applications

Show the number of channels in each part of every variant:

```wolfram
Needs["CoAtNet`"];
Dataset[AssociationMap[
  AssociationThread[{"Stem", "Stage 1", "Stage 2", "Stage 3", "Stage 4"}, CoAtNetConfig[#]["Channels"]] &,
  CoAtNetVariants[]]]
```

Expected: a table with one row for each variant.

## See Also

`CoAtNet`, `CoAtNetConfig`, `CoAtNetParameterCount`
