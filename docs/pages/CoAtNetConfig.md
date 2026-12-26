# CoAtNetConfig

## Usage

- `CoAtNetConfig["name"]` gives the configuration association of the named variant.
- `CoAtNetConfig["name", key1 -> value1, key2 -> value2, ...]` gives the configuration with the given values changed.

## Details & Options

- Pass the result to `CoAtNet` to build the network.
- `CoAtNetVariants[]` lists the available names.
- A configuration has the following keys:

| | | |
|---|---|---|
| `"Name"` | set by the variant | name of the variant |
| `"Blocks"` | set by the variant | number of convolutions in the stem, then blocks in each of the four stages |
| `"Channels"` | set by the variant | number of channels in the stem and each of the four stages |
| `"Layout"` | `{"C", "C", "T", "T"}` | type of each stage: `"C"` for MBConv, `"T"` for Transformer |
| `"HeadDimension"` | `32` | channels per attention head |
| `"Expansion"` | `4` | inner width of an MBConv block, relative to its output channels |
| `"SqueezeRatio"` | `0.25` | squeeze-and-excitation width, relative to the block's input channels |
| `"MLPRatio"` | `4` | width of the feed-forward part of a Transformer block, relative to its channels |
| `"Pooling"` | `Mean` | pooling used when a stage halves the size, `Mean` or `Max` |
| `"Style"` | `"Paper"` | `"Paper"`, or `"timm-rw"` for the variants whose names end in `-rw` |
| `"ImageNormalization"` | `{{0.485, 0.456, 0.406}, {0.229, 0.224, 0.225}}` | mean and standard deviation of each colour, used by the image encoder |

- The `-rw` variants have these further keys, which set how they differ from the paper:

| | |
|---|---|
| `"StemWidth"` | channels of the first stem convolution |
| `"PreNormActivation"` | whether SiLU follows the first batch norm of an MBConv block |
| `"StrideMode"` | `"Pool"`: halve the size by average pooling before the expansion; `"Depthwise"`: by the depthwise convolution's stride |
| `"SqueezeEarly"` | whether squeeze-and-excitation comes before the last batch norm |
| `"SqueezeActivation"` | `"ReLU"` or `"SiLU"` inside squeeze-and-excitation |
| `"OutputBias"` | whether the MBConv output and shortcut projections have biases |
| `"ShortcutBias"` | whether the Transformer shortcut projection has a bias |
| `"BatchNormEpsilon"`, `"LayerNormEpsilon"` | the normalisation epsilons, `10^-5` and `10^-6` |

- In the `-rw` variants, `"Expansion"` is relative to the input channels of a block, `"SqueezeRatio"` is relative to its inner width, and `"Pooling"` has no effect, because these variants always use average pooling.
- Block and channel counts for CoAtNet-0 to CoAtNet-4 follow Table 3 of the CoAtNet paper. The paper prints 1026 channels for the last stage of CoAtNet-2; this paclet uses 1024.

## Basic Examples

Get the configuration of a variant:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
CoAtNetConfig["CoAtNet-0"]
```

Expected: an association with the keys listed above.

Change one value:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
CoAtNetConfig["CoAtNet-0", "HeadDimension" -> 64]["HeadDimension"]
```

Expected: `64`.

## Scope

Build a network that uses maximum pooling:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
CoAtNet[CoAtNetConfig["CoAtNet-Nano", "Pooling" -> Max], "InputSize" -> 64, "Classes" -> 3]
```

Expected: an uninitialised `NetChain`.

## Properties & Relations

Compare the number of blocks in every variant:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
AssociationMap[CoAtNetConfig[#]["Blocks"] &, CoAtNetVariants[]]
```

Expected: an association from each name to a list of five numbers.

## Possible Issues

An unknown name gives a message that lists the known names:

```wolfram
(* gives a message *)
Needs["MohammedTalafha1`CoAtNet`"];
CoAtNetConfig["CoAtNet-9"]
```

Expected: the message `CoAtNet::variant` and `$Failed`.

## See Also

[`CoAtNet`](CoAtNet.md), [`CoAtNetVariants`](CoAtNetVariants.md), [`CoAtNetParameterCount`](CoAtNetParameterCount.md)
