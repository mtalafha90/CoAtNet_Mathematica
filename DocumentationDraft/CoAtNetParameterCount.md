# CoAtNetParameterCount

## Usage

- `CoAtNetParameterCount[net]` gives the number of parameters in a CoAtNet network.

## Details & Options

- The fixed arrays that hold relative positions are not counted.
- The count depends on the variant, the number of input channels and the number of classes.
- For 3 input channels and 1,000 classes, the approximate counts are:

| | |
|---|---|
| CoAtNet-0 | 24 million |
| CoAtNet-1 | 42 million |
| CoAtNet-2 | 73 million |
| CoAtNet-3 | 164 million |
| CoAtNet-4 | 273 million |
| CoAtNet-Nano | 0.4 million |

## Basic Examples

Count the parameters of a small network with three classes:

```wolfram
Needs["CoAtNet`"];
CoAtNetParameterCount[NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]]]
```

Expected: `247273`, or `248137` if Wolfram also counts the 864 running statistics
of the batch normalisation layers. If it is the second, add this to the details:
"The count includes the running statistics of batch normalisation layers, which
are not learned."

## Properties & Relations

The number of parameters does not depend on the input size:

```wolfram
Needs["CoAtNet`"];
count[size_] := CoAtNetParameterCount[NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> size, "Classes" -> 3]]];
count[64] === count[96]
```

Expected: `True`.

## See Also

`CoAtNet`, `CoAtNetVariants`, `CoAtNetConfig`, `Information`
