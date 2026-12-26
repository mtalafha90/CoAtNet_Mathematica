# CoAtNetResize

## Usage

- `CoAtNetResize[net, template]` gives `template`, a CoAtNet network built for another input size, with the weights of `net`.

## Details & Options

- Build `template` with `CoAtNet`, using the same variant, configuration and options as `net` and a different `"InputSize"`.
- `net` must be initialised or trained.
- All weights are copied unchanged, except the relative position bias tables of the attention stages. Each table has one number per offset between two positions, so its size depends on the input size. The tables are resized by cubic interpolation: offset 0 stays in the middle and the largest offsets stay at the edges.
- This follows the CoAtNet paper, which trains at 224 x 224 and then fine-tunes the resized network at 384 x 384 or 512 x 512.
- A resized network usually works best after a short further training at the new size.
- If `template` has a different variant, configuration, number of classes or number of input channels, `CoAtNetResize` gives a message and returns `$Failed`.

## Basic Examples

Train a small network at 64 x 64 and use it at 96 x 96:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
make[level_, size_] := Image[level + RandomReal[0.1, {size, size, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2, 64] -> "dark", 16], Table[make[0.7, 64] -> "light", 16]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
trained = CoAtNetTrain[net, data, MaxTrainingRounds -> 20, BatchSize -> 8, RandomSeeding -> 1];
bigger = CoAtNetResize[trained, CoAtNet["CoAtNet-Nano", "InputSize" -> 96, "Classes" -> {"dark", "light"}]];
bigger[{make[0.2, 96], make[0.7, 96]}]
```

Expected: `{"dark", "light"}`.

## Scope

The new size can be a rectangle:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]];
wide = CoAtNetResize[net, CoAtNet["CoAtNet-Nano", "InputSize" -> {64, 128}, "Classes" -> 3]];
Dimensions[NetExtract[wide, {"stage3", 1, "attention", "bias", "table", "Array"}]]
```

Expected: `{2, 7, 15}`: 2 heads, and 7 x 15 offsets for the 4 x 8 positions of stage 3.

## Properties & Relations

Resizing to the same size changes nothing:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]];
same = CoAtNetResize[net, CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]];
image = RandomImage[1, {64, 64}, ColorSpace -> "RGB"];
net[image] == same[image]
```

Expected: `True`.

## Possible Issues

The template must differ only in its input size:

```wolfram
(* gives a message *)
Needs["MohammedTalafha1`CoAtNet`"];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]];
CoAtNetResize[net, CoAtNet["CoAtNet-Nano", "InputSize" -> 96, "Classes" -> 4]]
```

Expected: the message `CoAtNetResize::shape` and `$Failed`.

## Applications

Train at a small size, then resize and train a little more at a larger size, as the paper does:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
make[level_, size_] := Image[level + RandomReal[0.1, {size, size, 3}], ColorSpace -> "RGB"];
data[size_] := Join[Table[make[0.2, size] -> "dark", 16], Table[make[0.7, size] -> "light", 16]];
small = CoAtNetTrain[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}], data[64],
  MaxTrainingRounds -> 20, BatchSize -> 8, RandomSeeding -> 1];
large = CoAtNetResize[small, CoAtNet["CoAtNet-Nano", "InputSize" -> 128, "Classes" -> {"dark", "light"}]];
large = CoAtNetTrain[large, data[128], MaxTrainingRounds -> 3, BatchSize -> 8, RandomSeeding -> 1,
  Method -> {"ADAM", "LearningRate" -> 0.0001}];
large[{make[0.2, 128], make[0.7, 128]}]
```

Expected: `{"dark", "light"}`.

## See Also

[`CoAtNet`](CoAtNet.md), [`CoAtNetTrain`](CoAtNetTrain.md), `NetReplacePart`
