# CoAtNetFeatureExtractor

## Usage

- `CoAtNetFeatureExtractor[net]` gives the part of a CoAtNet network that turns an image into a feature vector.

## Details & Options

- The result is a `NetChain` that keeps the input encoder and the weights of `net`, but leaves out the final classification layers.
- The length of the vector is the number of channels in the last stage: 768 for CoAtNet-0 and CoAtNet-1, 1024 for CoAtNet-2, 1536 for CoAtNet-3 and CoAtNet-4, and 128 for CoAtNet-Nano.
- `net` should be initialised or trained. The features are only useful after training.
- `net` can be built with any `"Output"` setting except `"FeatureMap"`, which has no pooling step.

## Basic Examples

Get a feature vector for an image:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]];
features = CoAtNetFeatureExtractor[net];
Dimensions[features[RandomImage[1, {64, 64}, ColorSpace -> "RGB"]]]
```

Expected: `{128}`.

## Applications

Train a network, then use its features to find the most similar image:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 16], Table[make[0.7] -> "light", 16]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
trained = CoAtNetTrain[net, data, MaxTrainingRounds -> 20, BatchSize -> 8, RandomSeeding -> 1];
features = CoAtNetFeatureExtractor[trained];
nearest = Nearest[features[Keys[data]] -> Values[data]];
nearest[features[make[0.7]], 1]
```

Expected: `{"light"}`.

## Properties & Relations

A network built with `"Output" -> "Features"` also returns feature vectors, but has no classification layers to train:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Output" -> "Features"]];
Dimensions[net[RandomImage[1, {64, 64}, ColorSpace -> "RGB"]]]
```

Expected: `{128}`.

## See Also

[`CoAtNet`](CoAtNet.md), [`CoAtNetTrain`](CoAtNetTrain.md), `NetTake`, `FeatureExtraction`, `Nearest`
