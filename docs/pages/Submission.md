# Submission to the Wolfram Paclet Repository

## Basic Description

CoAtNet networks classify images. Their first stages use convolution, which is good at local detail; their later stages use attention, which relates distant parts of the image to each other. This paclet builds the networks CoAtNet-0 to CoAtNet-4 of the paper by Dai, Liu, Le and Tan from standard Wolfram neural network layers, trains them on your own images, and turns them into feature extractors for other models. Pretrained networks for ImageNet-1k and CIFAR-100 can be downloaded.

## Details

- The networks are ordinary `NetChain` objects, so they work with `NetTrain`, `NetReplacePart` and the other neural network functions.
- A network can be built for any image size whose sides are multiples of 32, for any number of input channels, and for one label or several labels per image.
- `CoAtNetTrain` adds a learning rate warm-up, a cosine decay and label smoothing to `NetTrain`. The larger networks need a GPU for training.
- `CoAtNetResize` moves a trained network to another image size and interpolates its relative position tables.
- Networks built with `CoAtNet` start untrained. `CoAtNetPretrained` downloads pretrained networks on first use, between 61 and 296 MB each.
- The variants whose names end in `-rw` follow the PyTorch library timm rather than the paper, so that timm's ImageNet weights can be used.
- ImageNet was released for non-commercial research only. The author of timm advises users to assume that this also applies to weights trained on it.

## Examples

### Basic Examples

Classify a photo with a pretrained network, which is downloaded the first time:

```wolfram
(* needs a download *)
net = CoAtNetPretrained["CoAtNet-0-rw", "ImageNet-1k"];
net[ExampleData[{"TestImage", "Mandrill"}]]
```

Build an untrained network for your own labels, and count its parameters:

```wolfram
net = CoAtNet["CoAtNet-0", "Classes" -> {"cat", "dog", "owl"}];
CoAtNetParameterCount[NetInitialize[net]]
```

Train a small network to separate dark images from light images:

```wolfram
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 16], Table[make[0.7] -> "light", 16]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
trained = CoAtNetTrain[net, data, MaxTrainingRounds -> 20, BatchSize -> 8, RandomSeeding -> 1];
trained[{make[0.2], make[0.7]}]
```

### Scope

List the pretrained networks, with the share of held-out images that each one labels correctly:

```wolfram
networks = Normal[CoAtNetPretrained[]];
Grid[Lookup[networks, {"Variant", "Data", "Top1"}], Frame -> All]
```

Turn a network into a feature extractor, which gives one vector per image:

```wolfram
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]];
features = CoAtNetFeatureExtractor[net];
Dimensions[features[RandomImage[1, {64, 64}, ColorSpace -> "RGB"]]]
```

Give each class its own probability, so that one image can have several labels:

```wolfram
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 4, "MultiLabel" -> True]];
net[RandomImage[1, {64, 64}, ColorSpace -> "RGB"]]
```

Move a network to larger images:

```wolfram
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]];
larger = CoAtNetResize[net, CoAtNet["CoAtNet-Nano", "InputSize" -> 96, "Classes" -> 3]];
Dimensions[larger[RandomImage[1, {96, 96}, ColorSpace -> "RGB"]]]
```

## Source Control Repository

https://github.com/mtalafha90/CoAtNet_Mathematica

## Keywords

- CoAtNet
- image classification
- neural network
- convolution
- attention
- transformer
- computer vision
- feature extraction
- transfer learning
- pretrained network

## Categories

- Images
- Machine Learning

## Environments

- Session
- BatchJob
- Script
- Subkernel

## Disclosures

- LocalFiles
- ExternalServices

## References

- Z. Dai, H. Liu, Q. V. Le and M. Tan, "CoAtNet: Marrying Convolution and Attention for All Data Sizes", NeurIPS 2021, <https://arxiv.org/abs/2106.04803>
- R. Wightman, PyTorch Image Models (timm), Apache License 2.0: source of the ImageNet-1k weights, <https://github.com/huggingface/pytorch-image-models>

## Links

- Pretrained weights, <https://github.com/mtalafha90/CoAtNet-Weights>

## Author Notes

The paclet was tested on Linux with Wolfram 15.0. It has not been tested on Windows, on macOS or in the Wolfram Cloud.

`CoAtNetPretrained` with two arguments downloads a file from GitHub, checks its SHA-256 checksum and keeps it in the user's application data folder. No other function uses the network or writes files.
