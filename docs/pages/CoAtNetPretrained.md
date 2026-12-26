# CoAtNetPretrained

## Usage

- `CoAtNetPretrained[]` lists the pretrained networks, with their accuracy on held-out images.
- `CoAtNetPretrained["variant", "data"]` gives the network of that variant pretrained on that data, downloading it on first use.

## Details & Options

- The weights are downloaded from <https://github.com/mtalafha90/CoAtNet-Weights> the first time they are needed, and kept in `$UserBaseDirectory/ApplicationData/CoAtNet/Pretrained`. Later calls load them from there.
- Every file is checked against its SHA-256 checksum before it is used. A downloaded file with the wrong checksum is deleted.
- Available networks:

| | | | | |
|---|---|---|---|---|
| `"CoAtNet-0"`, `"CIFAR-100"` | 64 x 64 images, 100 classes | 76.0% top-1, 91.8% top-5 | 94.9 MB | trained from scratch with this paclet |
| `"CoAtNet-0-rw"`, `"CIFAR-100"` | 128 x 128 images, 100 classes | 89.7% top-1, 98.2% top-5 | 107.0 MB | timm `coatnet_0_rw_224.sw_in1k`, fine-tuned with this paclet |
| `"CoAtNet-Nano-rw"`, `"ImageNet-1k"` | 224 x 224 images, 1,000 classes | 81.7% top-1, 95.7% top-5 | 61.0 MB | timm `coatnet_nano_rw_224.sw_in1k` |
| `"CoAtNet-0-rw"`, `"ImageNet-1k"` | 224 x 224 images, 1,000 classes | 82.4% top-1, 95.8% top-5 | 110.2 MB | timm `coatnet_0_rw_224.sw_in1k` |
| `"CoAtNet-1-rw"`, `"ImageNet-1k"` | 224 x 224 images, 1,000 classes | 83.6% top-1, 96.4% top-5 | 167.8 MB | timm `coatnet_1_rw_224.sw_in1k` |
| `"CoAtNet-2-rw"`, `"ImageNet-1k"` | 224 x 224 images, 1,000 classes | 86.6% top-1, 97.9% top-5 | 296.4 MB | timm `coatnet_2_rw_224.sw_in12k_ft_in1k` |

- The `"CoAtNet-0"` CIFAR-100 network was trained with `Pretraining/Pretrain.wls` in the paclet's source repository. Its accuracy is measured on the 10,000 CIFAR-100 test images. These were not used to adjust the weights, but they were used to choose the best of the 100 training rounds, so the accuracy on completely new images may be slightly lower. CIFAR-100 images are 32 x 32 pixels, so these weights suit small images, or serve as a starting point for further training.
- The `"CoAtNet-0-rw"` CIFAR-100 network started from the ImageNet-1k network of the same variant and was trained for 15 rounds on CIFAR-100 with `Pretraining/Pretrain.wls`. Its accuracy is that of the last round on the same 10,000 test images, which were used only to measure it. Like the ImageNet-1k networks, it is under the Apache 2.0 licence.
- The ImageNet-1k networks hold the weights of the PyTorch library timm (trained by Ross Wightman, Apache 2.0 licence), converted with `Pretraining/ConvertTimm.wls`; the converted networks give the same outputs as timm's to within `2*10^-5`. They use the `-rw` variants, which reproduce timm's design rather than the paper's (see `CoAtNetVariants`). CoAtNet-2-rw was first trained on the larger ImageNet-12k and then on ImageNet-1k.
- The ImageNet-1k accuracies are timm's, on the 50,000 ImageNet validation images, which timm resizes and then centre-crops to 224 x 224. The networks here stretch the whole image to 224 x 224 without cropping, which distorts images that are not square, so their accuracy may differ. Crop such images to a square first.
- ImageNet was released for non-commercial research only. The author of timm advises users to assume that this also applies to weights trained on it, and to take legal advice before using them in a commercial product.
- The ImageNet-1k networks output one of the 1,000 ImageNet class names, such as `"tench"` or `"baboon"`.
- The following option can be given:

| | | |
|---|---|---|
| `"Source"` | `Automatic` | where to get the weights: `Automatic`, a URL, or a local `.wlnet` file |

## Basic Examples

List the pretrained networks:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
CoAtNetPretrained[]
```

Expected: a `Dataset` with six rows: CoAtNet-0 and CoAtNet-0-rw on CIFAR-100, and the four ImageNet-1k networks.

Classify a CIFAR-100 test image:

```wolfram
(* needs a download *)
Needs["MohammedTalafha1`CoAtNet`"];
net = CoAtNetPretrained["CoAtNet-0", "CIFAR-100"];
example = First[ResourceData["CIFAR-100", "TestData"]];
{net[Keys[example]], Values[example]}
```

Expected: `{"apple", "apple"}`: the prediction and the true label.

Classify a photo with an ImageNet-1k network:

```wolfram
(* needs a download *)
Needs["MohammedTalafha1`CoAtNet`"];
net = CoAtNetPretrained["CoAtNet-0-rw", "ImageNet-1k"];
net[ExampleData[{"TestImage", "Mandrill"}], {"TopProbabilities", 2}]
```

Expected: `{"guenon" -> 0.017, "baboon" -> 0.815}` (probabilities rounded here).

## Scope

Measure the accuracy on all 10,000 test images:

```wolfram
(* needs a download *)
Needs["MohammedTalafha1`CoAtNet`"];
net = CoAtNetPretrained["CoAtNet-0", "CIFAR-100"];
test = ResourceData["CIFAR-100", "TestData"];
N[Mean[Boole[MapThread[SameQ, {net[Keys[test], BatchSize -> 256], Values[test]}]]]]
```

Expected: `0.7594` on the CPU and `0.7596` on a GPU (with `TargetDevice -> "GPU"`); the devices round slightly differently, which changes 2 of the 10,000 predictions.

## Applications

Reuse the pretrained weights for your own labels: replace the final classification layer and the class decoder, then train:

```wolfram
(* needs a download *)
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 16], Table[make[0.7] -> "light", 16]];
net = CoAtNetPretrained["CoAtNet-0", "CIFAR-100"];
net = NetReplacePart[net, {{"head", "classifier"} -> LinearLayer[2], "Output" -> NetDecoder[{"Class", {"dark", "light"}}]}];
trained = CoAtNetTrain[net, data, MaxTrainingRounds -> 5, BatchSize -> 8, RandomSeeding -> 1,
  Method -> {"ADAM", "LearningRate" -> 0.0001}];
trained[{make[0.2], make[0.7]}]
```

Expected: `{"dark", "light"}`.

## Possible Issues

Only the listed combinations exist:

```wolfram
(* gives a message *)
Needs["MohammedTalafha1`CoAtNet`"];
CoAtNetPretrained["CoAtNet-0", "ImageNet-1k"]
```

Expected: the message `CoAtNetPretrained::unknown` and `$Failed`.

## See Also

[`CoAtNet`](CoAtNet.md), [`CoAtNetTrain`](CoAtNetTrain.md), [`CoAtNetResize`](CoAtNetResize.md), [`CoAtNetFeatureExtractor`](CoAtNetFeatureExtractor.md), `NetReplacePart`
