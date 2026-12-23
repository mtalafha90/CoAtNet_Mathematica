# CoAtNet for Mathematica

A Wolfram Language paclet that builds **CoAtNet** networks from Wolfram neural
network layers, for any image project: classification, multi-label
classification, or image features for other models.

CoAtNet (Dai, Liu, Le and Tan, *CoAtNet: Marrying Convolution and Attention for
All Data Sizes*, NeurIPS 2021, [arXiv:2106.04803](https://arxiv.org/abs/2106.04803))
puts convolution first, where local detail matters, and attention later, where
the whole picture matters:

```text
S0  stem         two 3x3 convolutions                    size / 2
S1  MBConv       depthwise convolution + squeeze-excite  size / 4
S2  MBConv                                               size / 8
S3  Transformer  relative self-attention                 size / 16
S4  Transformer                                          size / 32
head             norm, average pool, classifier
```

Written from scratch; no other code or trained weights are used.

## Install

```wolfram
PacletInstall["/path/to/CoAtNet_Mathematica"];   (* once *)
Needs["CoAtNet`"]
```

or, without installing:

```wolfram
Get["/path/to/CoAtNet_Mathematica/Kernel/CoAtNet.wl"]
```

Tested with Wolfram Engine 15.0; `PacletInfo.wl` allows 13.0 or later, which has not been
tested. A GPU makes training practical for the larger
variants (`TargetDevice -> "GPU"`).

## Quick start

```wolfram
Needs["CoAtNet`"]

(* an image classifier for your own labels, 224 x 224 RGB *)
net = CoAtNet["CoAtNet-0", "Classes" -> {"cat", "dog", "owl"}];
trained = CoAtNetTrain[net, trainingData, ValidationSet -> validationData,
  MaxTrainingRounds -> 30, TargetDevice -> "GPU"];
trained[image]                          (* -> "dog" *)
trained[image, "Probabilities"]

(* several findings per image, each with its own probability *)
net = CoAtNet["CoAtNet-1", "Classes" -> 12, "MultiLabel" -> True, "InputSize" -> {384, 384}];

(* raw arrays with any number of channels, e.g. three neighbouring MRI slices, or 5 bands *)
net = CoAtNet["CoAtNet-0", "InputChannels" -> 5, "Encoder" -> None, "Classes" -> 4];
net = NetInitialize[net]; net[RandomReal[1, {5, 224, 224}]]

(* a feature vector per image, for use in another model *)
features = CoAtNetFeatureExtractor[trained];
features[image]                         (* -> vector of length 768 for CoAtNet-0 *)
```

## Variants

| Variant | Blocks L0-L4 | Channels D0-D4 | Parameters (224, 1,000 classes) |
|---|---|---|---:|
| CoAtNet-0 | 2, 2, 3, 5, 2 | 64, 96, 192, 384, 768 | 24.4M |
| CoAtNet-1 | 2, 2, 6, 14, 2 | 64, 96, 192, 384, 768 | 41.6M |
| CoAtNet-2 | 2, 2, 6, 14, 2 | 128, 128, 256, 512, 1024 | 73.6M |
| CoAtNet-3 | 2, 2, 6, 14, 2 | 192, 192, 384, 768, 1536 | 164.5M |
| CoAtNet-4 | 2, 2, 12, 28, 2 | 192, 192, 384, 768, 1536 | 273.0M |
| CoAtNet-Nano | 2, 1, 1, 1, 1 | 16, 16, 32, 64, 128 | 0.38M (tests, quick trials) |

Block and channel counts are the paper's (Table 3). The paper prints 1026 for
CoAtNet-2's last stage; 1024 is used. The parameter counts are measured with
`CoAtNetParameterCount`; the paper gives 25M, 42M, 75M, 168M and 275M. The paper
does not describe every detail (for example of the classifier head), so the
counts differ slightly.

## Functions

| Function | What it does |
|---|---|
| `CoAtNet["name", opts]` | builds an uninitialised network for a named variant |
| `CoAtNet[config, opts]` | builds one from a configuration association |
| `CoAtNetConfig["name", key -> value, ...]` | a variant's configuration, with changes |
| `CoAtNetVariants[]` | the named variants |
| `CoAtNetTrain[net, data, opts]` | `NetTrain` with sensible defaults (Adam, learning rate 0.001) that keeps the fixed offset-selection arrays fixed; takes any `NetTrain` option or property |
| `CoAtNetFeatureExtractor[net]` | the network up to the pooled feature vector |
| `CoAtNetParameterCount[net]` | the number of learnable numbers |

### Options of `CoAtNet`

| Option | Default | Meaning |
|---|---|---|
| `"InputSize"` | `{224, 224}` | `{height, width}` or one number; multiples of 32 |
| `"InputChannels"` | `3` | 3 = RGB image, 1 = greyscale image, anything else = raw arrays |
| `"Classes"` | `1000` | a number of classes, or a list of labels (then the output is a label) |
| `"MultiLabel"` | `False` | `True`: an independent probability per class |
| `"Encoder"` | `Automatic` | an image encoder for 1 or 3 channels; `None` for raw `{C, H, W}` arrays |
| `"Output"` | `"Classifier"` | `"Classifier"`, `"Logits"`, `"Features"` (pooled vector) or `"FeatureMap"` |
| `"Dropout"` | `0.` | dropout before the classifier |

### Configuration keys

| Key | Default | Meaning |
|---|---|---|
| `"Blocks"`, `"Channels"` | per variant | five numbers each: stem and four stages |
| `"Layout"` | `{"C", "C", "T", "T"}` | stage types: `"C"` MBConv, `"T"` Transformer (the paper's C-C-T-T) |
| `"HeadDimension"` | `32` | channels per attention head |
| `"Expansion"` | `4` | MBConv inner width, times the block's output channels |
| `"SqueezeRatio"` | `0.25` | squeeze-and-excitation width, times the block's input channels |
| `"MLPRatio"` | `4` | Transformer feed-forward width, times the channels |
| `"Pooling"` | `Mean` | 2 x 2 pooling used when a stage halves the size (`Mean` or `Max`) |

## How it is built

* **Tensors are channel-first**, `{channels, height, width}`, all the way through.
* **MBConv block** (pre-norm): batch norm, 1x1 expand, batch norm, GELU, 3x3
  depthwise convolution, batch norm, GELU, squeeze-and-excitation, 1x1 project;
  plus a shortcut (2 x 2 pooling and a 1x1 projection when the size halves).
* **Transformer block** (pre-norm): `x <- shortcut(x) + attention(norm(x))`,
  then `x <- x + MLP(norm(x))`. When the size halves, the normalised input is
  pooled before attention and the shortcut is pooled and projected, as in the
  paper's equation 5.
* **Relative attention**, as in the paper's equation 3: every head learns one
  number for each 2-D offset between a query and a key, a table of size
  `(2h - 1) x (2w - 1)`, and adds it to the attention score, so the bias is
  translation invariant. Wolfram has no gather layer, so the lookup is done
  exactly as two products with fixed one-hot arrays (rows, then columns). Those
  selection arrays have a learning rate multiplier of 0; the table is learned and
  starts at zero.
* **The network is built for one input size**, because attention's bias
  depends on the number of positions. Build a new network for a new size.

## Tests

```bash
wolframscript -file Tests/RunTests.wls
```

28 tests: configuration and error messages; the layer normalisation, the
relative bias (an exact table lookup), the attention head (uniform attention
with no signal, following a strong bias), block shapes; whole networks (probabilities, labels, multi-label, features,
raw arrays, feature extractor); the CoAtNet-0 parameter count; and training
CoAtNet-Nano on a simple two-class task, checking that the loss falls and that
the bias table is learned while the selection arrays stay fixed, and that your own
training options are used; the parameter count, and a quiet 32 x 32 network.

**Status:** all 28 tests pass under Wolfram Engine 15.0. Earlier versions, from
13.0 onwards, have not been tested. The training tests use only the small
CoAtNet-Nano network on simple made-up images.

## Not included

* **Trained weights.** Networks start from random values. Train on your data,
  or pre-train on a large image set first.
* Stochastic depth, mixed precision options and model-specific data
  augmentation: use `NetTrain`'s own options and your own image pipeline.

## Licence

MIT. See [LICENSE](LICENSE).
