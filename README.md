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

The paper's variants are written from scratch. The `-rw` variants reproduce
the CoAtNet networks of the PyTorch library [timm](https://github.com/huggingface/pytorch-image-models),
so that its ImageNet weights can be used (see [Pretrained networks](#pretrained-networks)).

## Install

Wolfram 15.0 or later is required, either Mathematica or the free Wolfram Engine.
Older versions will not find the paclet.

The paclet's full name is `MohammedTalafha1/CoAtNet`. The first part is the publisher ID,
which Wolfram requires in the name of every paclet in its Paclet Repository.

Get the files, for example with git:

```bash
git clone https://github.com/mtalafha90/CoAtNet_Mathematica.git
```

Then load the paclet from that folder:

```wolfram
PacletDirectoryLoad["/path/to/CoAtNet_Mathematica"];   (* once in each session *)
Needs["MohammedTalafha1`CoAtNet`"]
```

or load the source file directly:

```wolfram
Get["/path/to/CoAtNet_Mathematica/Kernel/CoAtNet.wl"]
```

A GPU makes training practical for the larger
variants (`TargetDevice -> "GPU"`). On a 16 GB GPU, CoAtNet-0 trains with a
batch size of 16 at 224 x 224 (about 30 ms per image) and 8 at 384 x 384 (about
90 ms per image); give evaluation a batch size too, e.g. `net[images,
TargetDevice -> "GPU", BatchSize -> 8]`.

## Quick start

```wolfram
Needs["MohammedTalafha1`CoAtNet`"]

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

(* the paper's recipe: warm-up, cosine decay, label smoothing; then fine-tune at 384 *)
trained = CoAtNetTrain[net, trainingData, "LearningRateWarmup" -> 0.05,
  "LearningRateDecay" -> "Cosine", "LabelSmoothing" -> 0.1, TargetDevice -> "GPU"];
net384 = CoAtNetResize[trained, CoAtNet["CoAtNet-0", "InputSize" -> 384, "Classes" -> {"cat", "dog", "owl"}]];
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
| CoAtNet-Nano-rw | 2, 3, 4, 6, 3 | 64, 64, 128, 256, 512 | 15.1M (timm) |
| CoAtNet-0-rw | 2, 2, 3, 7, 2 | 64, 96, 192, 384, 768 | 27.4M (timm) |
| CoAtNet-1-rw | 2, 2, 6, 14, 2 | 64, 96, 192, 384, 768 | 41.7M (timm) |
| CoAtNet-2-rw | 2, 2, 6, 14, 2 | 128, 128, 256, 512, 1024 | 73.9M (timm) |

Block and channel counts are the paper's (Table 3). The paper prints 1026 for
CoAtNet-2's last stage; 1024 is used. The parameter counts are measured with
`CoAtNetParameterCount`; the paper gives 25M, 42M, 75M, 168M and 275M. The paper
does not describe every detail (for example of the classifier head), so the
counts differ slightly. The `-rw` variants are not the paper's design; see
[timm-compatible variants](#timm-compatible-variants).

## Functions

| Function | What it does |
|---|---|
| `CoAtNet["name", opts]` | builds an uninitialised network for a named variant |
| `CoAtNet[config, opts]` | builds one from a configuration association |
| `CoAtNetConfig["name", key -> value, ...]` | a variant's configuration, with changes |
| `CoAtNetVariants[]` | the named variants |
| `CoAtNetTrain[net, data, opts]` | `NetTrain` with sensible defaults (Adam, learning rate 0.001) that keeps the fixed offset-selection arrays fixed; takes any `NetTrain` option or property |
| `CoAtNetResize[net, template]` | `template` (the same network built for another input size) with the weights of `net`; bias tables interpolated |
| `CoAtNetFeatureExtractor[net]` | the network up to the pooled feature vector |
| `CoAtNetParameterCount[net]` | the number of learnable numbers |
| `CoAtNetPretrained[]`, `CoAtNetPretrained["variant", "data"]` | the pretrained networks; downloads, checks and caches one |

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
| `"StochasticDepth"` | `0.` | largest stochastic depth rate, reached by the last block; rates rise linearly from 0 |

### Options of `CoAtNetTrain`

Every `NetTrain` option, with `Method -> {"ADAM", "LearningRate" -> 0.001}` by
default, and:

| Option | Default | Meaning |
|---|---|---|
| `"LearningRateWarmup"` | `0` | fraction of the batches over which the learning rate rises linearly |
| `"LearningRateDecay"` | `None` | `"Cosine"`: after the warm-up, the learning rate falls to 0 on a cosine |
| `"LabelSmoothing"` | `0` | share of each target spread evenly over all classes (single-label classifiers) |

The paper uses a warm-up, cosine decay, label smoothing of 0.1 and weight decay.
`NetTrain` has no decoupled weight decay; `"L2Regularization"` in the method is
the nearest option.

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
| `"Style"` | `"Paper"` | `"timm-rw"` for the `-rw` variants |
| `"ImageNormalization"` | ImageNet mean and deviation | `{mean, standard deviation}` of the RGB encoder |

The `-rw` variants have further keys (`"StemWidth"`, `"PreNormActivation"`,
`"StrideMode"`, `"SqueezeEarly"`, `"SqueezeActivation"`, `"OutputBias"`,
`"ShortcutBias"`, `"BatchNormEpsilon"`, `"LayerNormEpsilon"`), described in the
kernel source.

## Pretrained networks

| Network | Data | Input | Held-out accuracy | File | Origin |
|---|---|---|---|---|---|
| CoAtNet-0 | CIFAR-100 (100 classes) | 64 x 64 | 76.0% top-1, 91.8% top-5 | 94.9 MB | trained here, from scratch |
| CoAtNet-0-rw | ImageNet-1k, then CIFAR-100 (100 classes) | 128 x 128 | 89.7% top-1, 98.2% top-5 | 107.0 MB | timm, fine-tuned here |
| CoAtNet-Nano-rw | ImageNet-1k | 224 x 224 | 81.7% top-1, 95.7% top-5 | 61.0 MB | timm |
| CoAtNet-0-rw | ImageNet-1k | 224 x 224 | 82.4% top-1, 95.8% top-5 | 110.2 MB | timm |
| CoAtNet-1-rw | ImageNet-1k | 224 x 224 | 83.6% top-1, 96.4% top-5 | 167.8 MB | timm |
| CoAtNet-2-rw | ImageNet-12k, then ImageNet-1k | 224 x 224 | 86.6% top-1, 97.9% top-5 | 296.4 MB | timm |

```wolfram
net = CoAtNetPretrained["CoAtNet-0", "CIFAR-100"];   (* downloaded once, then cached *)
net = CoAtNetPretrained["CoAtNet-0-rw", "ImageNet-1k"];
net[image]                                           (* -> "baboon" *)
```

The files are published at [mtalafha90/CoAtNet-Weights](https://github.com/mtalafha90/CoAtNet-Weights),
and each is checked against its SHA-256 checksum before use.

The ImageNet-1k networks carry the weights of timm's `coatnet_nano_rw_224.sw_in1k`,
`coatnet_0_rw_224.sw_in1k`, `coatnet_1_rw_224.sw_in1k` and
`coatnet_2_rw_224.sw_in12k_ft_in1k` (trained by Ross Wightman; Apache 2.0),
converted with `Pretraining/ConvertTimm.wls`. Their accuracies are timm's, on the
50,000 ImageNet validation images, with timm's preprocessing: resize, then a
centre crop of 95% (90% for Nano). The Wolfram networks' image encoder stretches the
whole image to 224 x 224 without cropping. This distorts images that are not square,
so the accuracy may differ; crop first (`ImageCrop`) to match. The output is one of
the 1,000 ImageNet class names, e.g. `"tench"` or `"baboon"`.

**Before commercial use of the `-rw` networks, including the fine-tuned one:** ImageNet was released for
non-commercial research only. The author of [timm](https://github.com/huggingface/pytorch-image-models#licenses) advises users to assume that this
also applies to weights trained on it, and to take legal advice before using them
in a commercial product.

The CoAtNet-0 CIFAR-100 network was trained from scratch with `Pretraining/Pretrain.wls`.
Its accuracy is on the 10,000 CIFAR-100 test images. These images were not used to
adjust the weights, but they were used to choose the best of the 100 training
rounds, so the accuracy on completely new images may be slightly lower. CIFAR-100
images are 32 x 32, so these weights suit small images, or a start for further
training; they do not replace weights trained on ImageNet. To use them for your
own labels, replace `{"head", "classifier"}` and the output decoder with
`NetReplacePart` and train (see the `CoAtNetPretrained` documentation draft).

### Pretraining

```bash
wolframscript -file Pretraining/Pretrain.wls --data CIFAR-100 --variant CoAtNet-0 \
  --size 64 --rounds 100 --out runs/c0-cifar100
```

The script trains with the paper's recipe as far as Wolfram allows (Adam with a
warm-up and cosine decay, label smoothing 0.1, stochastic depth 0.1, and L2
regularisation in place of decoupled weight decay), adds random crops and flips,
measures the held-out images every round, keeps the last two checkpoints, and
writes `log.txt`, the final `.wlnet` and `summary.json` with the accuracy and
checksum. `--resume` continues from the last checkpoint. `--data` can also be a
folder with `train/` and `val/` subfolders of class folders, the usual ImageNet
layout; that path is written but has not been run on ImageNet.

`--from` starts from pretrained weights instead of from scratch: the data of a
`CoAtNetPretrained` network of the same variant (e.g. `ImageNet-1k`) or a `.wlnet`
file. The weights are resized to `--size` with `CoAtNetResize`, and the classifier
starts afresh unless it already has the same classes:

```bash
wolframscript -file Pretraining/Pretrain.wls --data CIFAR-100 --variant CoAtNet-0-rw \
  --from ImageNet-1k --size 128 --rounds 15 --lr 0.0001 --out runs/c0rw-cifar100
```

This run reached 89.7% top-1 and 98.2% top-5 on the 10,000 CIFAR-100 test images
after the last round, in about 70 minutes on an RTX A4500 laptop GPU (its last round
was repeated from the round 14 checkpoint). The CoAtNet-0 trained from scratch
reached 76.0% in 100 rounds. The two runs also differ in input size (128 x 128
against 64 x 64) and in design (`-rw` against the paper's), so not all of the gain
is due to the pretrained weights. The fine-tuned network is
`CoAtNetPretrained["CoAtNet-0-rw", "CIFAR-100"]`.

The script saves the network from the last round, so the held-out images do not
influence it. The published CoAtNet-0 CIFAR-100 network was made with an earlier version of
the script, which saved the round that did best on the held-out images.

The CoAtNet-0 CIFAR-100 run took 2 hours 39 minutes on an RTX A4500 laptop GPU (1.6 minutes
per pass at 64 x 64). One pass over ImageNet-1K at 224 x 224 would take about
9.4 hours on that GPU; the paper trains for 300.

### Converting timm weights

```bash
python Pretraining/ExportTimm.py coatnet_0_rw_224.sw_in1k runs/timm     # PyTorch, timm, h5py
wolframscript -file Pretraining/ConvertTimm.wls runs/timm/coatnet_0_rw_224.sw_in1k.h5 CoAtNet-0-rw runs/timm
```

`ExportTimm.py` saves every tensor of the timm network to HDF5, with the class
names and timm's logits for a fixed random input. `ConvertTimm.wls` fills every
array of the Wolfram network from the timm tensor of the same layer (and fails if
any tensor is left over), runs the reference input, and compares. The largest
logit differences were 4e-7 (Nano), 1.5e-6 (0), 1.8e-6 (1) and 2e-5 (2), with
the same top-5 classes.

### timm-compatible variants

The `-rw` variants follow timm's `maxxvit.py` layer for layer. They are the timm
author's own configurations, made before referring to
[Google's public code](https://github.com/google-research/maxvit). They differ from
the paper as follows:

* MBConv uses SiLU instead of GELU; its inner width is 4 times the *input*
  channels; the pre-norm batch norm is followed by SiLU (except Nano);
  squeeze-and-excitation is a quarter of the inner width and, for 0 and 1, comes
  before the second batch norm and uses ReLU; convolutions have no biases
  (except the output projection of Nano).
* The size halves by 2 x 2 average pooling before the 1x1 expansion (Nano, 0) or by
  the stride of the depthwise convolution (1, 2).
* The stem is a 3x3 convolution with stride 2 to half the stem width, batch norm,
  SiLU, and a second 3x3 convolution.
* Attention keeps the input width (so the first block of a stage has half the
  heads), computes queries, keys and values with one 1x1 convolution, and widens
  in its output projection. The relative position bias is the same table as the
  paper's.
* CoAtNet-0-rw has 7 blocks in S3 (the paper has 5); Nano-rw is timm's own size.
* Layer norms use epsilon 10^-6 and batch norms 10^-5; the image encoder
  normalises with mean 0.5 and standard deviation 0.5.

They build, train, resize and count parameters like the other variants.
`CoAtNetConfig["CoAtNet-0-rw"]` shows their settings.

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
  selection arrays have a learning rate multiplier of 0; the table is learned.
* **Stochastic depth** (`"StochasticDepth" -> p`): in training, each block's
  residual branch is dropped for a random share of the images and otherwise
  scaled by `1 / (1 - rate)`; in evaluation nothing changes. The rate rises
  linearly from 0 at the first block of S1 to `p` at the last block of S4.
  Transformer blocks drop the attention and feed-forward branches separately.
  Wolfram has no such layer, so a `DropoutLayer` applied to one number per
  image scales the branch. On the GPU it costs about 9% in training speed.
* **The network is built for one input size**, because the bias tables
  depend on the number of positions. To move a trained network to another
  size, build the same network for that size and use `CoAtNetResize`: it
  copies every weight and resizes each bias table by cubic interpolation,
  keeping offset 0 in the middle, as the paper does when it fine-tunes at
  384 x 384 after training at 224 x 224.

## Tests

```bash
wolframscript -file Tests/RunTests.wls
```

56 tests: configuration and error messages; the layer normalisation, the
relative bias (an exact table lookup), the attention head (uniform attention
with no signal, following a strong bias), block shapes; whole networks
(probabilities, labels, multi-label, features, raw arrays, feature extractor);
parameter counts; a quiet 32 x 32 network; training CoAtNet-Nano on a simple
two-class task, checking that the loss falls, that the bias table is learned
while the selection arrays stay fixed, and that your own training options are
used; the warm-up and cosine schedule, and that NetTrain uses it; label
smoothing (the loss stops at its theoretical floor); resizing (identical at
the same size, exact for linear tables, the centre kept, weights copied, and
error messages); and stochastic depth (whole images dropped or scaled in
training, unchanged in evaluation, rates rising linearly, layer counts,
training, and the range check); and pretrained networks, with a small local
network in place of the published file (listing, a local file, a download from
a URL and its cache, checksum refusal, a failed download, unknown names, and the
published entries); and the timm-compatible variants (configuration, parameter
counts equal to timm's for all four, a working classifier, biases and epsilons).
The comparison with timm's outputs needs PyTorch and is done by
`Pretraining/ConvertTimm.wls`, not by the tests.

**Status:** all 56 tests pass under Wolfram Engine 15.0. Older versions have not
been tested and are not supported. The training tests use only the small
CoAtNet-Nano network on simple made-up images.

## Not included

* **ImageNet weights for the paper's variants.** The paper's authors have not
  released their weights. The ImageNet weights above are for timm's `-rw`
  variants. Weights from other reproductions of the paper are not included.
* Decoupled weight decay, mixed precision options and data
  augmentation: use `NetTrain`'s own options and your own image pipeline.

## Licence

MIT. See [LICENSE](LICENSE).

The `-rw` variants follow the design of `maxxvit.py` in
[timm](https://github.com/huggingface/pytorch-image-models) (Copyright 2022 Ross
Wightman, Apache License 2.0). The `-rw` weights that `CoAtNetPretrained`
downloads, including those fine-tuned on CIFAR-100, are under the Apache License
2.0, not MIT. See
[CoAtNet-Weights](https://github.com/mtalafha90/CoAtNet-Weights) for the licence
and notice, and [Pretrained networks](#pretrained-networks) for the limits on
commercial use.
