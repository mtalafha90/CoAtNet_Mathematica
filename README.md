# CoAtNet for Mathematica

A Wolfram Language paclet that builds, trains and uses **CoAtNet** networks. They classify
images, or turn images into feature vectors for other models.

The first stages of a CoAtNet network use convolution, which is good at local detail. The
later stages use attention, which relates distant parts of the image to each other. The
design comes from the paper
[*CoAtNet: Marrying Convolution and Attention for All Data Sizes*](https://arxiv.org/abs/2106.04803)
by Dai, Liu, Le and Tan (NeurIPS 2021).

## Install

You need Wolfram 15.0 or later: either Mathematica or the free Wolfram Engine.

Install the paclet from the
[Wolfram Paclet Repository](https://resources.wolframcloud.com/PacletRepository/resources/MohammedTalafha/CoAtNet/).
You only do this once:

```wolfram
PacletInstall["MohammedTalafha/CoAtNet", UpdatePacletSites -> True]
```

The option makes Wolfram download its latest list of paclets first, so that it finds this one. Run
the same line again whenever you want to update the paclet.

Then load the paclet, once in each session:

```wolfram
Needs["MohammedTalafha`CoAtNet`"]
```

## Quick start

Classify a photo with a pretrained network. The first use downloads 110 MB:

```wolfram
net = CoAtNetPretrained["CoAtNet-0-rw", "ImageNet-1k"];
net[ExampleData[{"TestImage", "Mandrill"}]]     (* gives "baboon" *)
```

Train a network on your own images. Here `trainingData` and `validationData` are lists such
as `{image1 -> "cat", image2 -> "dog", ...}`:

```wolfram
net = CoAtNet["CoAtNet-0", "Classes" -> {"cat", "dog", "owl"}];
trained = CoAtNetTrain[net, trainingData, ValidationSet -> validationData,
  MaxTrainingRounds -> 30, TargetDevice -> "GPU"];
trained[image]     (* gives a label, such as "dog" *)
```

The [documentation](docs/README.md) shows how to do more, such as giving one image several
labels or adapting a pretrained network to your own images.

## Functions

| Function | What it does |
|---|---|
| [`CoAtNet`](docs/pages/CoAtNet.md) | builds a network |
| [`CoAtNetVariants`](docs/pages/CoAtNetVariants.md) | lists the variants, which differ in size and design |
| [`CoAtNetConfig`](docs/pages/CoAtNetConfig.md) | gives the settings of a variant, with any changes you make |
| [`CoAtNetPretrained`](docs/pages/CoAtNetPretrained.md) | lists the pretrained networks, or downloads one |
| [`CoAtNetTrain`](docs/pages/CoAtNetTrain.md) | trains a network |
| [`CoAtNetResize`](docs/pages/CoAtNetResize.md) | moves a trained network to another image size |
| [`CoAtNetFeatureExtractor`](docs/pages/CoAtNetFeatureExtractor.md) | turns a network into one that gives feature vectors |
| [`CoAtNetParameterCount`](docs/pages/CoAtNetParameterCount.md) | counts the parameters of a network |

## Pretrained networks

| Network | Trained on | Image size | Accuracy | Download |
|---|---|---|---:|---:|
| CoAtNet-Nano-rw | ImageNet-1k | 224 x 224 | 81.7% | 61 MB |
| CoAtNet-0-rw | ImageNet-1k | 224 x 224 | 82.4% | 110 MB |
| CoAtNet-1-rw | ImageNet-1k | 224 x 224 | 83.6% | 168 MB |
| CoAtNet-2-rw | ImageNet-12k, then ImageNet-1k | 224 x 224 | 86.6% | 296 MB |
| CoAtNet-0-rw | ImageNet-1k, then CIFAR-100 | 128 x 128 | 89.7% | 107 MB |
| CoAtNet-0 | CIFAR-100 | 64 x 64 | 76.0% | 95 MB |

Accuracy is how often the network's first choice is correct on held-out images.

The authors of the paper have not released their weights. The ImageNet weights here come from
the PyTorch library [timm](https://github.com/huggingface/pytorch-image-models), which also
measured their accuracy. The `-rw` variants copy timm's version of CoAtNet, so that these
weights fit.

**Before you use a `-rw` network in a commercial product:** ImageNet was released for
non-commercial research only. The author of timm
[advises users](https://github.com/huggingface/pytorch-image-models#licenses) to assume that this
also applies to weights trained on it, and to take legal advice.

## Documentation

* [Find a page by task](docs/README.md)
* [The networks](docs/networks.md): all the variants, and how they are built
* [Training](docs/training.md): memory and speed, the training script, and weights from timm
* [Working on the paclet](docs/development.md): files, tests, documentation and publishing

## Licence

The code is under the [MIT licence](LICENSE).

The `-rw` variants follow the design of `maxxvit.py` in timm (Copyright 2022 Ross Wightman,
Apache License 2.0). The `-rw` weights, including those fine-tuned on CIFAR-100, are under the
Apache License 2.0, not MIT. All the weights are in
[CoAtNet-Weights](https://github.com/mtalafha90/CoAtNet-Weights), with their licences and
notices.
