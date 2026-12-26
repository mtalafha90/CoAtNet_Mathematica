# CoAtNet

## Usage

- `CoAtNet["name"]` builds an untrained CoAtNet network for the named variant.
- `CoAtNet[config]` builds an untrained CoAtNet network from a configuration association.

## Details & Options

- `CoAtNet` returns a `NetChain`. Use `CoAtNetTrain` to train it, or `NetInitialize` to give it random weights.
- `CoAtNetVariants[]` lists the available names. `CoAtNetConfig` gives the configuration of a name.
- The network has a stem, four stages and a head, named `"stem"`, `"stage1"` to `"stage4"` and `"head"`. The stem and each stage halve the height and width.
- In the named variants, stages 1 and 2 use convolution (MBConv blocks) and stages 3 and 4 use attention (Transformer blocks).
- The height and width must be multiples of 32.
- A network works for one input size only. Build a new network for a different size, and use `CoAtNetResize` to move trained weights to it.
- With an image encoder, images are resized to the input size automatically.
- Arrays are given in the order {channels, height, width}.
- The following options can be given:

| | | |
|---|---|---|
| `"InputSize"` | `{224, 224}` | {height, width}, or one number for a square |
| `"InputChannels"` | `3` | number of input channels |
| `"Classes"` | `1000` | number of classes, or a list of class labels |
| `"MultiLabel"` | `False` | whether each class has its own independent probability |
| `"Encoder"` | `Automatic` | how the input is converted to an array |
| `"Output"` | `"Classifier"` | what the network returns |
| `"Dropout"` | `0.` | dropout probability before the final classification layer |
| `"StochasticDepth"` | `0.` | largest stochastic depth rate, reached by the last block |

- With `"Encoder" -> Automatic`, 3 channels take a colour image, 1 channel takes a greyscale image, and any other number takes an array. `"Encoder" -> None` always takes an array.
- Possible settings for `"Output"` are:

| | |
|---|---|
| `"Classifier"` | class probabilities, or a class label if `"Classes"` is a list |
| `"Logits"` | class scores before they are turned into probabilities |
| `"Features"` | one feature vector per image |
| `"FeatureMap"` | an array of features at each position, {channels, height/32, width/32} |

- With `"StochasticDepth" -> p`, each block's residual branch is dropped at random for some images during training, and otherwise scaled up to make up for it. The rate rises linearly from 0 at the first block of stage 1 to `p` at the last block of stage 4; Transformer blocks drop their attention and feed-forward branches separately. In evaluation nothing is dropped. The CoAtNet paper trains with stochastic depth, with higher rates for larger variants.
- With `"MultiLabel" -> True`, the network returns a list of probabilities in the order of the classes, even if `"Classes"` is a list of labels.

## Basic Examples

Build a small network for three classes:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"cat", "dog", "owl"}]
```

Expected: an uninitialised `NetChain` with an image input and a class output.

Give a network random weights and apply it to an image:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]];
net[RandomImage[1, {64, 64}, ColorSpace -> "RGB"]]
```

Expected: three probabilities that add up to 1. They have no meaning until the network is trained.

Build the standard CoAtNet-0 network for 224 x 224 colour images and 1,000 classes:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
CoAtNet["CoAtNet-0"]
```

Expected: an uninitialised `NetChain` with 1,000 outputs.

## Scope

Build a network from a changed configuration:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
config = CoAtNetConfig["CoAtNet-Nano", "Blocks" -> {2, 1, 1, 2, 1}];
CoAtNet[config, "InputSize" -> 64, "Classes" -> 10]
```

Expected: an uninitialised `NetChain` whose `"stage3"` has two blocks.

Use attention only in the last stage:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
config = CoAtNetConfig["CoAtNet-Nano", "Layout" -> {"C", "C", "C", "T"}];
CoAtNet[config, "InputSize" -> 64, "Classes" -> 10]
```

Expected: an uninitialised `NetChain`.

## Options

### "InputSize"

Use images that are 64 pixels high and 96 pixels wide:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> {64, 96}, "Output" -> "FeatureMap"]];
Dimensions[net[RandomImage[1, {96, 64}, ColorSpace -> "RGB"]]]
```

Expected: `{128, 2, 3}`. Image sizes are written as {width, height}, but `"InputSize"` is {height, width}.

### "InputChannels"

Use arrays with five channels, such as five bands of a satellite image:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "InputChannels" -> 5, "Classes" -> 4]];
Dimensions[net[RandomReal[1, {5, 64, 64}]]]
```

Expected: `{4}`.

### "Classes"

With a list of labels, the network returns a label and can also give all the probabilities:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"cat", "dog", "owl"}]];
net[RandomImage[1, {64, 64}, ColorSpace -> "RGB"], "Probabilities"]
```

Expected: an association with one probability for each label.

### "MultiLabel"

Give each class its own probability, so that one image can have several labels:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 4, "MultiLabel" -> True]];
net[RandomImage[1, {64, 64}, ColorSpace -> "RGB"]]
```

Expected: four numbers between 0 and 1 that do not need to add up to 1.

### "Encoder"

Take an array in place of an image:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Encoder" -> None, "Classes" -> 3]];
Dimensions[net[RandomReal[1, {3, 64, 64}]]]
```

Expected: `{3}`.

### "Output"

Return one feature vector per image:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Output" -> "Features"]];
Dimensions[net[RandomImage[1, {64, 64}, ColorSpace -> "RGB"]]]
```

Expected: `{128}`.

### "Dropout"

Add dropout before the final classification layer, which can reduce overfitting:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3, "Dropout" -> 0.2];
NetExtract[net, {"head", "dropout"}]
```

Expected: a `DropoutLayer` with probability 0.2.

### "StochasticDepth"

Drop residual branches at random during training, with rates rising to 0.3 at the last block:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3, "StochasticDepth" -> 0.3];
KeyValueMap[#1 -> NetExtract[#2, "DropoutProbability"] &, Select[Information[net, "Layers"], Head[#] === DropoutLayer &]]
```

Expected: rates 0.1 in stage 2, 0.2 in stage 3 and 0.3 in stage 4, with one entry for the MBConv block and two (attention and feed-forward) for each Transformer block. The block of stage 1 has rate 0, so it has no entry.

Only training is random; evaluation gives the same result every time:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3, "StochasticDepth" -> 0.5]];
image = RandomImage[1, {64, 64}, ColorSpace -> "RGB"];
{net[image] == net[image], Length[Union[Round[net[ConstantArray[image, 10], NetEvaluationMode -> "Train", RandomSeeding -> 1], 10.^-5]]] > 1}
```

Expected: `{True, True}`.

## Possible Issues

The height and width must be multiples of 32:

```wolfram
(* gives a message *)
Needs["MohammedTalafha1`CoAtNet`"];
CoAtNet["CoAtNet-Nano", "InputSize" -> 100]
```

Expected: the message `CoAtNet::size` and `$Failed`.

In attention stages, the number of channels must be a multiple of `"HeadDimension"`:

```wolfram
(* gives a message *)
Needs["MohammedTalafha1`CoAtNet`"];
CoAtNet[CoAtNetConfig["CoAtNet-Nano", "HeadDimension" -> 48]]
```

Expected: the message `CoAtNet::heads` and `$Failed`.

## See Also

[`CoAtNetConfig`](CoAtNetConfig.md), [`CoAtNetVariants`](CoAtNetVariants.md), [`CoAtNetTrain`](CoAtNetTrain.md), [`CoAtNetResize`](CoAtNetResize.md), [`CoAtNetFeatureExtractor`](CoAtNetFeatureExtractor.md), `NetChain`, `NetInitialize`, `NetModel`
