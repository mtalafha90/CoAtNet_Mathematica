# CoAtNetTrain

## Usage

- `CoAtNetTrain[net, data]` trains a CoAtNet network on the given data and gives the trained network.
- `CoAtNetTrain[net, data, prop]` gives the training result for the property `prop`.

## Details & Options

- `CoAtNetTrain` calls `NetTrain`. The data and the property can take the forms that `NetTrain` accepts. The property can be `All`, a string or a list of strings.
- Networks without weights are initialised automatically.
- All options of `NetTrain` can be given, with one changed default. There are also three options of its own:

| | | |
|---|---|---|
| `Method` | `{"ADAM", "LearningRate" -> 0.001}` | training method |
| `"LearningRateWarmup"` | `0` | fraction of the batches over which the learning rate rises linearly from near 0 |
| `"LearningRateDecay"` | `None` | `None`, or `"Cosine"` to let the learning rate fall to 0 on a cosine curve after the warm-up |
| `"LabelSmoothing"` | `0` | share of each target spread evenly over all classes |

- The CoAtNet paper trains with a warm-up, a cosine decay and label smoothing of 0.1. For example: `"LearningRateWarmup" -> 0.05, "LearningRateDecay" -> "Cosine", "LabelSmoothing" -> 0.1`.
- `"LearningRateWarmup"` and `"LearningRateDecay"` set the `"LearningRateSchedule"` of the method. They cannot be combined with a `Method` that has its own `"LearningRateSchedule"`.
- With `"LabelSmoothing" -> eps`, the loss is the cross-entropy against a target with `1 - eps` on the true class plus `eps` spread evenly over all classes. It needs a network built with `"Output" -> "Classifier"` and `"MultiLabel" -> False`, and cannot be combined with `LossFunction`.
- The paper also uses weight decay. `NetTrain` offers L2 regularisation instead, through the method: `Method -> {"ADAM", "LearningRate" -> 0.001, "L2Regularization" -> 0.0001}`.

- The fixed arrays that select relative positions are never trained; the relative position bias tables are. Your own `LearningRateMultipliers` apply to the rest of the network.
- For a network built with `"MultiLabel" -> True`, give each target as a list of 0s and 1s, with one number per class.
- Use `TargetDevice -> "GPU"` for the larger variants if you have a supported GPU.

## Basic Examples

Train a small network to separate dark images from light images:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 16], Table[make[0.7] -> "light", 16]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
trained = CoAtNetTrain[net, data, MaxTrainingRounds -> 20, BatchSize -> 8, RandomSeeding -> 1];
trained[{make[0.2], make[0.7]}]
```

Expected: `{"dark", "light"}`.

## Scope

Get the loss after each training round:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 16], Table[make[0.7] -> "light", 16]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
losses = CoAtNetTrain[net, data, "RoundLossList", MaxTrainingRounds -> 10, BatchSize -> 8, RandomSeeding -> 1];
ListLinePlot[losses, PlotRange -> All, AxesLabel -> {"round", "loss"}]
```

Expected: a plot of ten losses that falls overall.

Train a network where one image can have several labels:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
make[{r_, g_}] := Image[
  Transpose[{0.7 r + RandomReal[0.1, {64, 64}], 0.7 g + RandomReal[0.1, {64, 64}], RandomReal[0.1, {64, 64}]}, {3, 1, 2}],
  ColorSpace -> "RGB"];
data = Flatten[Table[make[t] -> t, {t, Tuples[{0, 1}, 2]}, {8}]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 2, "MultiLabel" -> True];
trained = CoAtNetTrain[net, data, MaxTrainingRounds -> 20, BatchSize -> 8, RandomSeeding -> 1];
trained[make[{1, 1}]]
```

Expected: two probabilities, for "contains red" and "contains green". Both should be close to 1.

## Options

### Method

Use a different training method:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 8], Table[make[0.7] -> "light", 8]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
CoAtNetTrain[net, data, Method -> "SGD", MaxTrainingRounds -> 2, BatchSize -> 8, RandomSeeding -> 1]
```

Expected: a trained `NetChain`.

### LearningRateWarmup and LearningRateDecay

Let the learning rate rise over the first 10% of the batches, then fall on a cosine curve:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 16], Table[make[0.7] -> "light", 16]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
result = CoAtNetTrain[net, data, All, "LearningRateWarmup" -> 0.1, "LearningRateDecay" -> "Cosine",
  MaxTrainingRounds -> 10, BatchSize -> 8, RandomSeeding -> 1];
{result["InitialLearningRate"], result["FinalLearningRate"] < 0.0001}
```

Expected: `{0.001, True}`. The learning rate falls almost to 0 by the last batch.

### LabelSmoothing

With label smoothing the network is never pushed to be completely certain, so the loss stays above a floor. For two classes and 0.1 the floor is about 0.1985:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 16], Table[make[0.7] -> "light", 16]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
result = CoAtNetTrain[net, data, All, "LabelSmoothing" -> 0.1, MaxTrainingRounds -> 15, BatchSize -> 8, RandomSeeding -> 1];
{result["FinalRoundLoss"], result["TrainedNet"][make[0.2], "Probabilities"]}
```

Expected: a loss just above 0.1985, and a probability of about 0.95 for "dark".

### LearningRateMultipliers

Keep the first two stages fixed and train the rest:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 8], Table[make[0.7] -> "light", 8]];
net = NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}]];
CoAtNetTrain[net, data, LearningRateMultipliers -> {"stage1" -> 0, "stage2" -> 0},
  MaxTrainingRounds -> 2, BatchSize -> 8, RandomSeeding -> 1]
```

Expected: a trained `NetChain`.

## Applications

Train a small network on real images of handwritten digits and measure its accuracy on new images:

```wolfram
(* needs a download *)
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
train = RandomSample[ResourceData["MNIST", "TrainingData"], 2000];
test = RandomSample[ResourceData["MNIST", "TestData"], 500];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 32, "InputChannels" -> 1, "Classes" -> Range[0, 9]];
trained = CoAtNetTrain[net, train, MaxTrainingRounds -> 5, BatchSize -> 32, RandomSeeding -> 1];
N[Mean[Boole[MapThread[SameQ, {trained[Keys[test]], Values[test]}]]]]
```

Expected: `0.87` under Wolfram Engine 15.0, far above the 0.1 that guessing would score. After 5 rounds on 2,000 images, about 87% of new digits are classified correctly.

## Possible Issues

The property must come before the options:

```wolfram
Needs["MohammedTalafha1`CoAtNet`"];
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 8], Table[make[0.7] -> "light", 8]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
CoAtNetTrain[net, data, All, MaxTrainingRounds -> 2, BatchSize -> 8, RandomSeeding -> 1]
```

Expected: a `NetTrainResultsObject`. With `All` after the options, the input is returned unchanged.

## See Also

[`CoAtNet`](CoAtNet.md), [`CoAtNetResize`](CoAtNetResize.md), [`CoAtNetFeatureExtractor`](CoAtNetFeatureExtractor.md), `NetTrain`, `LearningRateMultipliers`
