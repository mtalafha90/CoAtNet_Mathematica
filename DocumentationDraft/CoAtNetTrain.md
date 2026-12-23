# CoAtNetTrain

## Usage

- `CoAtNetTrain[net, data]` trains a CoAtNet network on the given data and gives the trained network.
- `CoAtNetTrain[net, data, prop]` gives the training result for the property `prop`.

## Details & Options

- `CoAtNetTrain` calls `NetTrain`. The data and the property can take the forms that `NetTrain` accepts. The property can be `All`, a string or a list of strings.
- Networks without weights are initialised automatically.
- All options of `NetTrain` can be given, with one changed default:

| | | |
|---|---|---|
| `Method` | `{"ADAM", "LearningRate" -> 0.001}` | training method |

- The fixed arrays that select relative positions are never trained; the relative position bias tables are. Your own `LearningRateMultipliers` apply to the rest of the network.
- For a network built with `"MultiLabel" -> True`, give each target as a list of 0s and 1s, with one number per class.
- Use `TargetDevice -> "GPU"` for the larger variants if you have a supported GPU.

## Basic Examples

Train a small network to separate dark images from light images:

```wolfram
Needs["CoAtNet`"];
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
Needs["CoAtNet`"];
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 16], Table[make[0.7] -> "light", 16]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
losses = CoAtNetTrain[net, data, "RoundLossList", MaxTrainingRounds -> 10, BatchSize -> 8, RandomSeeding -> 1];
ListLinePlot[losses, AxesLabel -> {"round", "loss"}]
```

Expected: a plot of ten losses that falls overall.

Train a network where one image can have several labels:

```wolfram
Needs["CoAtNet`"];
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
Needs["CoAtNet`"];
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 8], Table[make[0.7] -> "light", 8]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
CoAtNetTrain[net, data, Method -> "SGD", MaxTrainingRounds -> 2, BatchSize -> 8, RandomSeeding -> 1]
```

Expected: a trained `NetChain`.

### LearningRateMultipliers

Keep the first two stages fixed and train the rest:

```wolfram
Needs["CoAtNet`"];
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
Needs["CoAtNet`"];
SeedRandom[1];
train = RandomSample[ResourceData["MNIST", "TrainingData"], 2000];
test = RandomSample[ResourceData["MNIST", "TestData"], 500];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 32, "InputChannels" -> 1, "Classes" -> Range[0, 9]];
trained = CoAtNetTrain[net, train, MaxTrainingRounds -> 5, BatchSize -> 32, RandomSeeding -> 1];
N[Mean[Boole[MapThread[SameQ, {trained[Keys[test]], Values[test]}]]]]
```

Expected: `0.898` under Wolfram Engine 15.0, far above the 0.1 that guessing would score. After 5 rounds on 2,000 images, about 90% of new digits are classified correctly.

## Possible Issues

The property must come before the options:

```wolfram
Needs["CoAtNet`"];
SeedRandom[1];
make[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = Join[Table[make[0.2] -> "dark", 8], Table[make[0.7] -> "light", 8]];
net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
CoAtNetTrain[net, data, All, MaxTrainingRounds -> 2, BatchSize -> 8, RandomSeeding -> 1]
```

Expected: a `NetTrainResultsObject`. With `All` after the options, the input is returned unchanged.

## See Also

`CoAtNet`, `CoAtNetFeatureExtractor`, `NetTrain`, `LearningRateMultipliers`
