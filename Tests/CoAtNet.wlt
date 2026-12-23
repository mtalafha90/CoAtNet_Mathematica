(* Run with: wolframscript -file Tests/RunTests.wls   (from the repository root) *)

Needs["CoAtNet`", FileNameJoin[{DirectoryName[$TestFileName], "..", "Kernel", "CoAtNet.wl"}]];

randomImage[{h_, w_}] := Image[RandomReal[1, {h, w, 3}], ColorSpace -> "RGB"];

(* --- variants and configuration --------------------------------------------------- *)

VerificationTest[
  SubsetQ[CoAtNetVariants[], {"CoAtNet-0", "CoAtNet-1", "CoAtNet-2", "CoAtNet-3", "CoAtNet-4"}],
  True, TestID -> "variants-listed"]

VerificationTest[
  CoAtNetConfig["CoAtNet-0"][[{"Blocks", "Channels", "Layout"}]],
  <|"Blocks" -> {2, 2, 3, 5, 2}, "Channels" -> {64, 96, 192, 384, 768}, "Layout" -> {"C", "C", "T", "T"}|>,
  TestID -> "coatnet0-config"]

VerificationTest[
  CoAtNetConfig["CoAtNet-0", "HeadDimension" -> 64]["HeadDimension"], 64, TestID -> "config-override"]

VerificationTest[CoAtNetConfig["NoSuchNet"], $Failed, {CoAtNet::variant}, TestID -> "unknown-variant"]

VerificationTest[CoAtNet["CoAtNet-Nano", "InputSize" -> 100], $Failed, {CoAtNet::size}, TestID -> "size-must-be-multiple-of-32"]

VerificationTest[
  CoAtNet[CoAtNetConfig["CoAtNet-Nano", "HeadDimension" -> 48]], $Failed, {CoAtNet::heads}, TestID -> "heads-must-divide"]

(* --- building blocks, checked numerically ------------------------------------------ *)

(* The package's layer normalisation: over the channels at each position. *)
VerificationTest[
  Module[{layer = NetInitialize[NormalizationLayer[1, 1, "Input" -> {4, 3, 3}]], x = RandomReal[{-2, 3}, {4, 3, 3}], mean, var},
    mean = Mean[x]; var = Mean[(# - mean)^2 & /@ x];
    Max[Abs[Normal[layer[x]] - ((# - mean) / Sqrt[var + 0.001] & /@ x)]] < 10.^-2],   (* 0.001: the layer's default "Epsilon" *)
  True, TestID -> "layernorm-over-channels"]

VerificationTest[
  Dimensions @ Normal @ ReplicateLayer[{3, 5}, 2, "Input" -> {4}][{1., 2., 3., 4.}], {4, 3, 5},
  TestID -> "replicate-vector-to-map"]

VerificationTest[
  Dimensions @ CoAtNet`Private`relativeCoordinates[3, 4], {2, 12, 12}, TestID -> "relative-coordinates-shape"]

VerificationTest[
  Module[{r = CoAtNet`Private`relativeCoordinates[3, 4]},
    {Max[Abs[r]] <= 1., r[[All, 5, 5]], r[[1]] == -Transpose[r[[1]]]}],
  {True, {0., 0.}, True}, TestID -> "relative-coordinates-values"]

(* With zero queries, keys and bias, attention is uniform: each output is the mean value. *)
VerificationTest[
  Module[{d = 2, n = 5, head, v, input},
    head = NetInitialize @ CoAtNet`Private`attentionHead[d, n];
    v = RandomReal[1, {d, n}];
    input = Join[ConstantArray[0., {2 d, n}], v, ConstantArray[0., {n, n}]];
    Max[Abs[Normal[head[input]] - Transpose[ConstantArray[Mean /@ v, n]]]] < 10.^-5],
  True, TestID -> "attention-uniform-when-no-signal"]

(* A strong bias towards one key makes every query copy that key's value. *)
VerificationTest[
  Module[{d = 2, n = 4, head, v, bias, input},
    head = NetInitialize @ CoAtNet`Private`attentionHead[d, n];
    v = RandomReal[1, {d, n}];
    bias = ConstantArray[0., {n, n}]; bias[[All, 3]] = 50.;
    input = Join[ConstantArray[0., {2 d, n}], v, bias];
    Max[Abs[Normal[head[input]] - Transpose[ConstantArray[v[[All, 3]], n]]]] < 10.^-4],
  True, TestID -> "attention-follows-bias"]

VerificationTest[
  Dimensions @ Normal @ NetInitialize[CoAtNet`Private`mbconvBlock[16, 32, {8, 8}, 2, CoAtNetConfig["CoAtNet-Nano"]]][
    RandomReal[1, {16, 8, 8}]],
  {32, 4, 4}, TestID -> "mbconv-halves-and-widens"]

VerificationTest[
  Dimensions @ Normal @ NetInitialize[CoAtNet`Private`transformerBlock[32, 64, {8, 8}, True, CoAtNetConfig["CoAtNet-Nano"]]][
    RandomReal[1, {32, 8, 8}]],
  {64, 4, 4}, TestID -> "transformer-halves-and-widens"]

VerificationTest[
  Dimensions @ Normal @ NetInitialize[CoAtNet`Private`transformerBlock[64, 64, {4, 4}, False, CoAtNetConfig["CoAtNet-Nano"]]][
    RandomReal[1, {64, 4, 4}]],
  {64, 4, 4}, TestID -> "transformer-keeps-size"]

(* --- whole networks ------------------------------------------------------------------ *)

VerificationTest[
  Module[{net = NetInitialize @ CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 10], p},
    p = net[randomImage[{64, 64}]];
    {Length[p], Abs[Total[p] - 1] < 10.^-4}],
  {10, True}, TestID -> "nano-classifier-probabilities"]

VerificationTest[
  Module[{net = NetInitialize @ CoAtNet["CoAtNet-Nano", "InputSize" -> {64, 96}, "Classes" -> {"cat", "dog", "owl"}]},
    MemberQ[{"cat", "dog", "owl"}, net[randomImage[{64, 96}]]]],
  True, TestID -> "nano-class-labels-rectangular"]

VerificationTest[
  Module[{net = NetInitialize @ CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 12, "MultiLabel" -> True], p},
    p = net[randomImage[{64, 64}]];
    {Length[p], AllTrue[p, 0 < # < 1 &], Abs[Total[p] - 1] > 10.^-3}],
  {12, True, True}, TestID -> "nano-multilabel-independent"]

VerificationTest[
  Dimensions @ NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Output" -> "FeatureMap"]][randomImage[{64, 64}]],
  {128, 2, 2}, TestID -> "nano-feature-map"]

VerificationTest[
  Dimensions @ NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Output" -> "Features"]][randomImage[{64, 64}]],
  {128}, TestID -> "nano-features"]

VerificationTest[
  Dimensions @ NetInitialize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "InputChannels" -> 5, "Classes" -> 4]][
    RandomReal[1, {5, 64, 64}]],
  {4}, TestID -> "raw-arrays-any-channels"]

VerificationTest[
  Module[{net = NetInitialize @ CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]},
    Dimensions @ CoAtNetFeatureExtractor[net][randomImage[{64, 64}]]],
  {128}, TestID -> "feature-extractor"]

(* The paper gives 25M parameters for CoAtNet-0 at 224; this implementation has about 24.4M. *)
VerificationTest[
  23*^6 < CoAtNetParameterCount[NetInitialize @ CoAtNet["CoAtNet-0"]] < 27*^6,
  True, TestID -> "coatnet0-parameter-count"]

(* At "InputSize" -> 32 stage 4 attends over one position; that is allowed without messages. *)
VerificationTest[
  Module[{net = CoAtNet["CoAtNet-Nano", "InputSize" -> 32, "InputChannels" -> 1, "Classes" -> 10]},
    Head @ CoAtNetFeatureExtractor @ CoAtNetTrain[net, Table[RandomImage[1, {32, 32}] -> RandomInteger[{1, 10}], 8],
      MaxTrainingRounds -> 1, BatchSize -> 4, TargetDevice -> "CPU", TrainingProgressReporting -> None]],
  NetChain, {}, TimeConstraint -> 300, TestID -> "smallest-input-size-is-quiet"]

(* Batch-norm running statistics are not counted, whether or not the net is initialised. *)
VerificationTest[
  Module[{net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]},
    {CoAtNetParameterCount[net], CoAtNetParameterCount[NetInitialize[net]]}],
  {247273, 247273}, TestID -> "parameter-count-leaves-out-running-statistics"]

(* CoAtNet-Nano has one Transformer block in each of S3 and S4, so two fixed arrays. *)
VerificationTest[
  Length @ CoAtNet`Private`fixedArrays[CoAtNet["CoAtNet-Nano", "InputSize" -> 64]],
  2, TestID -> "fixed-arrays-are-found"]

(* --- training ------------------------------------------------------------------------ *)

VerificationTest[
  Module[{net, data, result},
    SeedRandom[7];
    net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"a", "b"}];
    data = Join[
      Table[Image[ConstantArray[0.2, {64, 64, 3}] + RandomReal[0.05, {64, 64, 3}], ColorSpace -> "RGB"] -> "a", 8],
      Table[Image[ConstantArray[0.8, {64, 64, 3}] + RandomReal[0.05, {64, 64, 3}], ColorSpace -> "RGB"] -> "b", 8]];
    result = CoAtNetTrain[net, data, All, MaxTrainingRounds -> 30, BatchSize -> 4, TargetDevice -> "CPU",
      TrainingProgressReporting -> None];
    {result["RoundLossList"][[-1]] < result["RoundLossList"][[1]],
     Count[MapThread[SameQ, {result["TrainedNet"][data[[All, 1]]], data[[All, 2]]}], True] >= 14}],
  {True, True}, TimeConstraint -> 600, TestID -> "nano-learns-a-simple-task"]

(* The fixed relative-position arrays must not change during training. *)
VerificationTest[
  Module[{net, trained, before, after},
    SeedRandom[3];
    net = NetInitialize @ CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 2];
    trained = CoAtNetTrain[net, Table[randomImage[{64, 64}] -> RandomInteger[{1, 2}], 8],
      MaxTrainingRounds -> 2, BatchSize -> 4, TargetDevice -> "CPU", TrainingProgressReporting -> None];
    before = Normal @ NetExtract[net, {"stage3", 1, "attention", "relativePositions", "Array"}];
    after = Normal @ NetExtract[trained, {"stage3", 1, "attention", "relativePositions", "Array"}];
    before == after],
  True, TimeConstraint -> 300, TestID -> "relative-positions-stay-fixed"]

(* The caller's own Method and a single learning rate multiplier are both accepted. *)
VerificationTest[
  Module[{net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 2]},
    Head @ CoAtNetTrain[net, Table[randomImage[{64, 64}] -> RandomInteger[{1, 2}], 8],
      Method -> "SGD", LearningRateMultipliers -> 0.5, MaxTrainingRounds -> 1, BatchSize -> 4,
      TargetDevice -> "CPU", TrainingProgressReporting -> None]],
  NetChain, TimeConstraint -> 300, TestID -> "train-accepts-own-options"]
