(* Run with: wolframscript -file Tests/RunTests.wls   (from the repository root) *)

Needs["MohammedTalafha1`CoAtNet`", FileNameJoin[{DirectoryName[$TestFileName], "..", "Kernel", "CoAtNet.wl"}]];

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

(* The relative bias is the paper's table lookup: query (i1, j1) and key (i2, j2) get
   table[[head, i1 - i2 + h, j1 - j2 + w]]. *)
VerificationTest[
  Function[{h, w},
    Module[{bias, table, direct},
      bias = NetInitialize @ MohammedTalafha1`CoAtNet`Private`relativeBias[3, {h, w}];
      table = RandomReal[{-1, 1}, {3, 2 h - 1, 2 w - 1}];
      bias = NetReplacePart[bias, {"table", "Array"} -> table];
      direct = ArrayReshape[
        Table[table[[k, i1 - i2 + h, j1 - j2 + w]], {k, 3}, {i1, h}, {j1, w}, {i2, h}, {j2, w}], {3, h w, h w}];
      Max[Abs[Normal[bias[]] - direct]] < 10.^-6]
  ] @@@ {{1, 1}, {2, 3}, {4, 4}},
  {True, True, True}, TestID -> "relative-bias-is-table-lookup"]

(* With zero queries, keys and bias, attention is uniform: each output is the mean value. *)
VerificationTest[
  Module[{d = 2, n = 5, head, v, input},
    head = NetInitialize @ MohammedTalafha1`CoAtNet`Private`attentionHead[d, n];
    v = RandomReal[1, {d, n}];
    input = Join[ConstantArray[0., {2 d, n}], v, ConstantArray[0., {n, n}]];
    Max[Abs[Normal[head[input]] - Transpose[ConstantArray[Mean /@ v, n]]]] < 10.^-5],
  True, TestID -> "attention-uniform-when-no-signal"]

(* A strong bias towards one key makes every query copy that key's value. *)
VerificationTest[
  Module[{d = 2, n = 4, head, v, bias, input},
    head = NetInitialize @ MohammedTalafha1`CoAtNet`Private`attentionHead[d, n];
    v = RandomReal[1, {d, n}];
    bias = ConstantArray[0., {n, n}]; bias[[All, 3]] = 50.;
    input = Join[ConstantArray[0., {2 d, n}], v, bias];
    Max[Abs[Normal[head[input]] - Transpose[ConstantArray[v[[All, 3]], n]]]] < 10.^-4],
  True, TestID -> "attention-follows-bias"]

VerificationTest[
  Dimensions @ Normal @ NetInitialize[MohammedTalafha1`CoAtNet`Private`mbconvBlock[16, 32, {8, 8}, 2, CoAtNetConfig["CoAtNet-Nano"]]][
    RandomReal[1, {16, 8, 8}]],
  {32, 4, 4}, TestID -> "mbconv-halves-and-widens"]

VerificationTest[
  Dimensions @ Normal @ NetInitialize[MohammedTalafha1`CoAtNet`Private`transformerBlock[32, 64, {8, 8}, True, CoAtNetConfig["CoAtNet-Nano"]]][
    RandomReal[1, {32, 8, 8}]],
  {64, 4, 4}, TestID -> "transformer-halves-and-widens"]

VerificationTest[
  Dimensions @ Normal @ NetInitialize[MohammedTalafha1`CoAtNet`Private`transformerBlock[64, 64, {4, 4}, False, CoAtNetConfig["CoAtNet-Nano"]]][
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
  {246633, 246633}, TestID -> "parameter-count-leaves-out-running-statistics"]

(* CoAtNet-Nano has one Transformer block in each of S3 and S4, each with two fixed selection arrays. *)
VerificationTest[
  Last /@ Keys @ MohammedTalafha1`CoAtNet`Private`fixedArrays[CoAtNet["CoAtNet-Nano", "InputSize" -> 64]],
  {"rowSelect", "columnSelect", "rowSelect", "columnSelect"}, TestID -> "fixed-arrays-are-found"]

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

(* Training changes the bias table but not the fixed selection arrays. *)
VerificationTest[
  Module[{net, trained, part},
    SeedRandom[3];
    net = NetInitialize @ CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 2];
    trained = CoAtNetTrain[net, Table[randomImage[{64, 64}] -> RandomInteger[{1, 2}], 8],
      MaxTrainingRounds -> 2, BatchSize -> 4, TargetDevice -> "CPU", TrainingProgressReporting -> None];
    part[n_, name_] := Normal @ NetExtract[n, {"stage3", 1, "attention", "bias", name, "Array"}];
    {part[net, "rowSelect"] == part[trained, "rowSelect"], part[net, "columnSelect"] == part[trained, "columnSelect"],
     part[net, "table"] != part[trained, "table"]}],
  {True, True, True}, TimeConstraint -> 300, TestID -> "selection-fixed-table-learned"]

(* The caller's own Method and a single learning rate multiplier are both accepted. *)
VerificationTest[
  Module[{net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 2]},
    Head @ CoAtNetTrain[net, Table[randomImage[{64, 64}] -> RandomInteger[{1, 2}], 8],
      Method -> "SGD", LearningRateMultipliers -> 0.5, MaxTrainingRounds -> 1, BatchSize -> 4,
      TargetDevice -> "CPU", TrainingProgressReporting -> None]],
  NetChain, TimeConstraint -> 300, TestID -> "train-accepts-own-options"]

(* --- training recipe ----------------------------------------------------------------- *)

brightness[level_] := Image[level + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];

(* Warm-up over the first quarter of 8 batches, then a cosine fall towards 0. *)
VerificationTest[
  Table[MohammedTalafha1`CoAtNet`Private`learningRateFactor[0.25, "Cosine"][b, 8], {b, 0, 7}],
  N @ Join[{1/2, 1}, Table[(1 + Cos[Pi k / 6]) / 2, {k, 0, 5}]],
  SameTest -> (Max[Abs[#1 - #2]] < 10.^-12 &), TestID -> "warmup-then-cosine"]

VerificationTest[
  Table[MohammedTalafha1`CoAtNet`Private`learningRateFactor[0, None][b, 8], {b, 0, 7}], ConstantArray[1., 8],
  TestID -> "constant-learning-rate"]

(* The schedule reaches NetTrain: the last batch's learning rate is far below the first. *)
VerificationTest[
  Module[{r},
    SeedRandom[5];
    r = CoAtNetTrain[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 2],
      Table[randomImage[{64, 64}] -> RandomInteger[{1, 2}], 16], All, MaxTrainingRounds -> 4, BatchSize -> 4,
      "LearningRateWarmup" -> 0.25, "LearningRateDecay" -> "Cosine", TargetDevice -> "CPU", TrainingProgressReporting -> None];
    {MemberQ[Keys @ Rest @ r["OptimizationMethod"], "LearningRateSchedule"], r["FinalLearningRate"] < 10.^-4}],
  {True, True}, TimeConstraint -> 300, TestID -> "schedule-is-used"]

(* With smoothing 0.1 and two classes, the lowest possible loss is
   0.95 (-log 0.95) + 0.05 (-log 0.05), about 0.1985; without it, the loss falls towards 0. *)
VerificationTest[
  Module[{data, net, r},
    SeedRandom[1];
    data = Join[Table[brightness[0.2] -> "dark", 16], Table[brightness[0.7] -> "light", 16]];
    net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
    r = CoAtNetTrain[net, data, All, MaxTrainingRounds -> 15, BatchSize -> 8, "LabelSmoothing" -> 0.1,
      RandomSeeding -> 1, TargetDevice -> "CPU", TrainingProgressReporting -> None];
    {0.198 < r["FinalRoundLoss"] < 0.25, r["TrainedNet"][{brightness[0.2], brightness[0.7]}]}],
  {True, {"dark", "light"}}, TimeConstraint -> 300, TestID -> "label-smoothing-loss-floor"]

VerificationTest[
  Head @ CoAtNetTrain[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 2],
    Table[randomImage[{64, 64}] -> RandomInteger[{1, 2}], 8], "LabelSmoothing" -> 0.1,
    MaxTrainingRounds -> 1, BatchSize -> 4, TargetDevice -> "CPU", TrainingProgressReporting -> None],
  NetChain, TimeConstraint -> 300, TestID -> "label-smoothing-integer-classes"]

VerificationTest[
  Module[{net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 2], data = {randomImage[{64, 64}] -> 1}},
    {CoAtNetTrain[net, data, "LearningRateWarmup" -> 2],
     CoAtNetTrain[net, data, "LearningRateDecay" -> "Linear"],
     CoAtNetTrain[net, data, "LabelSmoothing" -> 1],
     CoAtNetTrain[net, data, "LearningRateDecay" -> "Cosine", Method -> {"ADAM", "LearningRateSchedule" -> (1 &)}],
     CoAtNetTrain[net, data, "LabelSmoothing" -> 0.1, LossFunction -> CrossEntropyLossLayer["Index"]],
     CoAtNetTrain[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 2, "MultiLabel" -> True], data,
       "LabelSmoothing" -> 0.1]}],
  ConstantArray[$Failed, 6],
  {CoAtNetTrain::warmup, CoAtNetTrain::decay, CoAtNetTrain::smooth, CoAtNetTrain::schedule,
   CoAtNetTrain::smoothloss, CoAtNetTrain::smoothnet},
  TestID -> "recipe-option-errors"]

(* --- resizing ------------------------------------------------------------------------ *)

(* A table that is linear in the offsets stays exactly linear when resized. *)
VerificationTest[
  Module[{table, resized, expected},
    table = Table[k + 0.5 (i - 4) - 0.25 (j - 4), {k, 2}, {i, 7}, {j, 7}];
    resized = MohammedTalafha1`CoAtNet`Private`resizeTable[table, {2, 11, 5}];
    expected = Table[k + 0.5 (1 + (i - 1) 6/10 - 4) - 0.25 (1 + (j - 1) 6/4 - 4), {k, 2}, {i, 11}, {j, 5}];
    Max[Abs[resized - expected]] < 10.^-12],
  True, TestID -> "resize-table-linear-exact"]

(* The middle of a table (offset 0) keeps its value, at any new size. *)
VerificationTest[
  Module[{table = RandomReal[1, {3, 7, 9}], centre},
    centre = table[[All, 4, 5]];
    Max[Abs[{MohammedTalafha1`CoAtNet`Private`resizeTable[table, {3, 11, 3}][[All, 6, 2]] - centre,
             MohammedTalafha1`CoAtNet`Private`resizeTable[table, {3, 1, 1}][[All, 1, 1]] - centre}]] < 10.^-12],
  True, TestID -> "resize-table-keeps-centre"]

VerificationTest[
  Module[{net, same, x},
    SeedRandom[2];
    net = NetInitialize @ CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3];
    same = CoAtNetResize[net, CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]];
    x = randomImage[{64, 64}];
    Max[Abs[net[x] - same[x]]]],
  0., TestID -> "resize-same-size-is-identical"]

VerificationTest[
  Module[{net, big},
    net = NetInitialize @ CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"a", "b"}];
    big = CoAtNetResize[net, CoAtNet["CoAtNet-Nano", "InputSize" -> {96, 128}, "Classes" -> {"a", "b"}]];
    {MemberQ[{"a", "b"}, big[randomImage[{96, 128}]]],
     Dimensions @ NetExtract[big, {"stage3", 1, "attention", "bias", "table", "Array"}],
     Normal @ NetExtract[big, {"stage2", 1, "expand", "Weights"}] == Normal @ NetExtract[net, {"stage2", 1, "expand", "Weights"}]}],
  {True, {2, 11, 15}, True}, TestID -> "resize-to-larger-rectangle"]

VerificationTest[
  Module[{net = NetInitialize @ CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 2]},
    {CoAtNetResize[net, CoAtNet["CoAtNet-Nano", "InputSize" -> 96, "Classes" -> 3]],
     CoAtNetResize[CoAtNet["CoAtNet-Nano", "InputSize" -> 64], CoAtNet["CoAtNet-Nano", "InputSize" -> 96]],
     CoAtNetResize[net, CoAtNet["CoAtNet-0", "InputSize" -> 96, "Classes" -> 2]]}],
  {$Failed, $Failed, $Failed}, {CoAtNetResize::shape, CoAtNetResize::init, CoAtNetResize::layers},
  TestID -> "resize-errors"]

(* --- stochastic depth ---------------------------------------------------------------- *)

(* In training each image's branch is dropped (0) or kept and scaled by 1 / (1 - p);
   in evaluation it passes unchanged. *)
VerificationTest[
  Module[{layer = NetInitialize @ MohammedTalafha1`CoAtNet`Private`dropPath[0.25, {3, 2, 2}], x, train, patterns},
    x = RandomReal[{0.5, 1}, {400, 3, 2, 2}];
    train = Normal @ layer[x, NetEvaluationMode -> "Train", RandomSeeding -> 1];
    patterns = Union /@ Round[Flatten /@ (train / x), 10.^-4];
    {Max[Abs[Normal[layer[x]] - x] / x] < 10.^-6,
     AllTrue[patterns, Length[#] == 1 && (Abs[First[#]] < 10.^-4 || Abs[First[#] - 4/3] < 10.^-4) &],
     0.15 < Count[patterns, {0.}] / 400. < 0.35}],
  {True, True, True}, TestID -> "drop-path-per-image"]

(* The rates rise linearly over the blocks of S1-S4: 0 (no layer), 0.1, 0.2, 0.3 for Nano;
   Transformer blocks drop the attention and the MLP branch. *)
VerificationTest[
  KeyValueMap[{#1, NetExtract[#2, "DropoutProbability"]} &,
    Select[Information[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "StochasticDepth" -> 0.3], "Layers"],
      Head[#] === DropoutLayer &]],
  {{{"stage2", 1, "dropPath", "keep"}, 0.1}, {{"stage3", 1, "dropPath1", "keep"}, 0.2},
   {{"stage3", 1, "dropPath2", "keep"}, 0.2}, {{"stage4", 1, "dropPath1", "keep"}, 0.3},
   {{"stage4", 1, "dropPath2", "keep"}, 0.3}},
  SameTest -> (#1[[All, 1]] === #2[[All, 1]] && Max[Abs[#1[[All, 2]] - #2[[All, 2]]]] < 10.^-12 &),
  TestID -> "drop-rates-rise-linearly"]

(* CoAtNet-0: 2 + 3 MBConv blocks with one branch each, 5 + 2 Transformer blocks with two,
   less the first block, whose rate is 0. Without the option nothing is added. *)
VerificationTest[
  {Count[Information[CoAtNet["CoAtNet-0", "StochasticDepth" -> 0.2], "Layers"], _DropoutLayer],
   Count[Information[CoAtNet["CoAtNet-0"], "Layers"], _DropoutLayer]},
  {18, 0}, TestID -> "drop-path-count"]

VerificationTest[
  Module[{net = NetInitialize @ CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3, "StochasticDepth" -> 0.5], image, train},
    image = randomImage[{64, 64}];
    train = net[ConstantArray[image, 20], NetEvaluationMode -> "Train", RandomSeeding -> 1];
    {net[image] == net[image], Length[Union[Round[train, 10.^-5]]] > 1}],
  {True, True}, TestID -> "stochastic-depth-only-in-training"]

VerificationTest[
  Head @ CoAtNetTrain[CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 2, "StochasticDepth" -> 0.2],
    Table[randomImage[{64, 64}] -> RandomInteger[{1, 2}], 8], MaxTrainingRounds -> 1, BatchSize -> 4,
    TargetDevice -> "CPU", TrainingProgressReporting -> None],
  NetChain, TimeConstraint -> 300, TestID -> "stochastic-depth-trains"]

VerificationTest[
  CoAtNet["CoAtNet-Nano", "StochasticDepth" -> 1], $Failed, {CoAtNet::depth}, TestID -> "stochastic-depth-range"]

(* --- pretrained networks ------------------------------------------------------------- *)

(* A small network stands in for the published weights, so no download is needed. *)
withPretrained[body_] := Module[{dir = CreateDirectory[], file, entry, result},
  file = FileNameJoin[{dir, "test.wlnet"}];
  Export[file, NetInitialize @ CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> 3]];
  entry = <|"File" -> "cached.wlnet", "SHA256" -> FileHash[file, "SHA256", All, "HexString"], "Bytes" -> FileByteCount[file],
    "InputSize" -> 64, "Classes" -> 3, "HeldOutTop1" -> 0.5, "HeldOutTop5" -> 0.9, "Origin" -> "test"|>;
  result = Block[{MohammedTalafha1`CoAtNet`Private`$pretrained = <|{"Nano", "Test"} -> entry|>, MohammedTalafha1`CoAtNet`Private`$pretrainedDirectory = dir},
    body[file]];
  DeleteDirectory[dir, DeleteContents -> True];
  result
];
SetAttributes[withPretrained, HoldFirst];

VerificationTest[
  CoAtNetPretrained["CoAtNet-0", "NoSuchData"], $Failed, {CoAtNetPretrained::unknown}, TestID -> "pretrained-unknown"]

VerificationTest[
  withPretrained[Function[file, {Head @ CoAtNetPretrained["Nano", "Test", "Source" -> file], CoAtNetPretrained["Nano", "Test"]}]],
  {NetChain, $Failed}, {CoAtNetPretrained::nosource}, TestID -> "pretrained-local-file-and-no-source"]

(* A download (here from a file URL) is cached under the entry's file name and checked. *)
VerificationTest[
  withPretrained[Function[file, Module[{url = "file://" <> file},
    {Head @ CoAtNetPretrained["Nano", "Test", "Source" -> url],
     FileExistsQ[FileNameJoin[{MohammedTalafha1`CoAtNet`Private`$pretrainedDirectory, "cached.wlnet"}]],
     Head @ CoAtNetPretrained["Nano", "Test", "Source" -> url]}]]],
  {NetChain, True, NetChain}, TestID -> "pretrained-download-is-cached"]

(* A file with the wrong checksum is refused; a given file is kept, a bad download is removed. *)
VerificationTest[
  withPretrained[Function[file, Module[{bad = file <> ".bad"},
    CopyFile[file, bad]; WriteString[OpenAppend[bad, BinaryFormat -> True], "x"]; Close[bad];
    {CoAtNetPretrained["Nano", "Test", "Source" -> bad], FileExistsQ[bad],
     CoAtNetPretrained["Nano", "Test", "Source" -> "file://" <> bad],
     FileExistsQ[FileNameJoin[{MohammedTalafha1`CoAtNet`Private`$pretrainedDirectory, "cached.wlnet"}]]}]]],
  {$Failed, True, $Failed, False}, {CoAtNetPretrained::hash, CoAtNetPretrained::hash}, TestID -> "pretrained-checksum"]

VerificationTest[
  withPretrained[Function[file, CoAtNetPretrained["Nano", "Test", "Source" -> "file:///no/such/file.wlnet"]]],
  $Failed, {CoAtNetPretrained::download}, TestID -> "pretrained-download-fails"]

VerificationTest[
  withPretrained[Function[file, Normal @ CoAtNetPretrained[]]],
  {<|"Variant" -> "Nano", "Data" -> "Test", "InputSize" -> 64, "Classes" -> 3, "Top1" -> 0.5, "Top5" -> 0.9, "MB" -> _, "Origin" -> "test"|>},
  SameTest -> MatchQ, TestID -> "pretrained-listing"]

(* Every published entry downloads from the weights repository into a file of its own name. *)
VerificationTest[
  AllTrue[Normal[MohammedTalafha1`CoAtNet`Private`$pretrained],
    StringStartsQ[#[[2, "URL"]], "https://github.com/mtalafha90/CoAtNet-Weights/releases/download/"] &&
    StringEndsQ[#[[2, "URL"]], "/" <> #[[2, "File"]]] && StringLength[#[[2, "SHA256"]]] == 64 &&
    (MemberQ[CoAtNetVariants[], #[[1, 1]]]) &],
  True, TestID -> "pretrained-entries-consistent"]

(* --- timm-compatible variants -------------------------------------------------------- *)

VerificationTest[
  {CoAtNetConfig["CoAtNet-0"]["Style"], CoAtNetConfig["CoAtNet-0-rw"][[{"Style", "Blocks", "StemWidth"}]]},
  {"Paper", <|"Style" -> "timm-rw", "Blocks" -> {2, 2, 3, 7, 2}, "StemWidth" -> 32|>}, TestID -> "rw-config"]

(* The same numbers of parameters as timm's coatnet_nano/0/1/2_rw_224 (sum of numel over
   model.parameters()), so every layer has the right shape. *)
VerificationTest[
  CoAtNetParameterCount[CoAtNet[#]] & /@ {"CoAtNet-Nano-rw", "CoAtNet-0-rw", "CoAtNet-1-rw", "CoAtNet-2-rw"},
  {15141244, 27435562, 41721502, 73868400}, TimeConstraint -> 300, TestID -> "rw-parameter-counts-match-timm"]

VerificationTest[
  Module[{net = NetInitialize @ CoAtNet["CoAtNet-Nano-rw", "InputSize" -> 64, "Classes" -> 5], p},
    p = net[randomImage[{64, 64}]];
    {Length[p], Abs[Total[p] - 1] < 10.^-4}],
  {5, True}, TimeConstraint -> 300, TestID -> "rw-classifier-runs"]

(* Biases only where timm has them; batch norms and layer norms with timm's epsilons. *)
VerificationTest[
  Module[{net = CoAtNet["CoAtNet-0-rw", "InputSize" -> 64]},
    {Keys @ Information[NetExtract[net, {"stage1", 1, "project"}], "Arrays"],
     Keys @ Information[NetExtract[net, {"stage3", 1, "shortcutProject"}], "Arrays"],
     NetExtract[net, {"stage1", 1, "bn1", "Epsilon"}], NetExtract[net, {"stage3", 1, "norm1", "Epsilon"}]}],
  {{{"Weights"}}, {{"Weights"}}, 10.^-5, 10.^-6}, SameTest -> (Max[Abs[Flatten[{#1[[3 ;;]] - #2[[3 ;;]]}]]] < 10.^-9 && #1[[;; 2]] === #2[[;; 2]] &),
  TestID -> "rw-biases-and-epsilons"]
