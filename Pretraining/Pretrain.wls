#!/usr/bin/env wolframscript
(* Trains a CoAtNet network, from scratch or from pretrained weights, and saves it. From the
   repository root:

     wolframscript -file Pretraining/Pretrain.wls --data CIFAR-100 --variant CoAtNet-0 --size 64 --rounds 100 --out runs/c0-cifar100
     wolframscript -file Pretraining/Pretrain.wls --data CIFAR-100 --variant CoAtNet-0-rw --from ImageNet-1k --size 128 --rounds 15 --lr 0.0001 --out runs/c0rw-cifar100

   --data       "CIFAR-100", "CIFAR-10", or a folder with train/ and val/ subfolders that each
                hold one folder of images per class (the usual ImageNet layout)
   --variant    a name from CoAtNetVariants[]                                  (CoAtNet-0)
   --from       start from these weights instead of from scratch: the data of a
                CoAtNetPretrained network of the variant, e.g. "ImageNet-1k", or a
                .wlnet file of the variant. They are resized to --size, and the
                classifier starts afresh unless it has the same classes.
   --size       input height and width, a multiple of 32                       (64)
   --rounds     passes over the training images                                (100)
   --batch      batch size                                                     (128)
   --lr         Adam learning rate                                             (0.001)
   --warmup     fraction of the batches with a rising learning rate            (0.05)
   --smoothing  label smoothing                                                (0.1)
   --depth      stochastic depth rate of the last block                        (0.1)
   --l2         L2 regularisation                                              (0.00005)
   --validate   rounds between measurements on the held-out images             (1)
   --checkpoint rounds between saved checkpoints; the last two are kept       (5)
   --device     "GPU" or "CPU"                                                 (GPU)
   --out        folder for the log, checkpoints, final network and summary    (runs/pretrain)
   --resume     continue from the last checkpoint in --out (--from is then not used)

   The recipe follows the CoAtNet paper where Wolfram allows: Adam with a warm-up and cosine
   decay, label smoothing and stochastic depth, plus random crops and flips. Wolfram has no
   decoupled weight decay, so L2 regularisation stands in for it. On --resume the learning
   rate schedule continues where it stopped, but Adam's running averages start again. *)

Get[FileNameJoin[{DirectoryName[$InputFileName], "..", "Kernel", "CoAtNet.wl"}]];

$defaults = <|
  "data" -> "CIFAR-100", "variant" -> "CoAtNet-0", "size" -> "64", "rounds" -> "100", "batch" -> "128",
  "lr" -> "0.001", "warmup" -> "0.05", "smoothing" -> "0.1", "depth" -> "0.1", "l2" -> "0.00005",
  "validate" -> "1", "checkpoint" -> "5", "device" -> "GPU", "out" -> "runs/pretrain", "from" -> ""
|>;

fail[text__] := (Print["Error: ", text]; Exit[2]);

parseArguments[list_List] := Module[{found = <||>, rest = list},
  While[rest =!= {},
    Which[
      First[rest] === "--resume", found["resume"] = True; rest = Rest[rest],
      StringStartsQ[First[rest], "--"] && Length[rest] >= 2 && KeyExistsQ[$defaults, StringDrop[First[rest], 2]],
        found[StringDrop[First[rest], 2]] = rest[[2]]; rest = Drop[rest, 2],
      True, fail["unknown or incomplete argument ", First[rest]]
    ]];
  found
];

opt = Join[$defaults, <|"resume" -> False|>, parseArguments[Rest[$ScriptCommandLine]]];
number[key_] := With[{x = Quiet @ ToExpression[opt[key]]}, If[NumericQ[x], x, fail["--", key, " must be a number"]]];
{size, rounds, batch, lr, warmup, smoothing, depth, l2, validateEvery, checkpointEvery} =
  number /@ {"size", "rounds", "batch", "lr", "warmup", "smoothing", "depth", "l2", "validate", "checkpoint"};
device = opt["device"];
out = ExpandFileName[opt["out"]];
Quiet @ CreateDirectory[out];
logFile = FileNameJoin[{out, "log.txt"}];
log[parts__] := Module[{line = StringJoin[DateString["ISODateTime"], "  ", ToString /@ {parts}], stream},
  Print[line]; stream = OpenAppend[logFile]; WriteLine[stream, line]; Close[stream]];

(* ---- data ------------------------------------------------------------------------------ *)

(* Built-in datasets: 32 x 32 images, kept as byte arrays and augmented on the fly with a
   random crop from the image padded by an eighth of its side (reflected), and a flip. *)
builtinData[name_] := Module[{train, test, arrays, labels, side, pad, augment},
  train = ResourceData[name, "TrainingData"];
  test = ResourceData[name, "TestData"];
  arrays = ImageData[#, "Byte"] & /@ Keys[train];
  labels = Values[train];
  side = Length[First[arrays]]; pad = Round[side / 8];
  augment[a_] := Module[{p = ArrayPad[a, {{pad, pad}, {pad, pad}, {0, 0}}, "Reflected"], i, j, crop},
    {i, j} = RandomInteger[{1, 2 pad + 1}, 2];
    crop = p[[i ;; i + side - 1, j ;; j + side - 1]];
    Image[If[RandomReal[] < 0.5, Reverse /@ crop, crop], "Byte", ColorSpace -> "RGB"]];
  <|
    "Classes" -> Union[labels], "TrainingCount" -> Length[arrays], "Test" -> test,
    "Batch" -> Function[n, With[{idx = RandomInteger[{1, Length[arrays]}, n]}, Thread[(augment /@ arrays[[idx]]) -> labels[[idx]]]]]
  |>
];

(* A folder dataset: images are read from disk for every batch, then cropped to a random
   square covering 35% to 100% of the shorter side's square, and flipped half the time. *)
imageFiles[dir_] := FileNames[{"*.jpg", "*.jpeg", "*.JPEG", "*.JPG", "*.png", "*.PNG"}, dir];
folderData[root_] := Module[{trainDir, valDir, classes, train, val, augment},
  {trainDir, valDir} = FileNameJoin[{root, #}] & /@ {"train", "val"};
  If[!DirectoryQ[trainDir] || !DirectoryQ[valDir], fail[root, " must contain train/ and val/ folders"]];
  classes = Sort[FileBaseName /@ Select[FileNames[All, trainDir], DirectoryQ]];
  If[classes === {}, fail[trainDir, " has no class folders"]];
  train = Flatten[Thread[imageFiles[FileNameJoin[{trainDir, #}]] -> #] & /@ classes];
  val = Flatten[Thread[(File /@ imageFiles[FileNameJoin[{valDir, #}]]) -> #] & /@ classes];
  augment[file_] := Module[{image = ColorConvert[Import[file], "RGB"], w, h, side, x, y},
    {w, h} = ImageDimensions[image];
    side = Round[Min[w, h] Sqrt[RandomReal[{0.35, 1}]]];
    {x, y} = {RandomInteger[{0, w - side}], RandomInteger[{0, h - side}]};
    image = ImageResize[ImageTake[image, {y + 1, y + side}, {x + 1, x + side}], {size, size}];
    If[RandomReal[] < 0.5, ImageReflect[image, Left -> Right], image]];
  <|
    "Classes" -> classes, "TrainingCount" -> Length[train], "Test" -> val,
    "Batch" -> Function[n, With[{picked = RandomChoice[train, n]}, Thread[(augment /@ Keys[picked]) -> Values[picked]]]]
  |>
];

data = If[MemberQ[{"CIFAR-100", "CIFAR-10"}, opt["data"]], builtinData[opt["data"]], folderData[ExpandFileName[opt["data"]]]];
classes = data["Classes"];
batchesPerRound = Ceiling[data["TrainingCount"] / batch];

(* ---- network, or the last checkpoint ------------------------------------------------- *)

(* The new network with the weights of a trained one of the same variant, resized to the new
   input size. Its classifier is only taken over if it has the same classes. *)
classLabels[n_] := Quiet @ Check[NetExtract[NetExtract[n, "Output"], "Labels"], None];
startFrom[new_, from_] := Module[{source, count, resized, arrays},
  source = If[StringEndsQ[from, ".wlnet"], Import[ExpandFileName[from]], CoAtNetPretrained[opt["variant"], from]];
  If[Head[source] =!= NetChain, fail["could not load ", from]];
  count = Length @ Normal @ NetExtract[source, {"head", "classifier", "Biases"}];
  resized = CoAtNetResize[source, CoAtNet[opt["variant"], "InputSize" -> size, "Classes" -> count]];
  If[FailureQ[resized], fail[from, " is not a ", opt["variant"], " network"]];
  arrays = MohammedTalafha1`CoAtNet`Private`arrayTable[resized];
  If[classLabels[source] =!= classes, arrays = KeySelect[arrays, !MatchQ[#, {"head", "classifier", _}] &]];
  NetReplacePart[new, Normal[arrays]]
];

checkpoints[] := SortBy[FileNames["round-*.wlnet", out], FileBaseName];
roundOf[file_] := ToExpression @ StringDrop[FileBaseName[file], 6];
done = 0;
If[TrueQ[opt["resume"]] && checkpoints[] =!= {},
  done = roundOf[Last[checkpoints[]]];
  net = Import[Last[checkpoints[]]];
  log["resuming from ", FileNameTake[Last[checkpoints[]]], " after round ", done],
  net = CoAtNet[opt["variant"], "InputSize" -> size, "Classes" -> classes, "StochasticDepth" -> depth];
  If[FailureQ[net], fail["could not build ", opt["variant"]]];
  If[opt["from"] =!= "", net = startFrom[net, opt["from"]]];
  log[If[opt["from"] === "", "new ", "pretrained (" <> opt["from"] <> ") "], opt["variant"], " at ", size, " x ", size, ", ", Length[classes], " classes, ",
    CoAtNetParameterCount[net], " parameters; ", data["TrainingCount"], " training images, ",
    Length[data["Test"]], " held-out images; arguments ", Normal[KeyDrop[opt, "resume"]]]
];
If[done >= rounds, fail["the checkpoints already cover ", rounds, " rounds"]];

(* The schedule spans all rounds, so a resumed run continues where it stopped. *)
schedule[b_, _] := MohammedTalafha1`CoAtNet`Private`learningRateFactor[warmup, "Cosine"][b + done batchesPerRound, rounds batchesPerRound];

saveCheckpoint[trainedNet_, round_] := Module[{files},
  Export[FileNameJoin[{out, "round-" <> IntegerString[round, 10, 4] <> ".wlnet"}], trainedNet];
  files = checkpoints[];
  Scan[DeleteFile, Drop[files, -Min[2, Length[files]]]]   (* keep the last two *)
];

progress[info_] := Module[{round = done + info["Round"], validation},
  validation = Lookup[info, "ValidationMeasurements", <||>];
  log["round ", round, "/", rounds,
    "  loss ", NumberForm[info["RoundLoss"], 4],
    "  error ", NumberForm[Lookup[Lookup[info, "RoundMeasurements", <||>], "ErrorRate", Missing[]], 4],
    "  held-out loss ", NumberForm[Lookup[validation, "Loss", Missing[]], 4],
    "  held-out error ", NumberForm[Lookup[validation, "ErrorRate", Missing[]], 4]];
  If[round == rounds, trained = info["Net"]];
  If[Mod[round, checkpointEvery] == 0 && round < rounds, saveCheckpoint[info["Net"], round]]
];
trained = None;

{seconds, result} = AbsoluteTiming @ CoAtNetTrain[net, {data["Batch"][#BatchSize] &, "RoundLength" -> data["TrainingCount"]}, All,
  Method -> {"ADAM", "LearningRate" -> lr, "L2Regularization" -> l2, "LearningRateSchedule" -> schedule},
  "LabelSmoothing" -> smoothing,
  MaxTrainingRounds -> rounds - done, BatchSize -> batch, TargetDevice -> device,
  ValidationSet -> {data["Test"], "Interval" -> Quantity[validateEvery, "Rounds"]},
  TrainingProgressMeasurements -> {"ErrorRate"},
  TrainingProgressFunction -> {progress, "Interval" -> Quantity[1, "Rounds"]},
  TrainingProgressReporting -> None
];
If[Head[result] =!= NetTrainResultsObject, fail["training failed: ", result]];

(* ---- final network and summary ---------------------------------------------------------- *)

(* `trained` is the network after the last round, kept by progress: the results object does not
   hold it. Its "TrainedNet" would be the round that did best on the held-out images, and its
   accuracy on those same images would then be slightly too high. *)
If[Head[trained] =!= NetChain, fail["training stopped before round ", rounds, "; continue with --resume"]];
name = StringRiffle[{opt["variant"], If[StringQ[opt["data"]] && StringFreeQ[opt["data"], "/"], opt["data"], FileBaseName[opt["data"]]], ToString[size]}, "_"];
file = FileNameJoin[{out, name <> ".wlnet"}];
Export[file, trained];

test = data["Test"];
probabilities = trained[Keys[test], "Probabilities", BatchSize -> batch, TargetDevice -> device];
top[k_] := N @ Mean @ Boole @ MapThread[MemberQ[Keys[TakeLargest[#1, UpTo[k]]], #2] &, {probabilities, Values[test]}];
summary = <|
  "File" -> FileNameTake[file], "SHA256" -> FileHash[file, "SHA256", All, "HexString"], "Bytes" -> FileByteCount[file],
  "Variant" -> opt["variant"], "From" -> If[opt["from"] === "", Null, opt["from"]], "Data" -> opt["data"], "InputSize" -> size, "Classes" -> Length[classes],
  "Parameters" -> CoAtNetParameterCount[trained],
  "Rounds" -> rounds, "BatchSize" -> batch, "LearningRate" -> lr, "Warmup" -> warmup, "LabelSmoothing" -> smoothing,
  "StochasticDepth" -> depth, "L2Regularization" -> l2,
  "HeldOutTop1" -> top[1], "HeldOutTop5" -> top[5], "HeldOutCount" -> Length[test],
  "TrainingSeconds" -> Round[seconds], "ResumedAfterRound" -> done,
  "WolframVersion" -> $VersionNumber, "Date" -> DateString["ISODateTime"]
|>;
Export[FileNameJoin[{out, "summary.json"}], summary, "RawJSON"];
log["done: held-out top-1 ", summary["HeldOutTop1"], ", top-5 ", summary["HeldOutTop5"], "; saved ", file];
