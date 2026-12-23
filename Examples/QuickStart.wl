(* A small end-to-end example on invented images: two classes that differ in brightness.
   Run with: wolframscript -file Examples/QuickStart.wl   (from the repository root) *)

Get[FileNameJoin[{DirectoryName[$InputFileName], "..", "Kernel", "CoAtNet.wl"}]];

SeedRandom[1];
makeImage[level_] := Image[ConstantArray[level, {64, 64, 3}] + RandomReal[0.1, {64, 64, 3}], ColorSpace -> "RGB"];
data = RandomSample @ Join[Table[makeImage[0.25] -> "dark", 40], Table[makeImage[0.75] -> "light", 40]];
{train, test} = TakeDrop[data, 64];

net = CoAtNet["CoAtNet-Nano", "InputSize" -> 64, "Classes" -> {"dark", "light"}];
Print["learnable numbers: ", CoAtNetParameterCount[NetInitialize[net]]];

trained = CoAtNetTrain[net, train, MaxTrainingRounds -> 20, BatchSize -> 8, TrainingProgressReporting -> None];
accuracy = Mean @ Boole @ MapThread[SameQ, {trained[test[[All, 1]]], test[[All, 2]]}];
Print["test accuracy: ", accuracy];

features = CoAtNetFeatureExtractor[trained];
Print["feature vector length: ", Length[features[test[[1, 1]]]]];
