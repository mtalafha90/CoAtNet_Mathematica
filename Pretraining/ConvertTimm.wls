#!/usr/bin/env wolframscript
(* Converts timm CoAtNet weights, exported by ExportTimm.py, into a CoAtNet "-rw" network.
   From the repository root:

     python Pretraining/ExportTimm.py coatnet_0_rw_224.sw_in1k runs/timm
     wolframscript -file Pretraining/ConvertTimm.wls runs/timm/coatnet_0_rw_224.sw_in1k.h5 CoAtNet-0-rw runs/timm

   The arguments are the .h5 file, the CoAtNet variant it matches, and the output folder.
   Every array of the network is filled from the timm tensor of the same layer, and every
   timm tensor must be used. The converted network is then run on the reference input saved
   by ExportTimm.py, and its logits must match timm's. The script writes the classifier
   <variant>_ImageNet-1k_224.wlnet (image in, class out) and <variant>_summary.json. *)

Get[FileNameJoin[{DirectoryName[$InputFileName], "..", "Kernel", "CoAtNet.wl"}]];

fail[text__] := (Print["Error: ", text]; Exit[2]);

If[Length[$ScriptCommandLine] =!= 4, fail["give the .h5 file, the variant and the output folder"]];
{h5, variant, out} = Rest[$ScriptCommandLine];
h5 = ExpandFileName[h5]; out = ExpandFileName[out];
If[!FileExistsQ[h5], fail[h5, " does not exist"]];
cfg = CoAtNetConfig[variant];
If[FailureQ[cfg] || cfg["Style"] =!= "timm-rw", fail[variant, " is not a timm-rw variant: ", Select[CoAtNetVariants[], StringEndsQ["-rw"]]]];
Quiet @ CreateDirectory[out];

attributes = Import[h5, "Attributes"]["/"];
classes = ImportString[attributes["classes"], "RawJSON"];
timmNames = StringDrop[Select[Import[h5, "Datasets"], StringStartsQ["/weights/"]], 9];
tensor[name_] := Import[h5, {"Datasets", "/weights/" <> name}];

(* ---- names ------------------------------------------------------------------------------ *)

arrayName = <|"Weights" -> "weight", "Biases" -> "bias", "Scaling" -> "weight",
  "MovingMean" -> "running_mean", "MovingVariance" -> "running_var"|>;

mbconvModule = <|"preNorm" -> "pre_norm", "expand" -> "conv1_1x1", "bn1" -> "norm1", "depthwise" -> "conv2_kxk",
  "se" -> If[TrueQ[cfg["SqueezeEarly"]], "se_early", "se"], "bn2" -> "norm2", "project" -> "conv3_1x1",
  "shortcutProject" -> "shortcut.expand"|>;

(* The timm name of one array of the network, given its position, e.g.
   {"stage3", 1, "attention", "qkv", "Weights"} -> "stages.2.blocks.0.attn.qkv.weight". *)
timmName[{"stem", i_, a_}] := StringRiffle[{"stem", <|1 -> "conv1", 2 -> "norm1", 4 -> "conv2"|>[i], arrayName[a]}, "."];
timmName[{"head", "norm", a_}] := "norm." <> arrayName[a];
timmName[{"head", "classifier", a_}] := "head.fc." <> arrayName[a];
timmName[{s_String /; StringStartsQ[s, "stage"], b_Integer, rest__}] := Module[{n = ToExpression[StringDrop[s, 5]], module},
  module = If[cfg["Layout"][[n]] === "C",
    Replace[{rest}, {
      {"se", fc_, a_} :> mbconvModule["se"] <> "." <> fc <> "." <> arrayName[a],
      {layer_, a_} :> mbconvModule[layer] <> "." <> arrayName[a]}],
    Replace[{rest}, {
      {"norm1", a_} :> If[b == 1, "norm1.norm.", "norm1."] <> arrayName[a],
      {"norm2", a_} :> "norm2." <> arrayName[a],
      {"attention", "qkv", a_} :> "attn.qkv." <> arrayName[a],
      {"attention", "output", a_} :> "attn.proj." <> arrayName[a],
      {"attention", "bias", "table", "Array"} :> "attn.rel_pos.relative_position_bias_table",
      {"mlp", i_, a_} :> "mlp." <> <|1 -> "fc1", 3 -> "fc2"|>[i] <> "." <> arrayName[a],
      {"shortcutProject", a_} :> "shortcut.expand." <> arrayName[a]}]];
  StringRiffle[{"stages", n - 1, "blocks", b - 1, module}, "."]
];

(* The timm tensor in the shape of the network's array. timm keeps a bias table as
   {(2h - 1) (2w - 1), heads}; here it is {heads, 2h - 1, 2w - 1}. 1x1 convolutions that are
   linear layers here only lose their trailing 1 x 1. *)
convert[key_, dims_] := Module[{name = timmName[key], t},
  If[!StringQ[name] || !MemberQ[timmNames, name], fail["no timm tensor for ", key, " (looked for ", name, ")"]];
  t = tensor[name];
  If[MatchQ[key, {___, "table", "Array"}],
    t = Transpose[ArrayReshape[t, Append[Rest[dims], First[dims]]], {2, 3, 1}],
    If[Times @@ Dimensions[t] =!= Times @@ dims, fail[name, " has dimensions ", Dimensions[t], ", the network needs ", dims]];
    t = ArrayReshape[t, dims]];
  name -> (key -> NumericArray[t, "Real32"])
];

(* ---- conversion ------------------------------------------------------------------------- *)

logitsNet = CoAtNet[variant, "Classes" -> Length[classes], "Encoder" -> None, "Output" -> "Logits"];
dims = MohammedTalafha1`CoAtNet`Private`arrayDimensions[logitsNet];
dims = KeySelect[dims, !MatchQ[#, {___, "rowSelect" | "columnSelect", "Array"}] &];   (* fixed, built in *)
converted = KeyValueMap[convert, dims];
unused = Complement[timmNames, Keys[converted]];
If[unused =!= {}, fail["timm tensors left unused: ", unused]];
If[!DuplicateFreeQ[Keys[converted]], fail["a timm tensor was used twice"]];
rules = Values[converted];
Print["filled ", Length[rules], " arrays from ", Length[timmNames], " timm tensors"];

logitsNet = NetReplacePart[logitsNet, rules];
input = Import[h5, {"Datasets", "/reference/input"}];
reference = Import[h5, {"Datasets", "/reference/logits"}];
logits = logitsNet[input, TargetDevice -> "CPU"];
maxError = Max[Abs[logits - reference]];
sameTop5 = And @@ MapThread[Ordering[#1, -5] === Ordering[#2, -5] &, {logits, reference}];
Print["largest logit difference from timm: ", maxError, " (logits range ", MinMax[reference], "); same top 5: ", sameTop5];
If[!(maxError < 10.^-3 && sameTop5), fail["the converted network does not match timm"]];

(* ---- classifier and summary --------------------------------------------------------------- *)

net = NetReplacePart[CoAtNet[variant, "Classes" -> classes], rules];
file = FileNameJoin[{out, variant <> "_ImageNet-1k_224.wlnet"}];
Export[file, net];
summary = <|
  "File" -> FileNameTake[file], "SHA256" -> FileHash[file, "SHA256", All, "HexString"], "Bytes" -> FileByteCount[file],
  "Variant" -> variant, "TimmModel" -> attributes["model"], "TimmVersion" -> attributes["timm"],
  "Parameters" -> CoAtNetParameterCount[net], "InputSize" -> 224, "Classes" -> Length[classes],
  "LargestLogitDifference" -> maxError, "WolframVersion" -> $VersionNumber, "Date" -> DateString["ISODateTime"]
|>;
Export[FileNameJoin[{out, variant <> "_summary.json"}], summary, "RawJSON"];
Print["saved ", file];
