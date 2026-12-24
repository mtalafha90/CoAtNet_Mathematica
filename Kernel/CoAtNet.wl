(* ::Package:: *)

(* CoAtNet for the Wolfram Language: convolution and attention in one network.

   Dai, Liu, Le, Tan. "CoAtNet: Marrying Convolution and Attention for All Data
   Sizes." NeurIPS 2021. arXiv:2106.04803.

   The network has five stages. S0 is a convolutional stem, S1 and S2 are MBConv
   stages (depthwise convolution with squeeze-and-excitation), S3 and S4 are
   Transformer stages with relative attention. Each stage halves the height and
   width, so the input size must be a multiple of 32.

   Tensors are channel-first throughout: {channels, height, width}. *)

BeginPackage["MohammedTalafha1`CoAtNet`"];

CoAtNet::usage =
  "CoAtNet[\"name\"] builds an uninitialised CoAtNet network for the named variant (see CoAtNetVariants[]).\n" <>
  "CoAtNet[config] builds one from a configuration association (see CoAtNetConfig).\n" <>
  "Options: \"InputSize\", \"InputChannels\", \"Classes\", \"MultiLabel\", \"Encoder\", \"Output\", \"Dropout\", \"StochasticDepth\".";

CoAtNetConfig::usage =
  "CoAtNetConfig[\"name\"] gives the configuration association of a named variant; " <>
  "CoAtNetConfig[\"name\", key -> value, ...] gives it with some values changed.";

CoAtNetVariants::usage = "CoAtNetVariants[] lists the named variants.";

CoAtNetTrain::usage =
  "CoAtNetTrain[net, data, opts] trains a CoAtNet network with NetTrain, keeping the fixed " <>
  "offset-selection arrays fixed. Any NetTrain option may be given, and also " <>
  "\"LearningRateWarmup\", \"LearningRateDecay\" and \"LabelSmoothing\".";

CoAtNetResize::usage =
  "CoAtNetResize[net, template] gives template, a CoAtNet network built for another input size, " <>
  "with the weights of net; the relative position bias tables are interpolated to the new size.";

CoAtNetFeatureExtractor::usage =
  "CoAtNetFeatureExtractor[net] gives the part of a trained CoAtNet classifier that outputs the pooled feature vector.";

CoAtNetParameterCount::usage = "CoAtNetParameterCount[net] gives the number of learnable numbers in a CoAtNet network.";

CoAtNetPretrained::usage =
  "CoAtNetPretrained[] lists the pretrained networks with their accuracy.\n" <>
  "CoAtNetPretrained[\"variant\", \"data\"] gives the network pretrained on that data, downloading it on first use.";

CoAtNet::size = "\"InputSize\" must be two positive multiples of 32; got `1`.";
CoAtNet::variant = "Unknown CoAtNet variant `1`. Known variants: `2`.";
CoAtNet::heads = "Stage `1` has `2` channels, which is not a multiple of the head dimension `3`.";
CoAtNet::layout = "\"Layout\" must be a list of four stage types, each \"C\" (MBConv) or \"T\" (Transformer); got `1`.";
CoAtNet::config = "The configuration needs `1` block counts and channel counts (stem plus four stages); got `2` and `3`.";
CoAtNet::output = "\"Output\" must be \"Classifier\", \"Logits\", \"Features\" or \"FeatureMap\"; got `1`.";
CoAtNet::depth = "\"StochasticDepth\" must be a number from 0 to less than 1; got `1`.";

CoAtNetTrain::warmup = "\"LearningRateWarmup\" must be a number from 0 to 1; got `1`.";
CoAtNetTrain::decay = "\"LearningRateDecay\" must be None or \"Cosine\"; got `1`.";
CoAtNetTrain::schedule = "Give a learning rate schedule either in Method or with \"LearningRateWarmup\" and \"LearningRateDecay\", not both.";
CoAtNetTrain::smooth = "\"LabelSmoothing\" must be a number from 0 to less than 1; got `1`.";
CoAtNetTrain::smoothnet = "\"LabelSmoothing\" needs a single-label classifier, built with \"Output\" -> \"Classifier\" and \"MultiLabel\" -> False.";
CoAtNetTrain::smoothloss = "\"LabelSmoothing\" cannot be combined with LossFunction.";

CoAtNetResize::init = "The network to take the weights from must be initialised or trained.";
CoAtNetResize::layers = "The two networks have different layers. Build the template with the same variant, configuration and options, changing only \"InputSize\".";
CoAtNetResize::shape = "The array `1` has dimensions `2` in the network and `3` in the template. Build the template with the same variant, configuration and options, changing only \"InputSize\".";

CoAtNetPretrained::unknown = "There is no pretrained `1` for `2`. Available: `3`.";
CoAtNetPretrained::nosource = "The weights of `1` for `2` have not been published yet; give their file or URL with \"Source\".";
CoAtNetPretrained::download = "Could not download `1`.";
CoAtNetPretrained::hash = "The file `1` does not have the expected SHA-256 checksum, so it was not used.";

Begin["`Private`"];

(* ---------------------------------------------------------------------------------- *)
(* Variants                                                                              *)
(* ---------------------------------------------------------------------------------- *)

(* Block counts {L0, L1, L2, L3, L4} and channel counts {D0, ..., D4}, as in Table 3 of
   the paper. The paper prints 1026 for CoAtNet-2's last stage; 1024 is used here (and
   in the reference implementations). "CoAtNet-Nano" is not in the paper: it is a tiny
   network for tests and quick experiments. *)
$variants = <|
  "CoAtNet-0" -> <|"Blocks" -> {2, 2, 3, 5, 2}, "Channels" -> {64, 96, 192, 384, 768}|>,
  "CoAtNet-1" -> <|"Blocks" -> {2, 2, 6, 14, 2}, "Channels" -> {64, 96, 192, 384, 768}|>,
  "CoAtNet-2" -> <|"Blocks" -> {2, 2, 6, 14, 2}, "Channels" -> {128, 128, 256, 512, 1024}|>,
  "CoAtNet-3" -> <|"Blocks" -> {2, 2, 6, 14, 2}, "Channels" -> {192, 192, 384, 768, 1536}|>,
  "CoAtNet-4" -> <|"Blocks" -> {2, 2, 12, 28, 2}, "Channels" -> {192, 192, 384, 768, 1536}|>,
  "CoAtNet-Nano" -> <|"Blocks" -> {2, 1, 1, 1, 1}, "Channels" -> {16, 16, 32, 64, 128}|>,
  (* The "-rw" variants reproduce the CoAtNet networks of the PyTorch library timm
     (coatnet_*_rw_224, by Ross Wightman), so that its ImageNet weights can be loaded; see
     CoAtNetPretrained. They are not the paper's design: see "timm 'rw' variants" below. *)
  "CoAtNet-Nano-rw" -> <|"Blocks" -> {2, 3, 4, 6, 3}, "Channels" -> {64, 64, 128, 256, 512}, "StemWidth" -> 32,
    "Style" -> "timm-rw", "PreNormActivation" -> False, "StrideMode" -> "Pool", "SqueezeEarly" -> False,
    "SqueezeActivation" -> "SiLU", "OutputBias" -> True, "ShortcutBias" -> True|>,
  "CoAtNet-0-rw" -> <|"Blocks" -> {2, 2, 3, 7, 2}, "Channels" -> {64, 96, 192, 384, 768}, "StemWidth" -> 32,
    "Style" -> "timm-rw", "PreNormActivation" -> True, "StrideMode" -> "Pool", "SqueezeEarly" -> True,
    "SqueezeActivation" -> "ReLU", "OutputBias" -> False, "ShortcutBias" -> False|>,
  "CoAtNet-1-rw" -> <|"Blocks" -> {2, 2, 6, 14, 2}, "Channels" -> {64, 96, 192, 384, 768}, "StemWidth" -> 32,
    "Style" -> "timm-rw", "PreNormActivation" -> True, "StrideMode" -> "Depthwise", "SqueezeEarly" -> True,
    "SqueezeActivation" -> "ReLU", "OutputBias" -> False, "ShortcutBias" -> False|>,
  "CoAtNet-2-rw" -> <|"Blocks" -> {2, 2, 6, 14, 2}, "Channels" -> {128, 128, 256, 512, 1024}, "StemWidth" -> 64,
    "Style" -> "timm-rw", "PreNormActivation" -> True, "StrideMode" -> "Depthwise", "SqueezeEarly" -> False,
    "SqueezeActivation" -> "SiLU", "OutputBias" -> False, "ShortcutBias" -> True|>
|>;

$defaults = <|
  "Layout" -> {"C", "C", "T", "T"},  (* stage types of S1-S4 *)
  "HeadDimension" -> 32,             (* channels per attention head *)
  "Expansion" -> 4,                  (* MBConv inner width, times the block's output channels *)
  "SqueezeRatio" -> 0.25,            (* squeeze-and-excitation width, times the block's input channels *)
  "MLPRatio" -> 4,                   (* Transformer feed-forward width, times the channels *)
  "Pooling" -> Mean,                 (* 2 x 2 pooling used when a stage halves the size *)
  "Style" -> "Paper",                (* "Paper", or "timm-rw" for the timm-compatible variants *)
  "ImageNormalization" -> {{0.485, 0.456, 0.406}, {0.229, 0.224, 0.225}}   (* RGB mean and standard deviation *)
|>;

(* Settings shared by all "timm-rw" variants; their own keys are in $variants. *)
$rwDefaults = <|
  "ImageNormalization" -> {{0.5, 0.5, 0.5}, {0.5, 0.5, 0.5}},
  "BatchNormEpsilon" -> 10.^-5, "LayerNormEpsilon" -> 10.^-6
|>;

CoAtNetVariants[] := Keys[$variants];

CoAtNetConfig[name_String, changes___Rule] := If[
  KeyExistsQ[$variants, name],
  Join[$defaults, If[$variants[name, "Style"] === "timm-rw", $rwDefaults, <||>], $variants[name],
    <|"Name" -> name|>, Association[{changes}]],
  Message[CoAtNet::variant, name, Keys[$variants]]; $Failed
];

(* ---------------------------------------------------------------------------------- *)
(* Small pieces                                                                          *)
(* ---------------------------------------------------------------------------------- *)

(* GELU, exact (erf) form, as in the paper. The built-in layers are faster and use much less
   GPU memory in training than the same functions written as formulas. *)
gelu[] := ElementwiseLayer["GELU"];

(* SiLU (swish), used inside squeeze-and-excitation. *)
silu[] := ElementwiseLayer["Swish"];

(* Layer normalisation over the channels of a {C, H, W} tensor: statistics over level 1
   (channels) at each position, one learned scale and bias per channel. *)
channelNorm[] := NormalizationLayer[1, 1];

conv1x1[n_] := ConvolutionLayer[n, {1, 1}];

halve[fn_] := PoolingLayer[{2, 2}, {2, 2}, "Function" -> fn];

(* One-hot selection of offsets along one axis of length h: an array {2h - 1, h^2} whose
   column (a - 1) h + b has a 1 in row a - b + h, the offset between positions a and b. *)
offsetSelect[h_Integer] := Normal @ SparseArray[
  Flatten @ Table[{a - b + h, (a - 1) h + b} -> 1., {a, h}, {b, h}], {2 h - 1, h^2}];

(* Stochastic depth (Huang et al. 2016): in training, the residual branch of each image is
   dropped with probability p and otherwise scaled by 1 / (1 - p); in evaluation it passes
   unchanged. DropoutLayer does exactly that to a per-image 1, which then scales the branch. *)
dropPath[p_, {c_Integer, h_Integer, w_Integer}] := NetGraph[
  <|
    "one" -> NetChain[{PartLayer[{1, 1, 1}], ElementwiseLayer[0 # + 1 &]}],   (* 1 for each image *)
    "keep" -> DropoutLayer[p],
    "spread" -> ReplicateLayer[{c, h, w}],
    "scale" -> ThreadingLayer[Times]
  |>,
  {NetPort["Input"] -> "one" -> "keep" -> "spread", {NetPort["Input"], "spread"} -> "scale"},
  "Input" -> {c, h, w}
];

(* Adds dropPath after the layer `from` when p > 0, and gives the name of the branch's end. *)
SetAttributes[withDropPath, HoldFirst];
withDropPath[{layers_, edges_}, from_String, name_String, p_, dims_] := If[p > 0,
  layers[name] = dropPath[p, dims]; AppendTo[edges, from -> name]; name,
  from
];

(* ---------------------------------------------------------------------------------- *)
(* Squeeze-and-excitation                                                                *)
(* ---------------------------------------------------------------------------------- *)

squeezeExcite[c_Integer, hidden_Integer, {h_Integer, w_Integer}] := NetGraph[
  <|
    "squeeze" -> AggregationLayer[Mean, 2 ;; All],   (* {C, H, W} -> {C} *)
    "reduce" -> LinearLayer[hidden],
    "act" -> silu[],
    "restore" -> LinearLayer[c],
    "gate" -> ElementwiseLayer[LogisticSigmoid],
    "spread" -> ReplicateLayer[{h, w}, 2],             (* {C} -> {C, H, W} *)
    "scale" -> ThreadingLayer[Times]
  |>,
  {
    NetPort["Input"] -> "squeeze" -> "reduce" -> "act" -> "restore" -> "gate" -> "spread",
    {NetPort["Input"], "spread"} -> "scale"
  },
  "Input" -> {c, h, w}
];

(* ---------------------------------------------------------------------------------- *)
(* MBConv block (stages S1, S2)                                                          *)
(* ---------------------------------------------------------------------------------- *)

(* Pre-norm inverted bottleneck:
     x -> BN -> 1x1 expand -> BN -> GELU -> 3x3 depthwise (stride) -> BN -> GELU -> SE -> 1x1 project
   plus a shortcut: the input itself, or (when the size halves or the width changes)
   2 x 2 pooling and a 1x1 projection. With drop > 0, stochastic depth drops the branch. *)
mbconvBlock[cin_Integer, cout_Integer, {h_Integer, w_Integer}, stride_Integer, cfg_Association, drop_ : 0] := Module[
  {mid, se, ho, wo, layers, edges, branch},
  mid = cout * cfg["Expansion"];
  se = Max[8, Round[cfg["SqueezeRatio"] cin]];
  {ho, wo} = {h, w} / stride;
  layers = <|
    "norm" -> BatchNormalizationLayer[],
    "expand" -> conv1x1[mid],
    "bn1" -> BatchNormalizationLayer[],
    "act1" -> gelu[],
    "depthwise" -> ConvolutionLayer[mid, {3, 3}, "Stride" -> stride, "PaddingSize" -> 1, "ChannelGroups" -> mid],
    "bn2" -> BatchNormalizationLayer[],
    "act2" -> gelu[],
    "se" -> squeezeExcite[mid, se, {ho, wo}],
    "project" -> conv1x1[cout],
    "add" -> ThreadingLayer[Plus]
  |>;
  edges = {NetPort["Input"] -> "norm" -> "expand" -> "bn1" -> "act1" -> "depthwise" -> "bn2" -> "act2" -> "se" -> "project"};
  branch = withDropPath[{layers, edges}, "project", "dropPath", drop, {cout, ho, wo}];
  Which[
    stride == 2,
      layers = Join[layers, <|"shortcutPool" -> halve[cfg["Pooling"]], "shortcutProject" -> conv1x1[cout]|>];
      AppendTo[edges, NetPort["Input"] -> "shortcutPool" -> "shortcutProject"];
      AppendTo[edges, {branch, "shortcutProject"} -> "add"],
    cin =!= cout,
      layers = Join[layers, <|"shortcutProject" -> conv1x1[cout]|>];
      AppendTo[edges, NetPort["Input"] -> "shortcutProject"];
      AppendTo[edges, {branch, "shortcutProject"} -> "add"],
    True,
      AppendTo[edges, {branch, NetPort["Input"]} -> "add"]
  ];
  NetGraph[layers, edges, "Input" -> {cin, h, w}]
];

(* ---------------------------------------------------------------------------------- *)
(* Relative attention (stages S3, S4)                                                   *)
(* ---------------------------------------------------------------------------------- *)

(* One head. Its input stacks the head's query, key and value ({d, n} each) and its
   bias ({n, n}) into one {3d + n, n} array, so that NetMapOperator can run all heads:
     scores = q^T k / sqrt(d) + bias    ({n queries, n keys})
     weights = softmax over the keys
     output = v . weights^T             ({d, n}) *)
attentionHead[d_Integer, n_Integer] := NetGraph[
  <|
    "q" -> PartLayer[1 ;; d],
    "k" -> PartLayer[d + 1 ;; 2 d],
    "v" -> PartLayer[2 d + 1 ;; 3 d],
    "bias" -> PartLayer[3 d + 1 ;; 3 d + n],
    "qT" -> TransposeLayer[],
    "scores" -> DotLayer[],
    "scale" -> With[{s = N[1 / Sqrt[d]]}, ElementwiseLayer[s # &]],
    "addBias" -> ThreadingLayer[Plus],
    "softmax" -> SoftmaxLayer[-1],
    "weightsT" -> TransposeLayer[],
    "mix" -> DotLayer[]
  |>,
  {
    NetPort["Input"] -> "q" -> "qT",
    NetPort["Input"] -> "k",
    {"qT", "k"} -> "scores" -> "scale",
    NetPort["Input"] -> "bias",
    {"scale", "bias"} -> "addBias" -> "softmax" -> "weightsT",
    NetPort["Input"] -> "v",
    {"v", "weightsT"} -> "mix"
  },
  "Input" -> {3 d + n, n}
];

(* The relative position bias of the paper (equation 3): each head learns one number for
   each 2-D offset between a query and a key, a table {heads, 2h - 1, 2w - 1}, and the
   bias of query (i1, j1) and key (i2, j2) is table[[head, i1 - i2 + h, j1 - j2 + w]].
   Wolfram has no gather layer, so the lookup is done exactly as two products with fixed
   one-hot arrays, first over rows and then over columns. *)
relativeBias[heads_Integer, {h_Integer, w_Integer}] := NetGraph[
  <|
    "table" -> NetArrayLayer["Output" -> {heads, 2 h - 1, 2 w - 1}],                        (* learned *)
    "rowSelect" -> NetArrayLayer["Array" -> offsetSelect[h], LearningRateMultipliers -> 0],     (* fixed *)
    "columnSelect" -> NetArrayLayer["Array" -> offsetSelect[w], LearningRateMultipliers -> 0],  (* fixed *)
    "swap1" -> TransposeLayer[2 <-> 3],                   (* {heads, 2w - 1, 2h - 1} *)
    "rows" -> DotLayer[],                                 (* {heads, 2w - 1, h^2} *)
    "swap2" -> TransposeLayer[2 <-> 3],                   (* {heads, h^2, 2w - 1} *)
    "columns" -> DotLayer[],                              (* {heads, h^2, w^2} *)
    "split" -> ReshapeLayer[{heads, h, h, w, w}],         (* head, i1, i2, j1, j2 *)
    "order" -> TransposeLayer[{1, 2, 4, 3, 5}],           (* head, i1, j1, i2, j2 *)
    "merge" -> ReshapeLayer[{heads, h w, h w}]            (* head, query, key *)
  |>,
  {
    "table" -> "swap1",
    {"swap1", "rowSelect"} -> "rows" -> "swap2",
    {"swap2", "columnSelect"} -> "columns" -> "split" -> "order" -> "merge"
  }
];

(* Multi-head self-attention over the h x w positions of a {cin, h, w} tensor, with the
   relative position bias above. *)
relativeAttention[cin_Integer, cout_Integer, {h_Integer, w_Integer}, d_Integer] := Module[
  {n = h w, heads = cout / d},
  NetGraph[
    <|
      "query" -> conv1x1[cout], "key" -> conv1x1[cout], "value" -> conv1x1[cout],
      "queryHeads" -> ReshapeLayer[{heads, d, n}],
      "keyHeads" -> ReshapeLayer[{heads, d, n}],
      "valueHeads" -> ReshapeLayer[{heads, d, n}],
      "bias" -> relativeBias[heads, {h, w}],                                             (* {heads, n, n} *)
      "stack" -> CatenateLayer[2],                                                       (* {heads, 3d + n, n} *)
      "heads" -> NetMapOperator[attentionHead[d, n]],                                    (* {heads, d, n} *)
      "merge" -> ReshapeLayer[{cout, h, w}],
      "output" -> conv1x1[cout]
    |>,
    {
      NetPort["Input"] -> "query" -> "queryHeads",
      NetPort["Input"] -> "key" -> "keyHeads",
      NetPort["Input"] -> "value" -> "valueHeads",
      {"queryHeads", "keyHeads", "valueHeads", "bias"} -> "stack" -> "heads" -> "merge" -> "output"
    },
    "Input" -> {cin, h, w}
  ]
];

(* Pre-norm Transformer block:
     x <- shortcut(x) + attention(norm(x))       (pooled first when the size halves)
     x <- x + MLP(norm(x))
   The shortcut is the input itself, or 2 x 2 pooling and a 1x1 projection. With drop > 0,
   stochastic depth drops the attention and MLP branches, each on its own. *)
transformerBlock[cin_Integer, cout_Integer, {h_Integer, w_Integer}, downsample_, cfg_Association, drop_ : 0] := Module[
  {ho, wo, d = cfg["HeadDimension"], layers, edges, attention, mlp},
  {ho, wo} = If[downsample, {h, w} / 2, {h, w}];
  layers = <|
    "norm1" -> channelNorm[],
    "attention" -> relativeAttention[cin, cout, {ho, wo}, d],
    "add1" -> ThreadingLayer[Plus],
    "norm2" -> channelNorm[],
    "mlp" -> NetChain[{conv1x1[cout cfg["MLPRatio"]], gelu[], conv1x1[cout]}],
    "add2" -> ThreadingLayer[Plus]
  |>;
  edges = {};
  attention = withDropPath[{layers, edges}, "attention", "dropPath1", drop, {cout, ho, wo}];
  mlp = withDropPath[{layers, edges}, "mlp", "dropPath2", drop, {cout, ho, wo}];
  If[downsample,
    layers = Join[layers, <|"attentionPool" -> halve[cfg["Pooling"]], "shortcutPool" -> halve[cfg["Pooling"]],
                            "shortcutProject" -> conv1x1[cout]|>];
    AppendTo[edges, NetPort["Input"] -> "norm1" -> "attentionPool" -> "attention"];
    AppendTo[edges, NetPort["Input"] -> "shortcutPool" -> "shortcutProject"];
    AppendTo[edges, {attention, "shortcutProject"} -> "add1"],
    AppendTo[edges, NetPort["Input"] -> "norm1" -> "attention"];
    If[cin =!= cout,
      layers = Join[layers, <|"shortcutProject" -> conv1x1[cout]|>];
      AppendTo[edges, NetPort["Input"] -> "shortcutProject"];
      AppendTo[edges, {attention, "shortcutProject"} -> "add1"],
      AppendTo[edges, {attention, NetPort["Input"]} -> "add1"]
    ]
  ];
  AppendTo[edges, "add1" -> "norm2" -> "mlp"];
  AppendTo[edges, {mlp, "add1"} -> "add2"];
  NetGraph[layers, edges, "Input" -> {cin, h, w}]
];

(* ---------------------------------------------------------------------------------- *)
(* timm "rw" variants                                                                    *)
(* ---------------------------------------------------------------------------------- *)

(* These blocks follow timm's maxxvit.py (MbConvBlock, TransformerBlock2d, Attention2d with
   rel_pos_type "bias") layer for layer, so that its weights carry over unchanged. They
   differ from the paper's blocks above:
     - MBConv: SiLU; the inner width is 4 times the input (not output) channels; the
       pre-norm may be followed by SiLU; the size halves by 2 x 2 average pooling before the
       1x1 expansion ("Pool") or by the stride of the depthwise convolution ("Depthwise");
       squeeze-and-excitation may come before the second batch norm, may use ReLU, and is a
       quarter of the inner width; convolutions have no biases except where configured.
     - Transformer: attention keeps the input width (cin / 32 heads), with one 1x1
       convolution for queries, keys and values together, and its output projection widens
       to cout; layer norms use epsilon 10^-6, batch norms 10^-5.
   Layers are named after the timm modules they replace. *)

rwActivation["SiLU"] := silu[];
rwActivation["ReLU"] := ElementwiseLayer[Ramp];

rwConv[n_, k_, bias_, opts___] := ConvolutionLayer[n, {k, k}, opts, If[TrueQ[bias], Nothing, "Biases" -> None]];

rwBatchNorm[cfg_] := BatchNormalizationLayer["Epsilon" -> cfg["BatchNormEpsilon"]];

squeezeExciteRW[c_Integer, hidden_Integer, {h_Integer, w_Integer}, act_String] := NetGraph[
  <|
    "squeeze" -> AggregationLayer[Mean, 2 ;; All],
    "fc1" -> LinearLayer[hidden],
    "act" -> rwActivation[act],
    "fc2" -> LinearLayer[c],
    "gate" -> ElementwiseLayer[LogisticSigmoid],
    "spread" -> ReplicateLayer[{h, w}, 2],
    "scale" -> ThreadingLayer[Times]
  |>,
  {NetPort["Input"] -> "squeeze" -> "fc1" -> "act" -> "fc2" -> "gate" -> "spread", {NetPort["Input"], "spread"} -> "scale"},
  "Input" -> {c, h, w}
];

(* x -> preNorm (-> SiLU) (-> pool) -> 1x1 expand -> BN -> SiLU -> 3x3 depthwise (-> SE)
     -> BN -> SiLU (-> SE) -> 1x1 project, plus the input, or 2 x 2 average pooling (and a
   1x1 projection if the width changes) when the size halves. *)
mbconvBlockRW[cin_Integer, cout_Integer, {h_Integer, w_Integer}, stride_Integer, cfg_Association, drop_ : 0] := Module[
  {mid, se, ho, wo, pool, dwStride, act, layers, chain, branch, edges},
  mid = cin * cfg["Expansion"];
  se = Floor[cfg["SqueezeRatio"] mid];
  {ho, wo} = {h, w} / stride;
  pool = stride == 2 && cfg["StrideMode"] === "Pool";
  dwStride = If[cfg["StrideMode"] === "Depthwise", stride, 1];
  act = rwActivation["SiLU"];
  layers = <|
    "preNorm" -> rwBatchNorm[cfg],
    If[TrueQ[cfg["PreNormActivation"]], "preAct" -> act, Nothing],
    If[pool, "down" -> halve[Mean], Nothing],
    "expand" -> rwConv[mid, 1, False],
    "bn1" -> rwBatchNorm[cfg], "act1" -> act,
    "depthwise" -> rwConv[mid, 3, False, "Stride" -> dwStride, "PaddingSize" -> 1, "ChannelGroups" -> mid],
    If[TrueQ[cfg["SqueezeEarly"]], "se" -> squeezeExciteRW[mid, se, {ho, wo}, cfg["SqueezeActivation"]], Nothing],
    "bn2" -> rwBatchNorm[cfg], "act2" -> act,
    If[TrueQ[cfg["SqueezeEarly"]], Nothing, "se" -> squeezeExciteRW[mid, se, {ho, wo}, cfg["SqueezeActivation"]]],
    "project" -> rwConv[cout, 1, cfg["OutputBias"]],
    "add" -> ThreadingLayer[Plus]
  |>;
  chain = Prepend[Most[Keys[layers]], NetPort["Input"]];   (* every layer but "add", in order *)
  edges = {Fold[Rule[#2, #1] &, Reverse[chain]]};
  branch = withDropPath[{layers, edges}, "project", "dropPath", drop, {cout, ho, wo}];
  Which[
    stride == 2 && cin =!= cout,
      layers = Join[layers, <|"shortcutPool" -> halve[Mean], "shortcutProject" -> rwConv[cout, 1, cfg["OutputBias"]]|>];
      AppendTo[edges, NetPort["Input"] -> "shortcutPool" -> "shortcutProject"];
      AppendTo[edges, {branch, "shortcutProject"} -> "add"],
    stride == 2,   (* same width: pooling only *)
      layers["shortcutPool"] = halve[Mean];
      AppendTo[edges, NetPort["Input"] -> "shortcutPool"];
      AppendTo[edges, {branch, "shortcutPool"} -> "add"],
    True,
      AppendTo[edges, {branch, NetPort["Input"]} -> "add"]
  ];
  NetGraph[layers, edges, "Input" -> {cin, h, w}]
];

(* Attention over a {cin, h, w} tensor with cin / d heads. "qkv" gives each head's query,
   key and value one after the other, the layout attentionHead expects. *)
relativeAttentionRW[cin_Integer, cout_Integer, {h_Integer, w_Integer}, d_Integer] := Module[
  {n = h w, heads = cin / d},
  NetGraph[
    <|
      "qkv" -> conv1x1[3 cin],
      "split" -> ReshapeLayer[{heads, 3 d, n}],
      "bias" -> relativeBias[heads, {h, w}],
      "stack" -> CatenateLayer[2],
      "heads" -> NetMapOperator[attentionHead[d, n]],
      "merge" -> ReshapeLayer[{cin, h, w}],
      "output" -> conv1x1[cout]
    |>,
    {NetPort["Input"] -> "qkv" -> "split", {"split", "bias"} -> "stack" -> "heads" -> "merge" -> "output"},
    "Input" -> {cin, h, w}
  ]
];

transformerBlockRW[cin_Integer, cout_Integer, {h_Integer, w_Integer}, downsample_, cfg_Association, drop_ : 0] := Module[
  {ho, wo, norm, layers, edges, attention, mlp},
  {ho, wo} = If[downsample, {h, w} / 2, {h, w}];
  norm[] := NormalizationLayer[1, 1, "Epsilon" -> cfg["LayerNormEpsilon"]];
  layers = <|
    "norm1" -> norm[],
    "attention" -> relativeAttentionRW[cin, cout, {ho, wo}, cfg["HeadDimension"]],
    "add1" -> ThreadingLayer[Plus],
    "norm2" -> norm[],
    "mlp" -> NetChain[{conv1x1[cout cfg["MLPRatio"]], gelu[], conv1x1[cout]}],
    "add2" -> ThreadingLayer[Plus]
  |>;
  edges = {};
  attention = withDropPath[{layers, edges}, "attention", "dropPath1", drop, {cout, ho, wo}];
  mlp = withDropPath[{layers, edges}, "mlp", "dropPath2", drop, {cout, ho, wo}];
  If[downsample,
    layers = Join[layers, <|"attentionPool" -> halve[Mean], "shortcutPool" -> halve[Mean],
                            "shortcutProject" -> rwConv[cout, 1, cfg["ShortcutBias"]]|>];
    AppendTo[edges, NetPort["Input"] -> "norm1" -> "attentionPool" -> "attention"];
    AppendTo[edges, NetPort["Input"] -> "shortcutPool" -> "shortcutProject"];
    AppendTo[edges, {attention, "shortcutProject"} -> "add1"],
    AppendTo[edges, NetPort["Input"] -> "norm1" -> "attention"];
    AppendTo[edges, {attention, NetPort["Input"]} -> "add1"]
  ];
  AppendTo[edges, "add1" -> "norm2" -> "mlp"];
  AppendTo[edges, {mlp, "add1"} -> "add2"];
  NetGraph[layers, edges, "Input" -> {cin, h, w}]
];

(* conv 3x3 stride 2 -> BN -> SiLU -> conv 3x3, without biases. *)
stemRW[cin_Integer, {mid_Integer, c_Integer}, {h_Integer, w_Integer}, cfg_] := NetChain[
  {rwConv[mid, 3, False, "Stride" -> 2, "PaddingSize" -> 1], rwBatchNorm[cfg], silu[], rwConv[c, 3, False, "PaddingSize" -> 1]},
  "Input" -> {cin, h, w}
];

(* ---------------------------------------------------------------------------------- *)
(* Stem, stages, head                                                                    *)
(* ---------------------------------------------------------------------------------- *)

(* S0: `count` 3x3 convolutions, the first with stride 2. *)
stem[cin_Integer, c_Integer, count_Integer, {h_Integer, w_Integer}] := NetChain[
  Flatten[{
    ConvolutionLayer[c, {3, 3}, "Stride" -> 2, "PaddingSize" -> 1],
    Table[{BatchNormalizationLayer[], gelu[], ConvolutionLayer[c, {3, 3}, "PaddingSize" -> 1]}, {count - 1}]
  }],
  "Input" -> {cin, h, w}
];

(* One stage: the first block halves the size and changes the width. drops gives each
   block's stochastic depth rate. *)
rwQ[cfg_] := cfg["Style"] === "timm-rw";

stage["C", cin_, cout_, blocks_, {h_, w_}, cfg_, drops_List] := With[{block = If[rwQ[cfg], mbconvBlockRW, mbconvBlock]},
  NetChain[
    Table[If[b == 1, block[cin, cout, {h, w}, 2, cfg, drops[[b]]], block[cout, cout, {h, w} / 2, 1, cfg, drops[[b]]]],
      {b, blocks}]]
];
stage["T", cin_, cout_, blocks_, {h_, w_}, cfg_, drops_List] := With[{block = If[rwQ[cfg], transformerBlockRW, transformerBlock]},
  NetChain[
    Table[If[b == 1, block[cin, cout, {h, w}, True, cfg, drops[[b]]], block[cout, cout, {h, w} / 2, False, cfg, drops[[b]]]],
      {b, blocks}]]
];

(* Stochastic depth rates of the blocks of S1-S4, rising linearly from 0 at the first block
   to `rate` at the last. *)
dropRates[rate_, blocks_List] := Module[{n = Total[blocks], all},
  all = If[n == 1, {rate}, N[rate Range[0, n - 1] / (n - 1)]];
  TakeList[all, blocks]
];

imageEncoder[channels_, {h_, w_}, {mean_, sd_}] := Which[
  channels == 3,
    NetEncoder[{"Image", {w, h}, "ColorSpace" -> "RGB", "MeanImage" -> mean, "VarianceImage" -> sd^2}],
  channels == 1,
    NetEncoder[{"Image", {w, h}, "ColorSpace" -> "Grayscale", "MeanImage" -> {0.5}, "VarianceImage" -> {0.25}}],
  True, None
];

head[c_Integer, {h_Integer, w_Integer}, mode_String, classes_, multiLabel_, dropout_, cfg_] := Module[{n, layers},
  n = If[ListQ[classes], Length[classes], classes];
  layers = <|"norm" -> If[rwQ[cfg], NormalizationLayer[1, 1, "Epsilon" -> cfg["LayerNormEpsilon"]], channelNorm[]]|>;
  If[mode =!= "FeatureMap", layers["pool"] = AggregationLayer[Mean, 2 ;; All]];
  If[MemberQ[{"Classifier", "Logits"}, mode],
    If[dropout > 0, layers["dropout"] = DropoutLayer[dropout]];
    layers["classifier"] = LinearLayer[n];
    If[mode === "Classifier",
      layers["probabilities"] = If[TrueQ[multiLabel], ElementwiseLayer[LogisticSigmoid], SoftmaxLayer[]]]
  ];
  NetChain[layers, "Input" -> {c, h, w}]
];

(* ---------------------------------------------------------------------------------- *)
(* CoAtNet                                                                               *)
(* ---------------------------------------------------------------------------------- *)

Options[CoAtNet] = {
  "InputSize" -> {224, 224},   (* {height, width}, or one number for a square; multiples of 32 *)
  "InputChannels" -> 3,        (* 3 = RGB image, 1 = greyscale image, other = raw arrays *)
  "Classes" -> 1000,           (* a number, or a list of class labels *)
  "MultiLabel" -> False,       (* True: one independent probability per class (sigmoid) *)
  "Encoder" -> Automatic,      (* Automatic: an image encoder for 1 or 3 channels; None: raw {C, H, W} arrays *)
  "Output" -> "Classifier",    (* "Classifier", "Logits", "Features" (pooled vector), "FeatureMap" *)
  "Dropout" -> 0.,             (* dropout before the classifier *)
  "StochasticDepth" -> 0.      (* largest stochastic depth rate, reached by the last block; 0 = off *)
};

CoAtNet[name_String, opts : OptionsPattern[]] := With[{cfg = CoAtNetConfig[name]},
  If[FailureQ[cfg], $Failed, CoAtNet[cfg, opts]]
];

CoAtNet[cfg0_Association, opts : OptionsPattern[]] := Module[
  {cfg, h, w, cin, blocks, channels, layout, bad, depth, drops, mode, classes, size, layers, prev, encoder, decoder},
  cfg = Join[$defaults, cfg0];
  {h, w} = Replace[OptionValue["InputSize"], n_Integer :> {n, n}];
  If[!(IntegerQ[h] && IntegerQ[w] && h > 0 && w > 0 && Mod[h, 32] == 0 && Mod[w, 32] == 0),
    Message[CoAtNet::size, OptionValue["InputSize"]]; Return[$Failed]];
  blocks = cfg["Blocks"]; channels = cfg["Channels"]; layout = cfg["Layout"];
  If[Length[blocks] =!= 5 || Length[channels] =!= 5,
    Message[CoAtNet::config, 5, Length[blocks], Length[channels]]; Return[$Failed]];
  If[!(ListQ[layout] && Length[layout] == 4 && SubsetQ[{"C", "T"}, layout]),
    Message[CoAtNet::layout, layout]; Return[$Failed]];
  bad = SelectFirst[Range[4], layout[[#]] === "T" && !Divisible[channels[[# + 1]], cfg["HeadDimension"]] &, None];
  depth = OptionValue["StochasticDepth"];
  If[!(NumericQ[depth] && 0 <= depth < 1), Message[CoAtNet::depth, depth]; Return[$Failed]];
  If[bad =!= None, Message[CoAtNet::heads, bad, channels[[bad + 1]], cfg["HeadDimension"]]; Return[$Failed]];
  mode = OptionValue["Output"];
  If[!MemberQ[{"Classifier", "Logits", "Features", "FeatureMap"}, mode], Message[CoAtNet::output, mode]; Return[$Failed]];
  cin = OptionValue["InputChannels"];
  classes = OptionValue["Classes"];

  (* With "InputSize" -> 32, stage 4 has one position: its attention softmax is the constant 1
     and attention passes the values through, which is correct. SoftmaxLayer warns about it. *)
  Quiet[
    layers = <|"stem" -> If[rwQ[cfg],
      stemRW[cin, {cfg["StemWidth"], channels[[1]]}, {h, w}, cfg],
      stem[cin, channels[[1]], blocks[[1]], {h, w}]]|>;
    size = {h, w} / 2; prev = channels[[1]];
    drops = dropRates[depth, Rest[blocks]];
    Do[
      layers["stage" <> ToString[s]] = stage[layout[[s]], prev, channels[[s + 1]], blocks[[s + 1]], size, cfg, drops[[s]]];
      size = size / 2; prev = channels[[s + 1]],
      {s, 4}
    ];
    layers["head"] = head[prev, size, mode, classes, OptionValue["MultiLabel"], OptionValue["Dropout"], cfg];

    encoder = Replace[OptionValue["Encoder"], Automatic :> imageEncoder[cin, {h, w}, cfg["ImageNormalization"]]];
    decoder = If[mode === "Classifier" && ListQ[classes] && !TrueQ[OptionValue["MultiLabel"]],
      NetDecoder[{"Class", classes}], Automatic];
    If[decoder === Automatic,
      NetChain[layers, "Input" -> Replace[encoder, None -> {cin, h, w}]],
      NetChain[layers, "Input" -> Replace[encoder, None -> {cin, h, w}], "Output" -> decoder]
    ]
  , SoftmaxLayer::valwarn]
];

(* ---------------------------------------------------------------------------------- *)
(* Training and utilities                                                                *)
(* ---------------------------------------------------------------------------------- *)

layerTable[net_] := Quiet @ Check[Information[net, "Layers"], NetInformation[net, "Layers"]];

(* The one-hot offset-selection arrays of the relative bias are fixed, not parameters; the
   bias table next to them is learned. *)
fixedLayers[net_] := KeySelect[Select[layerTable[net], Head[#] === NetArrayLayer &],
  MemberQ[{"rowSelect", "columnSelect"}, Last[#]] &];
fixedArrays[net_] := Map[# -> 0 &, Keys[fixedLayers[net]]];

Options[CoAtNetTrain] = {
  Method -> {"ADAM", "LearningRate" -> 0.001},
  "LearningRateWarmup" -> 0,   (* fraction of the batches over which the learning rate rises linearly from near 0 *)
  "LearningRateDecay" -> None, (* None, or "Cosine": after the warm-up, the learning rate falls to 0 on a cosine *)
  "LabelSmoothing" -> 0        (* share of each target spread evenly over all the classes *)
};
$ownOptions = {"LearningRateWarmup", "LearningRateDecay", "LabelSmoothing"};

(* The learning rate factor for batch b (counted from 0) of t batches. *)
learningRateFactor[warmup_, decay_][b_, t_] := With[{w = Ceiling[warmup t]},
  N @ If[b < w, (b + 1) / w, If[decay === "Cosine", (1 + Cos[Pi (b - w) / Max[t - w, 1]]) / 2, 1]]
];

(* Cross-entropy against targets smoothed towards the uniform distribution:
     (1 - eps) (-log p[target]) + eps mean(-log p)
   The target is a class label when the network has a class decoder, or else a class index. *)
smoothedLoss[eps_, decoder_] := NetGraph[
  <|
    "hit" -> CrossEntropyLossLayer["Index"],
    "spread" -> NetChain[{ElementwiseLayer[-Log[Max[#, 10.^-7]] &], AggregationLayer[Mean, 1]}],
    "mix" -> With[{e = N[eps]}, ThreadingLayer[(1 - e) #1 + e #2 &]]
  |>,
  {{NetPort["Input"], NetPort["Target"]} -> "hit", NetPort["Input"] -> "spread", {"hit", "spread"} -> "mix"},
  Sequence @@ If[Head[decoder] === NetDecoder, {"Target" -> NetEncoder[{"Class", NetExtract[decoder, "Labels"]}]}, {}]
];

singleLabelClassifierQ[net_] := Quiet[Head[NetExtract[net, {"head", "probabilities"}]] === SoftmaxLayer];

CoAtNetTrain[net_, data_, opts : OptionsPattern[{CoAtNetTrain, NetTrain}]] :=
  trainWith[net, data, {}, {opts}];

(* With a NetTrain property, e.g. All or "TrainedNet", as the third argument. *)
CoAtNetTrain[net_, data_, prop : (All | _String | {__String}), opts : OptionsPattern[{CoAtNetTrain, NetTrain}]] :=
  trainWith[net, data, {prop}, {opts}];

(* The arguments are collected in one list first: Nothing only disappears inside lists. *)
trainWith[net_, data_, prop_List, rules_List] := Module[
  {given, own, warmup, decay, eps, method, multipliers, arguments},
  given = Flatten[rules];
  own = Association[Options[CoAtNetTrain], FilterRules[given, $ownOptions]];
  {warmup, decay, eps} = Lookup[own, $ownOptions];
  If[!(NumericQ[warmup] && 0 <= warmup <= 1), Message[CoAtNetTrain::warmup, warmup]; Return[$Failed]];
  If[!MemberQ[{None, "Cosine"}, decay], Message[CoAtNetTrain::decay, decay]; Return[$Failed]];
  If[!(NumericQ[eps] && 0 <= eps < 1), Message[CoAtNetTrain::smooth, eps]; Return[$Failed]];
  given = FilterRules[given, Except[$ownOptions]];

  method = Lookup[given, Method, OptionValue[CoAtNetTrain, Method]];
  If[warmup > 0 || decay =!= None,
    method = Replace[method, {Automatic -> {"ADAM"}, name_String :> {name}}];
    If[!MemberQ[Keys[Rest[method]], "LearningRateSchedule"],
      method = Append[method, "LearningRateSchedule" -> learningRateFactor[warmup, decay]],
      Message[CoAtNetTrain::schedule]; Return[$Failed]]
  ];
  If[eps > 0,
    If[MemberQ[Keys[given], LossFunction], Message[CoAtNetTrain::smoothloss]; Return[$Failed]];
    If[!singleLabelClassifierQ[net], Message[CoAtNetTrain::smoothnet]; Return[$Failed]];
    given = Append[given, LossFunction -> smoothedLoss[eps, NetExtract[net, "Output"]]]
  ];

  (* NetTrain also accepts Automatic or one number for all layers. *)
  multipliers = Replace[Lookup[given, LearningRateMultipliers, Automatic],
    {Automatic -> {}, r : (_?NumericQ | None) :> {_ -> r}, r_Rule :> {r}}];
  multipliers = Join[fixedArrays[net], multipliers];   (* the first matching rule wins *)
  arguments = Join[
    prop,
    FilterRules[given, Except[LearningRateMultipliers | Method]],
    {Method -> method},
    If[multipliers === {}, {}, {LearningRateMultipliers -> multipliers}]
  ];
  Quiet[NetTrain[net, data, Sequence @@ arguments], SoftmaxLayer::valwarn]   (* see CoAtNet *)
];

(* Resizing: the paper trains at one size and fine-tunes at a larger one, interpolating the
   relative bias tables. All other arrays keep their shapes. *)

arrayTable[net_] := Quiet @ Check[Information[net, "Arrays"], NetInformation[net, "Arrays"]];
arrayDimensions[net_] := Quiet @ Check[Information[net, "ArraysDimensions"], NetInformation[net, "ArraysDimensions"]];

(* A list of values at evenly spaced offsets, resampled to m values by cubic interpolation;
   the first, middle and last values stay where they are. *)
resizeAxis[v_List, m_Integer] := Module[{k = Length[v], f},
  If[k == m, Return[v]];
  If[k == 1, Return[ConstantArray[First[v], m]]];
  f = ListInterpolation[v, {{1, k}}, InterpolationOrder -> Min[3, k - 1]];
  If[m == 1, {f[(k + 1) / 2]}, Table[f[1 + (i - 1) (k - 1) / (m - 1)], {i, m}]]
];

(* A table {heads, 2h - 1, 2w - 1} resized to {heads, a, b}. *)
resizeTable[table_, {_, a_, b_}] := Map[
  Function[m, resizeAxis[#, b] & /@ Transpose[resizeAxis[#, a] & /@ Transpose[m]]],
  table
];

CoAtNetResize[net_NetChain, template_NetChain] := Module[{arrays, dims, rules},
  arrays = arrayTable[net];
  If[!AssociationQ[arrays] || !AllTrue[Values[arrays], NumericArrayQ], Message[CoAtNetResize::init]; Return[$Failed]];
  dims = arrayDimensions[template];
  If[Sort[Keys[arrays]] =!= Sort[Keys[dims]], Message[CoAtNetResize::layers]; Return[$Failed]];
  rules = KeyValueMap[
    Function[{key, d},
      Which[
        MatchQ[key, {___, "rowSelect" | "columnSelect", "Array"}], Nothing,   (* the template has its own *)
        MatchQ[key, {___, "table", "Array"}], key -> resizeTable[Normal[arrays[key]], d],
        Dimensions[arrays[key]] === d, key -> arrays[key],
        True, Message[CoAtNetResize::shape, key, Dimensions[arrays[key]], d]; Return[$Failed, Module]
      ]],
    dims];
  Quiet[NetReplacePart[template, rules], SoftmaxLayer::valwarn]   (* see CoAtNet *)
];

(* Everything up to and including the head's pooling: image in, feature vector out. *)
CoAtNetFeatureExtractor[net_NetChain] := Quiet[NetChain[<|
  "body" -> NetTake[net, "stage4"],
  "head" -> NetTake[NetExtract[net, "head"], "pool"]
|>], SoftmaxLayer::valwarn];

(* Leaves out the fixed offset-selection arrays and the batch-norm running statistics,
   which are counted as arrays but not learned. *)
CoAtNetParameterCount[net_] := Module[{all, fixed, running},
  all = Quiet @ Check[Information[net, "ArraysTotalElementCount"], NetInformation[net, "ArraysTotalElementCount"]];
  fixed = Total[Times @@ Dimensions[NetExtract[#, "Array"]] & /@ Values[fixedLayers[net]]];
  (* A batch-norm layer has four arrays of equal length: two learned, two running. *)
  running = Total[Quiet @ Check[Information[#, "ArraysTotalElementCount"], NetInformation[#, "ArraysTotalElementCount"]] / 2 & /@
    Select[Values[layerTable[net]], Head[#] === BatchNormalizationLayer &]];
  all - fixed - running
];

(* ---------------------------------------------------------------------------------- *)
(* Pretrained networks                                                                   *)
(* ---------------------------------------------------------------------------------- *)

(* The files are release assets of https://github.com/mtalafha90/CoAtNet-Weights.
   CIFAR-100: trained with Pretraining/Pretrain.wls; the numbers are from its summary.json.
   CoAtNet-0-rw started from the ImageNet-1k network below, so it is under Apache 2.0 too.
   ImageNet-1k: timm's weights (Apache 2.0), converted with Pretraining/ConvertTimm.wls; the
   accuracies are timm's, on the 50,000 ImageNet validation images, from its
   results/results-imagenet.csv. *)
$timmRelease = "https://github.com/mtalafha90/CoAtNet-Weights/releases/download/timm-coatnet-rw-v1/";
$pretrained = <|
  {"CoAtNet-0", "CIFAR-100"} -> <|
    "URL" -> "https://github.com/mtalafha90/CoAtNet-Weights/releases/download/coatnet-0-cifar100-v1/CoAtNet-0_CIFAR-100_64.wlnet",
    "File" -> "CoAtNet-0_CIFAR-100_64.wlnet",
    "SHA256" -> "0daee8f4274aee75be2cee9f593aa1b4a7fa35454ecde9477fa0aef6fbe2de5f",
    "Bytes" -> 94857440, "InputSize" -> 64, "Classes" -> 100,
    "HeldOutTop1" -> 0.7596, "HeldOutTop5" -> 0.9182,   (* on the 10,000 CIFAR-100 test images *)
    "Origin" -> "trained from scratch with this paclet"
  |>,
  {"CoAtNet-0-rw", "CIFAR-100"} -> <|
    "URL" -> "https://github.com/mtalafha90/CoAtNet-Weights/releases/download/coatnet-0-rw-cifar100-v1/CoAtNet-0-rw_CIFAR-100_128.wlnet",
    "File" -> "CoAtNet-0-rw_CIFAR-100_128.wlnet",
    "SHA256" -> "95391900dcebd79952595556748dab6525808ade843b995900dbe77584495c9a",
    "Bytes" -> 107020472, "InputSize" -> 128, "Classes" -> 100,
    "HeldOutTop1" -> 0.8969, "HeldOutTop5" -> 0.9822,   (* on the 10,000 CIFAR-100 test images *)
    "Origin" -> "timm coatnet_0_rw_224.sw_in1k, fine-tuned with this paclet"
  |>,
  {"CoAtNet-Nano-rw", "ImageNet-1k"} -> <|
    "URL" -> $timmRelease <> "CoAtNet-Nano-rw_ImageNet-1k_224.wlnet", "File" -> "CoAtNet-Nano-rw_ImageNet-1k_224.wlnet",
    "SHA256" -> "fca55f518e12bb084d421bd36db0aaa0a124622c63d0d4ac7a7ade89672c58e7",
    "Bytes" -> 61011144, "InputSize" -> 224, "Classes" -> 1000,
    "HeldOutTop1" -> 0.81704, "HeldOutTop5" -> 0.95650, "Origin" -> "timm coatnet_nano_rw_224.sw_in1k"
  |>,
  {"CoAtNet-0-rw", "ImageNet-1k"} -> <|
    "URL" -> $timmRelease <> "CoAtNet-0-rw_ImageNet-1k_224.wlnet", "File" -> "CoAtNet-0-rw_ImageNet-1k_224.wlnet",
    "SHA256" -> "0b363aaf12262c6200a039d4e90cf7b1635e1d139baff3025c7a4190e46b7cfe",
    "Bytes" -> 110211056, "InputSize" -> 224, "Classes" -> 1000,
    "HeldOutTop1" -> 0.82396, "HeldOutTop5" -> 0.95844, "Origin" -> "timm coatnet_0_rw_224.sw_in1k"
  |>,
  {"CoAtNet-1-rw", "ImageNet-1k"} -> <|
    "URL" -> $timmRelease <> "CoAtNet-1-rw_ImageNet-1k_224.wlnet", "File" -> "CoAtNet-1-rw_ImageNet-1k_224.wlnet",
    "SHA256" -> "5824cbbc80138b2d035d23d1a5182557d36a66ee8112288640558b8c4ea34dbe",
    "Bytes" -> 167751632, "InputSize" -> 224, "Classes" -> 1000,
    "HeldOutTop1" -> 0.83620, "HeldOutTop5" -> 0.96382, "Origin" -> "timm coatnet_1_rw_224.sw_in1k"
  |>,
  {"CoAtNet-2-rw", "ImageNet-1k"} -> <|
    "URL" -> $timmRelease <> "CoAtNet-2-rw_ImageNet-1k_224.wlnet", "File" -> "CoAtNet-2-rw_ImageNet-1k_224.wlnet",
    "SHA256" -> "416b50a69d880b6ad3e120569988c024a843d3bcd0768606c6c4757f60faf861",
    "Bytes" -> 296369792, "InputSize" -> 224, "Classes" -> 1000,
    "HeldOutTop1" -> 0.86582, "HeldOutTop5" -> 0.97896,
    "Origin" -> "timm coatnet_2_rw_224.sw_in12k_ft_in1k (pretrained on ImageNet-12k)"
  |>
|>;

$pretrainedDirectory := FileNameJoin[{$UserBaseDirectory, "ApplicationData", "CoAtNet", "Pretrained"}];

Options[CoAtNetPretrained] = {"Source" -> Automatic};   (* Automatic, a URL or a local .wlnet file *)

CoAtNetPretrained[] := Dataset @ KeyValueMap[
  <|"Variant" -> #1[[1]], "Data" -> #1[[2]], "InputSize" -> #2["InputSize"], "Classes" -> #2["Classes"],
    "Top1" -> #2["HeldOutTop1"], "Top5" -> #2["HeldOutTop5"], "MB" -> Round[#2["Bytes"] / 10.^6, 0.1],
    "Origin" -> #2["Origin"]|> &,
  $pretrained];

CoAtNetPretrained[variant_String, data_String, OptionsPattern[]] := Module[{entry, source, file},
  entry = Lookup[$pretrained, Key[{variant, data}], Missing[]];
  If[MissingQ[entry], Message[CoAtNetPretrained::unknown, variant, data, Keys[$pretrained]]; Return[$Failed]];
  source = Replace[OptionValue["Source"], Automatic :> Lookup[entry, "URL", Missing[]]];
  If[MissingQ[source], Message[CoAtNetPretrained::nosource, variant, data]; Return[$Failed]];
  file = If[FileExistsQ[source], source, FileNameJoin[{$pretrainedDirectory, entry["File"]}]];
  If[!FileExistsQ[file],
    Quiet @ CreateDirectory[$pretrainedDirectory];
    If[FailureQ[Quiet @ URLDownload[source, file]] || !FileExistsQ[file],
      Quiet @ DeleteFile[file]; Message[CoAtNetPretrained::download, source]; Return[$Failed]]
  ];
  If[FileHash[file, "SHA256", All, "HexString"] =!= entry["SHA256"],
    If[file =!= source, Quiet @ DeleteFile[file]];   (* a bad download is removed, a given file is left alone *)
    Message[CoAtNetPretrained::hash, file]; Return[$Failed]];
  Import[file, "WLNet"]
];

End[];

EndPackage[];
