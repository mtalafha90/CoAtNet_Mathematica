#!/usr/bin/env wolframscript
(* Makes the paclet's documentation notebooks from the Markdown files in docs/pages.
   From the repository root:

     wolframscript -file docs/MakePages.wls                  (every page)
     wolframscript -file docs/MakePages.wls CoAtNet Guide    (only these)
     wolframscript -file docs/MakePages.wls Submission       (the submission notebook)

   Each page starts from the template that Wolfram's Documentation Tools palette uses, and is
   filled in from its Markdown file. Every example is evaluated, so the pages hold real output;
   the "Expected" lines of the Markdown files are left out. Pages that exist are replaced, so
   change the Markdown files, not the notebooks. Some examples download data or weights the
   first time.

   Works with the free Wolfram Engine, whose hidden front end writes the notebooks. *)

(* The examples are evaluated in Global`, which is cleared before each; this script stays out of it. *)
Begin["MakePages`"];

$here = DirectoryName[ExpandFileName[$InputFileName]];
$root = ParentDirectory[$here];
Get[FileNameJoin[{$root, "Kernel", "CoAtNet.wl"}]];

$paclet = "MohammedTalafha1/CoAtNet";
$context = "MohammedTalafha1`CoAtNet`";
$functions = Names[$context <> "*"];
$guideTitle = "CoAtNet: Convolution and Attention Networks for Images";
$templates = FileNameJoin[{$InstallationDirectory, "AddOns", "Applications", "DocumentationTools", "FrontEnd", "TextResources"}];

fail[text__] := (Print["Error: ", text]; Exit[2]);

(* ---- reading a Markdown file --------------------------------------------------------- *)

readSource[name_] := StringReplace[Import[FileNameJoin[{$here, "pages", name <> ".md"}], "Text", CharacterEncoding -> "UTF-8"], "\r" -> ""];

(* <|"Usage" -> text, ...|>, split at the headings of the given level. *)
sections[text_, mark_] := Association @ Map[
  With[{lines = StringSplit[#, "\n", 2]}, StringTrim[First[lines]] -> If[Length[lines] == 2, Last[lines], ""]] &,
  Rest @ StringSplit["\n" <> text, "\n" <> mark <> " "]];

(* A section as a list of code[...], table[{row, ...}], bullet[...] and paragraph[...]. *)
blocks[text_] := Module[{parts},
  parts = StringSplit[text, "```wolfram\n" ~~ Shortest[c__] ~~ "\n```" :> code[c]];
  DeleteCases[
    Flatten @ Map[If[Head[#] === code, #, textBlock /@ StringSplit[#, "\n" ~~ (WhitespaceCharacter ...) ~~ "\n"]] &, parts],
    Null | paragraph[s_ /; StringStartsQ[s, "Expected:"]]]
];

textBlock[text_] := With[{t = StringTrim[text]}, Which[
  t === "", Null,
  StringStartsQ[t, "|"], table[tableRow /@ Drop[StringSplit[t, "\n"], 2]],
  StringStartsQ[t, "- "], bullet[oneLine[#]] & /@ StringSplit[StringDrop[t, 2], "\n- "],
  True, paragraph[oneLine[t]]]];
oneLine[s_] := StringReplace[StringTrim[s], WhitespaceCharacter .. -> " "];
tableRow[line_] := StringTrim /@ StringSplit[StringTake[StringTrim[line], {2, -2}], "|"];

(* ---- boxes -------------------------------------------------------------------------- *)

parse[s_] := Module[{r = MathLink`CallFrontEnd[FrontEnd`UndocumentedTestFEParserPacket[s, True]]},
  If[!MatchQ[r, {_BoxData, _}], fail["cannot parse ", s]]; r[[1, 1]]];

italic[s_] := StyleBox[s, "TI"];
ownLink[f_] := ButtonBox[f, BaseStyle -> "Link", ButtonData -> "paclet:" <> $paclet <> "/ref/" <> f];
systemLink[f_] := ButtonBox[f, BaseStyle -> "Link"];
systemQ[s_] := StringMatchQ[s, "$" ... ~~ LetterCharacter ~~ WordCharacter ...] && NameQ["System`" <> s];
formula[b_] := Cell[BoxData[b], "InlineFormula"];

(* The names that stand for an argument, and are set in italics, on every page. *)
$arguments = {"net", "data", "prop", "template", "config", "p", "eps", "h", "w"};

(* Functions become links, except on their own page; arguments become italic. *)
decorate[boxes_, page_] := boxes /. {
    RowBox[{a_, "^", b_}] :> SuperscriptBox[a, b]} //. {
    RowBox[{a___, "->", b___}] :> RowBox[{a, "\[Rule]", b}],
    RowBox[{a___, "*", b___}] :> RowBox[{a, "\[Times]", b}]} /.
  s_String :> Which[
    MemberQ[$arguments, s], italic[s],
    s === page, s,
    MemberQ[$functions, s], ownLink[s],
    StringMatchQ[s, "key" | "value" ~~ DigitCharacter], SubscriptBox[italic[StringDrop[s, -1]], StyleBox[StringTake[s, -1], "TR"]],
    s === "\[Ellipsis]", StyleBox["\[Ellipsis]", "TR"],
    systemQ[s], systemLink[s],
    True, s];

(* Strings that stand for an argument, such as "name" in CoAtNet["name"]. *)
templateStrings[boxes_] := boxes /. s : ("\"name\"" | "\"variant\"" | "\"data\"") :>
  "\"\<\!\(\*StyleBox[\"" <> StringTake[s, {2, -2}] <> "\", \"TI\"]\)\>\"";

(* File names, timm model names and the like are not Wolfram Language. *)
literalQ[s_] := StringStartsQ[s, "-" | "." | "coatnet_" | "Pretraining/" | "$UserBaseDirectory/"];

inlineCode[s_, page_] := Which[
  literalQ[s], Cell[s, "InlineCode"],
  s === "h x w", {formula[italic["h"]], " \[Times] ", formula[italic["w"]]},
  True, formula[decorate[parse[StringReplace[s, "..." -> "\[Ellipsis]"]], page]]];

(* Text with `code` and <links> as the contents of TextData. *)
inline[s_, page_] := Flatten @ StringSplit[
  StringReplace[s, a : DigitCharacter ~~ " x " ~~ b : DigitCharacter :> a <> " \[Times] " <> b], {
    "`" ~~ Shortest[c__] ~~ "`" :> inlineCode[c, page],
    "<" ~~ u : ("http" ~~ Except[">"] ..) ~~ ">" :> ButtonBox[u, BaseStyle -> "Hyperlink", ButtonData -> {URL[u], None}],
    a : DigitCharacter .. ~~ "^" ~~ b : DigitCharacter .. :> formula[SuperscriptBox[a, b]]
  }];

(* ---- the parts of a page ------------------------------------------------------------- *)

cell[content_, style__] := Cell[content, style, CellID -> RandomInteger[{1, 10^9}]];
textCell[s_, style_, page_] := cell[TextData[inline[s, page]], style];
modInfo[] := Cell["   ", "ModInfo"];

usageCell[text_, page_] := cell[TextData @ Flatten @ Riffle[usageLine[#, page] & /@ Cases[blocks[text], bullet[b_] :> b], "\n"], "Usage"];
usageLine[s_, page_] := Module[{parts = First @ StringCases[s, StartOfString ~~ "`" ~~ Shortest[c__] ~~ "` " ~~ rest__ :> {c, rest}], rest},
  rest = inline[Last[parts], page];
  {modInfo[], formula[templateStrings @ decorate[parse[StringReplace[First[parts], "..." -> "\[Ellipsis]"]], page]],
   If[StringQ[First[rest]], Prepend[Rest[rest], "\[LineSeparator]" <> First[rest]], Prepend[rest, "\[LineSeparator]"]]}];

noteCells[text_, page_] := blocks[text] /. {
  (bullet | paragraph)[s_] :> textCell[s, "Notes", page],
  table[rows_] :> tableCell[rows, page]};

(* The five columns of the list of pretrained networks do not fit; Wolfram's pages have three. *)
tableCell[rows : {{_, _, _, _, _} ..}, page_] := tableCell[{#1, #3, #2 <> "; " <> #5 <> "; " <> #4} & @@@ rows, page];
tableCell[rows_, page_] := cell[BoxData[GridBox[Prepend[tableItem[#, page] & /@ #, Cell["      ", "ModInfo"]] & /@ rows]],
  Switch[Length[First[rows]], 2, "2ColumnTableMod", 3, "3ColumnTableMod"]];
tableItem[s_, page_] := If[StringMatchQ[s, "`" ~~ Except["`"] .. ~~ "`"] && !literalQ[StringTrim[s, "`"]],
  decorate[parse[StringTrim[s, "`"]], page],
  Cell[TextData[inline[s, page]], "TableText"]];

seeAlso[text_] := Riffle[
  Cell[BoxData[If[MemberQ[$functions, #], ownLink[#], systemLink[#]]], "InlineSeeAlsoFunction", TaggingRules -> {"PageType" -> "Function"}] & /@
    StringCases[text, "`" ~~ Shortest[f__] ~~ "`" :> f],
  StyleBox[" \[FilledVerySmallSquare] ", "InlineSeparator"]];

(* ---- examples ------------------------------------------------------------------------- *)

(* One example per code block, separated by delimiters; the numbering restarts at each. *)
exampleCells[text_, page_] := Flatten @ Riffle[
  Map[# /. {paragraph[s_] :> textCell[s, "ExampleText", page], code[c_] :> evaluated[c, page]} &,
    DeleteCases[SequenceSplit[blocks[text], {c_code} :> {c}] //. {a___, {p__paragraph}, {c_code}, b___} :> {a, {p, c}, b}, {}]],
  delimiter[]];
delimiter[] := cell[BoxData[InterpretationBox[Cell["\t", "ExampleDelimiter"], $Line = 0; Null]], "ExampleDelimiter"];

(* The page loads the paclet itself, so Needs and the comments in the examples are left out. *)
statements[c_] := Module[{rest = StringTrim[StringReplace[c, {"(*" ~~ Shortest[__] ~~ "*)" -> "", "Needs[\"" <> $context <> "\"];" -> ""}]], lines, found = {}, now = ""},
  lines = StringSplit[rest, "\n"];
  Do[now = If[now === "", line, now <> "\n" <> line];
    If[SyntaxQ[now], AppendTo[found, now]; now = ""], {line, lines}];
  If[now =!= "", fail["incomplete example: ", now]];
  found];

(* The preparation, which gives no output, goes in one input and the result in the next. *)
evaluated[c_, page_] := Module[{all = statements[c], inputs, n = 0},
  Remove["Global`*"] // Quiet;
  inputs = If[Length[all] == 1, all, {StringRiffle[Most[all], "\n"], Last[all]}];
  Map[Function[input, n++; inputGroup[input, n, page]], inputs]];

inputGroup[input_, n_, page_] := Module[{messages = {}, result, in, out},
  result = Block[{$Context = "Global`", $ContextPath = {$context, "System`"}},
    out = Internal`HandlerBlock[{"Message", Replace[#, Hold[m_, True] :> AppendTo[messages, Hold[m]]] &}, Last[ToExpression[input, InputForm, Hold] /. Hold[e___] :> {e}]];
    ToBoxes[out]];
  Print["  ", page, "  ", StringTake[StringReplace[input, "\n" -> " "], UpTo[70]], "  ->  ", ToString[Short[out, 1]], If[messages === {}, "", "   (message)"]];
  in = cell[BoxData[parse[input]], "Input", CellLabel -> "In[" <> ToString[n] <> "]:="];
  If[messages === {} && StringEndsQ[input, ";"], Return[in]];
  Cell[CellGroupData[Flatten @ {in, messageCell[#, n] & /@ messages,
    If[StringEndsQ[input, ";"], {}, cell[BoxData[result], "Output", CellLabel -> "Out[" <> ToString[n] <> "]="]]}, Open]]];

SetAttributes[messageCell, HoldFirst];
messageCell[held_, n_] := Replace[held, Hold[Message[MessageName[f_, tag_], args___]] :>
  cell[BoxData[TemplateBox[{SymbolName[Unevaluated[f]], tag, ToString[ToString[StringForm[MessageName[f, tag], args]], InputForm], 2, n, 1, "Local"}, "MessageTemplate"]],
    "Message", "MSG", CellLabel -> "During evaluation of In[" <> ToString[n] <> "]:="]];

(* ---- pages ---------------------------------------------------------------------------- *)

template[name_] := DeleteCases[Get[FileNameJoin[{$templates, name}]], ExpressionUUID -> _, Infinity];

keywords[page_] := {"CoAtNet", "image classification", "neural network", "convolution", "attention",
  Replace[page, {"CoAtNetTrain" -> "training", "CoAtNetResize" -> "input size", "CoAtNetPretrained" -> "pretrained weights",
    "CoAtNetFeatureExtractor" -> "feature vector", "CoAtNetParameterCount" -> "number of parameters", _ -> "computer vision"}]};

metadata[uri_, page_] := {
  Cell["", "Categorization", a___, CellLabel -> "Paclet Name", b___] :> Cell[$paclet, "Categorization", a, CellLabel -> "Paclet Name", b],
  Cell["", "Categorization", a___, CellLabel -> "Context", b___] :> Cell[$context, "Categorization", a, CellLabel -> "Context", b],
  Cell["XXXX", "Categorization", a___, CellLabel -> "URI", b___] :> Cell[uri, "Categorization", a, CellLabel -> "URI", b],
  Cell["XXXX", "Keywords", ___] :> Sequence @@ (cell[#, "Keywords"] & /@ keywords[page]),
  (TaggingRules -> Association["Paclet" -> "None"]) -> (TaggingRules -> Association["Paclet" -> $paclet])};

guideLink[] := ButtonBox[$guideTitle, BaseStyle -> "Link", ButtonData -> "paclet:" <> $paclet <> "/guide/CoAtNet"];

(* A heading of the template with its examples under it. *)
withExamples[heading_, {}] := heading;
withExamples[heading_, cells_] := Cell[CellGroupData[Prepend[cells, heading], Open]];
subsection[title_] := cell[BoxData[InterpretationBox[Cell[title, "ExampleSubsection"], $Line = 0; Null]], "ExampleSubsection"];

functionPage[page_] := Module[{source = sections[readSource[page], "##"], known, examples},
  known = {"Usage", "Details & Options", "See Also", "Basic Examples", "Scope", "Options", "Applications", "Properties & Relations", "Possible Issues"};
  If[!SubsetQ[known, Keys[source]], fail["unknown sections in ", page, ": ", Complement[Keys[source], known]]];
  examples = Association @ KeyValueMap[
    #1 -> If[#1 === "Options",
      KeyValueMap[withExamples[subsection[StringTrim[#1, "\""]], exampleCells[#2, page]] &, sections[#2, "###"]],
      exampleCells[#2, page]] &,
    KeyDrop[source, {"Usage", "Details & Options", "See Also"}]];
  template["FunctionBaseTemplateExt.nb"] /. metadata[$paclet <> "/ref/" <> page, page] /. {
    Cell["XXXX", "ObjectName", a___] :> Cell[page, "ObjectName", a],
    Cell[_, "Usage", ___] :> usageCell[source["Usage"], page],
    Cell["XXXX", "Notes", ___] :> Sequence @@ noteCells[source["Details & Options"], page],
    Cell[TextData[{Cell[_, "InlineSeeAlsoFunction", ___], add_}], "SeeAlso", a___] :> Cell[TextData[Append[seeAlso[source["See Also"]], add]], "SeeAlso", a],
    Cell["XXXX", "MoreAbout", a___] :> Cell[TextData[guideLink[]], "MoreAbout", a],
    Cell[_, "ExampleInitialization", a___] :> Cell[BoxData[RowBox[{"Needs", "[", "\"\<" <> $context <> "\>\"", "]"}]], "ExampleInitialization", a],
    h : Cell[_, "PrimaryExamplesSection", ___] :> withExamples[h, examples["Basic Examples"]],
    (* the template's own option subsections are placeholders *)
    Cell[CellGroupData[{h : Cell[BoxData[InterpretationBox[Cell["Options", ___], ___]], "ExampleSection", ___], ___}, ___], ___] :>
      withExamples[h, Lookup[examples, "Options", {}]],
    h : Cell[BoxData[InterpretationBox[Cell[title_, "ExampleSection", ___], ___]], "ExampleSection", ___] :> withExamples[h, Lookup[examples, title, {}]]}
];

(* "- `f`: what it does" *)
guideEntry[s_] := Module[{f, text}, {f, text} = First @ StringCases[s, "`" ~~ Shortest[f1__] ~~ "`: " ~~ t__ :> {f1, t}];
  cell[TextData[{Cell[BoxData[ownLink[f]], "InlineGuideFunction", TaggingRules -> {"PageType" -> "Function"}], " \[LongDash] " <> text}], "GuideText"]];

(* "authors, title, <link>": the build only keeps a reference whole if all of it is the link. *)
reference[s_] := First @ StringCases[s, t__ ~~ ", <" ~~ u__ ~~ ">" :>
  cell[TextData[ButtonBox[t, BaseStyle -> "Hyperlink", ButtonData -> {URL[u], None}]], "GuideRelatedLinks"]];

$systemGuides = <|"Neural Networks" -> "NeuralNetworks", "Machine Learning" -> "MachineLearning", "Image Processing & Analysis" -> "ImageProcessing"|>;
$guideHeadings = {"Abstract", "Functions", "Related guides", "Reference"};

guidePage[] := Module[{source = sections[readSource["Guide"], "##"], groups},
  If[Keys[source] =!= $guideHeadings, fail["the sections of Guide.md must be ", $guideHeadings]];
  groups = KeyValueMap[
    Cell[CellGroupData[Prepend[guideEntry /@ Cases[blocks[#2], bullet[b_] :> b], cell[#1, "GuideFunctionsSubsection"]], Open]] &,
    sections[source["Functions"], "###"]];
  template["GuideBaseTemplateExt.nb"] /. metadata[$paclet <> "/guide/CoAtNet", "Guide"] /. {
    Cell["XXXX", "GuideTitle", a___] :> Cell[$guideTitle, "GuideTitle", a],
    Cell["XXXX", "GuideAbstract", ___] :> Sequence @@ (textCell[First[#], "GuideAbstract", "Guide"] & /@ blocks[source["Abstract"]]),
    Cell[CellGroupData[{h : Cell[_, "GuideFunctionsSection", ___], ___}, o_]] :> Cell[CellGroupData[Prepend[Riffle[groups, cell["\t", "GuideDelimiter"]], h], o]],
    Cell[CellGroupData[{h : Cell[_, "GuideMoreAboutSection", ___], ___}, o_]] :> Cell[CellGroupData[Prepend[
      cell[TextData[ButtonBox[#, BaseStyle -> "Link", ButtonData -> "paclet:guide/" <> $systemGuides[#]]], "GuideMoreAbout"] & /@
        Cases[blocks[source["Related guides"]], bullet[b_] :> b], h], o]],
    h : Cell[_, "GuideRelatedLinksSection", ___] :> Cell[CellGroupData[{h, reference[blocks[source["Reference"]][[1, 1]]]}, Open]]}
];

(* ---- the submission notebook ---------------------------------------------------------- *)

(* The text of Submission.md in the notebook that Wolfram's own generator makes from the paclet. *)
submissionNotebook[] := Module[{source = sections[readSource["Submission"], "##"], copy, nb, names, items, ticked, picture},
  Needs["PacletResource`" -> None];
  (* a copy with only the paclet's own files, so that nothing else in this folder is listed *)
  copy = CreateDirectory[];
  Scan[CopyFile[FileNameJoin[{$root, #}], FileNameJoin[{copy, #}]] &, {"PacletInfo.wl", "LICENSE"}];
  Scan[CopyDirectory[FileNameJoin[{$root, #}], FileNameJoin[{copy, #}]] &, {"Kernel", "Documentation"}];
  nb = PacletResource`DefinitionNotebook`GeneratePacletDefinitionNotebook[PacletObject[File[copy]], <|"PublisherID" -> First[StringSplit[$paclet, "/"]]|>];
  DeleteDirectory[copy, DeleteContents -> True];
  If[!MatchQ[nb, _Notebook], fail["Wolfram's generator gave ", Short[nb]]];

  names[key_] := Cases[blocks[source[key]], bullet[b_] :> b];
  items[key_] := textCell[#, "Item", "Submission"] & /@ names[key];
  picture = Cell[BoxData[ToBoxes[headline[]]], "Output"];
  nb = Fold[fillGroup, nb, {
    "HeroImage" -> {picture},
    "LongDescription" -> (textCell[First[#], "Text", "Submission"] & /@ blocks[source["Basic Description"]]),
    "Details" -> noteCells[source["Details"], "Submission"],
    "SourceControlURL" -> (textCell[First[#], "Text", "Submission"] & /@ blocks[source["Source Control Repository"]]),
    "Keywords" -> items["Keywords"],
    "Source/Reference Citation" -> items["References"],
    "Links" -> items["Links"],
    "Author Notes" -> (textCell[First[#], "Text", "Submission"] & /@ blocks[source["Author Notes"]])}];

  (* the examples, after the group that loads the paclet and in place of the template's own *)
  nb = nb /. Cell[CellGroupData[{h : Cell[__, CellTags -> {___, "ExampleNotebook", ___}, ___], rest__}, o_], r___] :>
    Cell[CellGroupData[Join[{h, FirstCase[{rest}, Cell[CellGroupData[{Cell[__, CellTags -> {___, "ExampleInitialization", ___}, ___], ___}, _], ___], fail["no initialization group"], Infinity]}, KeyValueMap[
      withExamples[cell[#1, "Subsection"], exampleCells[#2, "Submission"] /. "ExampleText" -> "Text"] &, sections[source["Examples"], "###"]]], o], r];

  (* tick the boxes *)
  ticked = Join[names["Categories"], names["Environments"], names["Disclosures"], {"Windows", "MacOSX", "Unix"}];
  If[!SubsetQ[Cases[nb, CheckboxBox[_, {False, v_}, ___] :> v, Infinity], ticked], fail["unknown choice among ", ticked]];
  nb = nb /. CheckboxBox[_, {False, v_}, a___] :> CheckboxBox[If[MemberQ[ticked, v], v, False], {False, v}, a];

  (* the notebook belongs in the paclet's own folder, wherever that is *)
  nb /. {
    ("PacletDirectoryType" -> _) -> ("PacletDirectoryType" -> "Notebook"),
    ("PacletDirectory" -> _String) :> Sequence[],
    RowBox[{"PacletDirectoryLoad", "[", _, "]"}] :> RowBox[{"PacletDirectoryLoad", "[", RowBox[{"NotebookDirectory", "[", "]"}], "]"}],
    "\"MyPublisherID`MyPaclet`\"" -> "\"" <> $context <> "\"",
    Cell[c_, "MainGuideChooser", a___, TaggingRules -> _, b___] :> Cell[c, "MainGuideChooser", a,
      TaggingRules -> {"MainGuidePageString" -> "Documentation/English/Guides/CoAtNet.nb", "Refreshing" -> False, "Relative" -> True}, b]}
];

(* Replaces what the template has under the heading with this tag. *)
fillGroup[nb_, tag_ -> cells_] := Module[{new},
  new = nb /. Cell[CellGroupData[{h : Cell[__, CellTags -> {___, tag, ___}, ___], ___}, o_], r___] :> Cell[CellGroupData[Prepend[cells, h], o], r];
  If[new === nb, fail["the template has no section ", tag]]; new];

(* Top: the stages of CoAtNet-0 for a 224 x 224 image. The picture gets smaller, the channels more.
   Bottom: what one position looks at in the two kinds of stages. One unit is one point. *)
headline[] := Module[{blue = RGBColor["#2B69A8"], orange = RGBColor["#D9742B"], stages, text, block, panel, x = 24},
  stages = {{"image", 224, 3, Lighter[Gray, 0.55]}, {"stem", 112, 64, RGBColor["#8FB8DE"]}, {"convolution", 56, 96, RGBColor["#4C8BC9"]},
    {"convolution", 28, 192, blue}, {"attention", 14, 384, RGBColor["#F0A04B"]}, {"attention", 7, 768, orange}};
  text[s_, size_, color_, at_, offset_: {0, 0}] := Text[Style[s, size, color, FontFamily -> "Source Sans Pro"], at, offset];
  block[{name_, size_, channels_, color_}] := With[{h = 17 Log2[size / 3.5], d = 4 Log2[channels], x0 = x, y = 345},
    x += h + d + 28;
    {EdgeForm[{White, AbsoluteThickness[1]}],
     Lighter[color, 0.35], Polygon[{{x0, y + h/2}, {x0 + h, y + h/2}, {x0 + h + d, y + h/2 + d}, {x0 + d, y + h/2 + d}}],
     Darker[color, 0.2], Polygon[{{x0 + h, y + h/2}, {x0 + h + d, y + h/2 + d}, {x0 + h + d, y - h/2 + d}, {x0 + h, y - h/2}}],
     color, Rectangle[{x0, y - h/2}, {x0 + h, y + h/2}],
     text[name, 18, GrayLevel[0.2], {x0 + (h + d)/2, 270}],
     text[Row[{size, " \[Times] ", size}], 15, GrayLevel[0.4], {x0 + (h + d)/2, 248}]}];
  (* a map of 7 x 7 positions; weight[i, j] is how much the one in the middle takes from each *)
  panel[x0_, color_, title_, line1_, line2_, weight_] := {
    EdgeForm[None], Lighter[color, 0.88], Rectangle[{x0, 20}, {x0 + 320, 220}],
    EdgeForm[{Lighter[color, 0.88], AbsoluteThickness[2]}],
    Table[{Lighter[color, 1 - weight[i, j]], Rectangle[{x0 + 100 + 22 i - 11, 120 + 22 j - 11}, {x0 + 100 + 22 i + 11, 120 + 22 j + 11}]}, {i, -3, 3}, {j, -3, 3}],
    text[title, 22, Darker[color, 0.2], {x0 + 190, 152}, {-1, 0}],
    text[line1, 18, GrayLevel[0.2], {x0 + 190, 118}, {-1, 0}],
    text[line2, 18, GrayLevel[0.2], {x0 + 190, 94}, {-1, 0}]};
  Graphics[{
    block /@ stages,
    panel[20, blue, "Convolution", "looks at the", "neighbours", Which[#1 == #2 == 0, 1, Max[Abs[{##}]] == 1, 0.5, True, 0] &],
    panel[360, orange, "Attention", "looks at the", "whole image", If[#1 == #2 == 0, 1, 0.28 + 0.11 Mod[3 #1^2 + 2 #1 #2 + #2, 5]] &]},
    PlotRange -> {{0, 700}, {0, 420}}, PlotRangePadding -> None, ImageSize -> 700, Background -> White]];

(* ---- saving ---------------------------------------------------------------------------- *)

save[nb_, path__] := Module[{file = FileNameJoin[{$root, path}], object},
  Quiet @ CreateDirectory[DirectoryName[file]];
  object = NotebookPut[nb];
  NotebookSave[object, file]; NotebookClose[object];
  If[!MatchQ[Quiet @ Get[file], _Notebook], fail["could not save ", file]];
  Print["saved ", file, "  (", Round[FileByteCount[file] / 1000.], " kB)"]];

wanted = Rest[$ScriptCommandLine];
If[wanted === {}, wanted = Append[$functions, "Guide"]];
If[!SubsetQ[Join[$functions, {"Guide", "Submission"}], wanted], fail["the pages are ", Join[$functions, {"Guide", "Submission"}]]];

UsingFrontEnd @ Do[
  SeedRandom[name];   (* cell IDs that stay the same *)
  Switch[name,
    "Submission", save[submissionNotebook[], "ResourceDefinition.nb"],
    "Guide",
    save[guidePage[], "Documentation", "English", "Guides", "CoAtNet.nb"],
    _, save[functionPage[name], "Documentation", "English", "ReferencePages", "Symbols", name <> ".nb"]],
  {name, wanted}];

End[];
