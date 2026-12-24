#!/usr/bin/env wolframscript
(* Runs every example in the documentation drafts and prints its result.
   From the repository root:
     wolframscript -file DocumentationDraft/CheckExamples.wls
     wolframscript -file DocumentationDraft/CheckExamples.wls all    (also those that need a download) *)
$here = DirectoryName[$InputFileName];
Get[FileNameJoin[{$here, "..", "Kernel", "CoAtNet.wl"}]];
$all = MemberQ[$ScriptCommandLine, "all"];
$problems = 0;

runExample[code_String] := Module[{expectMessage, messages = False, result},
  If[StringContainsQ[code, "needs a download"] && !$all, Print["  skipped (needs a download)"]; Return[Null]];
  expectMessage = StringContainsQ[code, "gives a message"];
  result = Block[{$Context = "Example`", $ContextPath = {"System`", "MohammedTalafha1`CoAtNet`"}},
    Quiet[Remove["Example`*"], Remove::rmnsm];
    Check[ToExpression[code], messages = True; $Failed]];
  If[messages =!= expectMessage,
    $problems++; Print["  PROBLEM: ", If[messages, "unexpected message", "expected a message, got none"]]];
  Print["  ", ToString[Short[result, 4]]]
];

Do[
  Print["\n== ", FileNameTake[file]];
  MapIndexed[
    (Print[" example ", First[#2]]; runExample[#1]) &,
    StringCases[Import[file, "Text"], "```wolfram\n" ~~ Shortest[code__] ~~ "\n```" :> code]],
  {file, FileNames["CoAtNet*.md" | "Submission.md", $here]}
];
Print["\nexamples with problems: ", $problems];
Exit[If[$problems == 0, 0, 1]];
