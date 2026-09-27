#!/usr/bin/env wolframscript
(* Runs every test and prints a short report. From the repository root:
     wolframscript -file Tests/RunTests.wls *)
report = TestReport[FileNameJoin[{DirectoryName[$InputFileName], "CoAtNet.wlt"}]];
Print["passed ", report["TestsSucceededCount"], ", failed ", report["TestsFailedCount"]];
Scan[
  Print["FAILED ", #["TestID"], "\n  expected: ", #["ExpectedOutput"], "\n  actual:   ", #["ActualOutput"],
    If[#["ActualMessages"] =!= {}, "\n  messages: " <> ToString[#["ActualMessages"]], ""]] &,
  Flatten[Values /@ Values[report["TestsFailed"]]]
];
Exit[If[report["AllTestsSucceeded"], 0, 1]];
