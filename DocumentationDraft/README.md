# Documentation drafts

These files hold the text and examples for the paclet's documentation pages.
`MakePages.wls` turns them into the notebooks in `Documentation/English`. Change the
drafts, not the notebooks, and make the pages again.

| Draft | Page |
|---|---|
| `Guide.md` | the main guide page |
| `CoAtNet.md` | reference page for `CoAtNet` |
| `CoAtNetConfig.md` | reference page for `CoAtNetConfig` |
| `CoAtNetVariants.md` | reference page for `CoAtNetVariants` |
| `CoAtNetTrain.md` | reference page for `CoAtNetTrain` |
| `CoAtNetResize.md` | reference page for `CoAtNetResize` |
| `CoAtNetPretrained.md` | reference page for `CoAtNetPretrained` |
| `CoAtNetFeatureExtractor.md` | reference page for `CoAtNetFeatureExtractor` |
| `CoAtNetParameterCount.md` | reference page for `CoAtNetParameterCount` |

## Check the examples first

All 48 examples, including those that need a download (MNIST and the pretrained networks), run without
problems under Wolfram Engine 15.0, and their results match the "Expected" lines.

From the repository root:

```bash
wolframscript -file DocumentationDraft/CheckExamples.wls
```

This runs each example separately and prints its result, so you can compare it
with the "Expected" line in the draft. Examples that need a download are
skipped. To run those too:

```bash
wolframscript -file DocumentationDraft/CheckExamples.wls all
```

## Text for the "Disclosures" section

Wolfram asks for effects outside the paclet to be listed in the definition
notebook. Suggested text:

> `CoAtNetPretrained` downloads files of 61 to 296 MB from
> <https://github.com/mtalafha90/CoAtNet-Weights> the first time each network is
> requested, and saves them in `$UserBaseDirectory/ApplicationData/CoAtNet/Pretrained`.
> The `-rw` weights come from the timm library under the Apache License 2.0; those
> for CIFAR-100 were trained further.
> The paclet's other functions do not download or save files themselves.

## Make the pages

From the repository root, for every page or only the named ones:

```bash
wolframscript -file DocumentationDraft/MakePages.wls
wolframscript -file DocumentationDraft/MakePages.wls CoAtNetTrain Guide
```

`MakePages.wls Submission` writes `ResourceDefinition.nb`, the notebook for submitting the
paclet to the Wolfram Paclet Repository, from `Submission.md` and Wolfram's own template.
Make it again after changing `PacletInfo.wl`.

All this works with the free Wolfram Engine. It fills in the templates of Wolfram's own
Documentation Tools palette and evaluates every example, so the pages show real output.
The first run also downloads MNIST, CIFAR-100 and two pretrained networks. Leave the
placeholders `XXXX` in the notebooks: they mark sections that are not used, and the
build removes them. Do not use Generate Function Pages in the palette, which would
replace the pages with empty ones.

To build the finished documentation into the folder `build`, which git ignores:

```wolfram
PacletTools`PacletDocumentationBuild["/path/to/CoAtNet_Mathematica"]
```

The paclet is named `MohammedTalafha1/CoAtNet`, and its functions are in the
context ``MohammedTalafha1`CoAtNet` ``. The part before the slash is the publisher
ID, which Wolfram requires in both names.
