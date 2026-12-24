# Documentation drafts

These files hold the text and examples for the paclet's documentation pages.
They are drafts to copy into Wolfram's documentation notebooks, not finished
documentation, and they are not part of the built paclet.

| Draft | Page to create |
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

## Create the pages

The paclet is named `MohammedTalafha1/CoAtNet`, and its functions are in the
context ``MohammedTalafha1`CoAtNet` ``. The part before the slash is the publisher
ID. Wolfram requires it in both names, so create the pages with these names.

1. Add `{"Documentation"}` to the `"Extensions"` list in `PacletInfo.wl`. Wolfram
   then looks for the English pages in the folder `Documentation/English`.
2. In desktop Wolfram, open the Documentation Tools palette. Create one guide
   page, and one reference page for each function.
3. Copy the text from each draft into the matching sections. Do not copy the
   "Expected" lines: evaluate each example so that the page shows real output.
4. Copy options into the three-column options table (name, default,
   description), without a header row.
5. Build the documentation from the definition notebook and fix any problems
   that Check reports.
