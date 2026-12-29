# Working on the paclet

Download the files:

```bash
git clone https://github.com/mtalafha90/CoAtNet_Mathematica.git
```

Run all commands from the main folder of the repository. The free Wolfram Engine is enough for
everything except submitting the paclet.

## Where things are

| Place | Contents |
|---|---|
| `Kernel/CoAtNet.wl` | all the code of the paclet |
| `PacletInfo.wl` | the name, version and requirements of the paclet |
| `Documentation` | the documentation as Wolfram notebooks, made from `docs/pages` |
| `ResourceDefinition.nb` | the notebook for submitting the paclet, made from `docs/pages/Submission.md` |
| `docs` | the documentation to read on GitHub |
| `docs/pages` | the source of the notebooks: a page for each function, the guide page and the text for the submission |
| `docs/CheckExamples.wls`, `docs/MakePages.wls` | the scripts that check the examples and make the notebooks |
| `Pretraining` | the scripts that train networks and convert weights, explained in [Training](training.md) |
| `Tests` | the tests |

A built paclet contains only `PacletInfo.wl`, `Kernel` and `Documentation`.

The paclet is named `MohammedTalafha/CoAtNet`, and its functions are in the context
`` MohammedTalafha`CoAtNet` ``. The first part is the publisher ID, which Wolfram requires in the
name of every paclet in its Paclet Repository.

If you add a function, also add its full name to the list `"Symbols"` in `PacletInfo.wl`, and write
a page for it in `docs/pages`.

While you change the code, you can load the source file directly:

```wolfram
Get["/path/to/CoAtNet_Mathematica/Kernel/CoAtNet.wl"]
```

## Run the tests

```bash
wolframscript -file Tests/RunTests.wls
```

All 56 tests pass under Wolfram Engine 15.0. Older versions have not been tested and are not
supported. The tests cover:

* the settings of the variants, and the messages for wrong input;
* the building blocks: layer normalisation, the tables of relative attention, attention, and the
  shapes of the blocks;
* whole networks: probabilities, labels, several labels for one image, feature vectors, arrays in
  place of images, the number of parameters, and the smallest image size (32 x 32);
* training: the loss falls, the tables of relative attention change, the fixed arrays do not, and
  your own options are used;
* the learning rate schedule and label smoothing;
* resizing;
* stochastic depth;
* `CoAtNetPretrained`, with a small local network in place of the published files;
* the `-rw` variants, whose numbers of parameters must equal timm's.

The training tests use only the small CoAtNet-Nano on simple made-up images. The tests do not
compare results with timm, because this needs PyTorch. `Pretraining/ConvertTimm.wls` does that.

## Change the documentation

Change the files in `docs/pages`, not the notebooks in `Documentation`: a script makes the
notebooks from these files and replaces the old ones.

### 1. Check the examples

```bash
wolframscript -file docs/CheckExamples.wls
```

This runs each example and prints its result, so that you can compare it with the "Expected" line in
the page. It skips the examples that need a download. To run those too:

```bash
wolframscript -file docs/CheckExamples.wls all
```

All 48 examples of the function pages run without problems under Wolfram Engine 15.0, and their
results match the "Expected" lines.

### 2. Make the notebooks

Make all the pages again:

```bash
wolframscript -file docs/MakePages.wls
```

Or make only the pages you name:

```bash
wolframscript -file docs/MakePages.wls CoAtNetTrain Guide
```

The script fills in the templates of Wolfram's Documentation Tools palette and runs every example, so
the pages show real results. The first run downloads MNIST, CIFAR-100 and two pretrained networks.

* Leave the placeholders `XXXX` in the notebooks. They mark sections that are not used, and the
  build removes them.
* Do not use Generate Function Pages in the palette. It would replace the pages with empty ones.

### 3. Build the documentation

This makes the finished documentation in the folder `build`, which git ignores:

```wolfram
Needs["PacletTools`"];
PacletDocumentationBuild["/path/to/CoAtNet_Mathematica"]
```

## Publish a new version

The paclet is in the
[Wolfram Paclet Repository](https://resources.wolframcloud.com/PacletRepository/resources/MohammedTalafha/CoAtNet/).
To publish a change, first raise `"Version"` in `PacletInfo.wl`. The number has three parts, such as
`1.0.0`:

* Raise the first part if code that uses the paclet may stop working.
* Raise the second part for new features.
* Raise the third part for corrections.

`ResourceDefinition.nb` is the notebook for submitting the paclet. Make it again after you change
`docs/pages/Submission.md` or `PacletInfo.wl`:

```bash
wolframscript -file docs/MakePages.wls Submission
```

The next steps need desktop Wolfram. Sign in with the account that owns the publisher ID, and set
the ID:

```wolfram
CloudConnect["your Wolfram ID"];
$PublisherID = "MohammedTalafha"
```

Open `ResourceDefinition.nb` in the same session. If you see grey boxes at the top, choose
**Enable Dynamics**. Then use the toolbar of the notebook:

1. Choose **Check ▶ All**, and fix what it reports.
2. Choose **Build ▶ All**.
3. Choose **Check ▶ All** again. This time it also checks the built paclet.
4. Choose **Submit to Repository**. Wolfram sends you an email when the paclet is published.
