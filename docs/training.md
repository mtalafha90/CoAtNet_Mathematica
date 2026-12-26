# Training

[`CoAtNetTrain`](pages/CoAtNetTrain.md) trains a network on your own images, and its page explains
all its options. This page covers memory and speed, the paper's recipe, the training script, and
how the weights of timm were converted.

## Memory and speed

A GPU makes training practical for the larger variants: add `TargetDevice -> "GPU"`. These batch
sizes work for CoAtNet-0 on a GPU with 16 GB of memory:

| Image size | Batch size | Training time for each image |
|---|---:|---:|
| 224 x 224 | 16 | about 30 ms |
| 384 x 384 | 8 | about 90 ms |

Also give a batch size when you apply a network to many images:

```wolfram
net[images, TargetDevice -> "GPU", BatchSize -> 8]
```

## The paper's recipe

The paper raises the learning rate slowly at the start, lowers it on a cosine curve, and smooths
the labels:

```wolfram
trained = CoAtNetTrain[net, trainingData, "LearningRateWarmup" -> 0.05,
  "LearningRateDecay" -> "Cosine", "LabelSmoothing" -> 0.1, TargetDevice -> "GPU"];
```

The paper also uses [stochastic depth](networks.md#stochastic-depth), which is an option of
`CoAtNet`, and weight decay. `NetTrain` does not have the same weight decay. The nearest option is
L2 regularisation, as shown on the page of [`CoAtNetTrain`](pages/CoAtNetTrain.md).

After this, the paper trains the network a little more on larger images. `CoAtNetResize` prepares
the network for them:

```wolfram
larger = CoAtNetResize[trained,
  CoAtNet["CoAtNet-0", "InputSize" -> 384, "Classes" -> {"cat", "dog", "owl"}]];
```

## The training script

`Pretraining/Pretrain.wls` trains a network on a whole dataset, saves it, and measures its
accuracy. Run it from the main folder of the repository:

```bash
wolframscript -file Pretraining/Pretrain.wls --data CIFAR-100 --variant CoAtNet-0 \
  --size 64 --rounds 100 --out runs/c0-cifar100
```

The script:

* follows the paper's recipe as far as Wolfram allows: Adam with a warm-up and cosine decay, label
  smoothing of 0.1 and stochastic depth of 0.1, with L2 regularisation in place of the paper's
  weight decay;
* crops and flips the training images at random;
* measures the loss and the error on the held-out images after every round;
* keeps the last two checkpoints, so that `--resume` can continue an interrupted run;
* writes the final network (`.wlnet`), a log (`log.txt`), and the accuracy and checksum
  (`summary.json`) to the folder given with `--out`.

`--data` can also be a folder of your own. It needs the subfolders `train` and `val`, each with one
folder of images for each class. ImageNet usually has this layout, but the script has not been
run on ImageNet.

The top of the script lists all its options.

### Start from pretrained weights

With `--from`, training starts from existing weights instead of from scratch:

```bash
wolframscript -file Pretraining/Pretrain.wls --data CIFAR-100 --variant CoAtNet-0-rw \
  --from ImageNet-1k --size 128 --rounds 15 --lr 0.0001 --out runs/c0rw-cifar100
```

Give `--from` either the data of a [pretrained network](pages/CoAtNetPretrained.md) of the same
variant, such as `ImageNet-1k`, or a `.wlnet` file. The script resizes the weights to `--size`. It
starts with a new classifier, unless the old network has the same classes.

### Results on CIFAR-100

The two commands above made the CIFAR-100 networks that `CoAtNetPretrained` offers. Both ran on an
RTX A4500 laptop GPU. The accuracy is on the 10,000 test images of CIFAR-100.

| | CoAtNet-0 | CoAtNet-0-rw |
|---|---|---|
| Start | from scratch | ImageNet-1k weights |
| Image size | 64 x 64 | 128 x 128 |
| Rounds | 100 | 15 |
| First choice correct (top-1) | 76.0% | 89.7% |
| Among the first five choices (top-5) | 91.8% | 98.2% |
| Time | 2 hours 39 minutes (1.6 minutes for each round) | about 70 minutes |

* The two runs also differ in image size and design, so the pretrained weights may explain only
  part of the difference.
* The script saves the network of the last round, so the test images do not influence the result.
  An earlier version saved the round that did best on the test images. CoAtNet-0 was made with
  that version, so its accuracy on completely new images may be slightly lower.
* The last round of CoAtNet-0-rw was repeated from the checkpoint of round 14.
* On this GPU, one round over ImageNet-1k at 224 x 224 would take about 9.4 hours. The paper trains
  for 300 rounds.

## Convert weights from timm

Two scripts turn the weights of a timm network into a Wolfram network. The first one needs Python
with PyTorch, timm and h5py:

```bash
python Pretraining/ExportTimm.py coatnet_0_rw_224.sw_in1k runs/timm
```

It saves all the weights, the class names, and timm's output for a fixed random input. The second
script fills the Wolfram network with these weights:

```bash
wolframscript -file Pretraining/ConvertTimm.wls \
  runs/timm/coatnet_0_rw_224.sw_in1k.h5 CoAtNet-0-rw runs/timm
```

It stops with an error if any weights are left over, or if the output of the new network does not
match timm's. The published networks match closely, with the same five most likely classes:

| Network | Weights from timm | Largest difference in the output |
|---|---|---:|
| CoAtNet-Nano-rw | `coatnet_nano_rw_224.sw_in1k` | 0.0000004 |
| CoAtNet-0-rw | `coatnet_0_rw_224.sw_in1k` | 0.0000015 |
| CoAtNet-1-rw | `coatnet_1_rw_224.sw_in1k` | 0.0000018 |
| CoAtNet-2-rw | `coatnet_2_rw_224.sw_in12k_ft_in1k` | 0.00002 |

The output here means the class scores before they become probabilities (logits).

timm measured the accuracy of these networks on the centre of each image: a crop of 95%, or 90% for
Nano-rw. The Wolfram networks stretch the whole image to 224 x 224 instead, so crop images that are
not square first, for example with `ImageCrop`.

## What is not included

* **ImageNet weights for the paper's variants.** The authors of the paper have not released their
  weights. Weights from other copies of the paper's design are not included either.
* **Weight decay as in the paper, mixed precision and random changes to the training images** are
  not part of `CoAtNetTrain`. Use the options of `NetTrain`, and prepare the images yourself.
