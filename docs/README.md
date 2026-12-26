# Documentation

The [main page](../README.md) explains how to install the paclet and shows a first example.

## Find a page by task

| Task | Page |
|---|---|
| Classify images without training a network | [`CoAtNetPretrained`](pages/CoAtNetPretrained.md) |
| Train a network on your own images | [`CoAtNetTrain`](pages/CoAtNetTrain.md) |
| Adapt a pretrained network to your own labels | [`CoAtNetPretrained`, Applications](pages/CoAtNetPretrained.md#applications) |
| Give one image several labels | [`CoAtNet`, option `"MultiLabel"`](pages/CoAtNet.md#multilabel) |
| Use greyscale images, or arrays with any number of channels | [`CoAtNet`, option `"InputChannels"`](pages/CoAtNet.md#inputchannels) |
| Turn images into feature vectors | [`CoAtNetFeatureExtractor`](pages/CoAtNetFeatureExtractor.md) |
| Move a trained network to larger images | [`CoAtNetResize`](pages/CoAtNetResize.md) |
| Choose a variant | [The networks, Variants](networks.md#variants) |
| Change the design of a variant | [`CoAtNetConfig`](pages/CoAtNetConfig.md) |
| Run a long training with checkpoints | [Training, The training script](training.md#the-training-script) |

## All pages

* **Functions:** each function has a page in [`pages`](pages), with its options and examples.
* **[The networks](networks.md):** all the variants, and how they are built.
* **[Training](training.md):** memory and speed, the paper's recipe, the training script, and
  weights from timm.
* **[Working on the paclet](development.md):** where the files are, how to run the tests, and how
  to change the documentation and publish the paclet.

The folder `Documentation` holds the function pages again, as Wolfram notebooks for the
published paclet.
