# CoAtNet: Convolution and Attention Networks for Images

## Abstract

CoAtNet networks combine two ways of reading an image. The first stages use
convolution, which is good at local detail. The later stages use attention,
which relates distant parts of the image to each other. This paclet builds
CoAtNet networks from standard Wolfram neural network layers. You can use them
to classify images, to detect several findings in one image, or to turn images
into feature vectors for other models.

Networks built with `CoAtNet` start untrained. `CoAtNetPretrained` gives pretrained networks, downloaded on first use: a CoAtNet-0 trained from scratch on CIFAR-100, four ImageNet-1k classifiers converted from the PyTorch library timm, and one of those fine-tuned on CIFAR-100.

## Functions

### Build a network

- `CoAtNet`: build a network from a named variant or a configuration
- `CoAtNetVariants`: list the named variants
- `CoAtNetConfig`: get a variant's configuration, with optional changes

### Train and use a network

- `CoAtNetTrain`: train a network with suitable default settings
- `CoAtNetResize`: move a trained network to another input size
- `CoAtNetFeatureExtractor`: turn a classifier into a feature extractor
- `CoAtNetParameterCount`: count the parameters of a network
- `CoAtNetPretrained`: get a pretrained network

## Related guides

- Neural Networks
- Machine Learning
- Image Processing & Analysis

## Reference

Z. Dai, H. Liu, Q. V. Le and M. Tan, "CoAtNet: Marrying Convolution and
Attention for All Data Sizes", NeurIPS 2021, <https://arxiv.org/abs/2106.04803>
