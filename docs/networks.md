# The networks

This page lists the variants and explains how they are built. To build a network, use
[`CoAtNet`](pages/CoAtNet.md). To see or change the settings of a variant, use
[`CoAtNetConfig`](pages/CoAtNetConfig.md).

## From image to result

An image passes through a stem, four stages and a head. The stem and each stage halve the
height and width, so both must be multiples of 32.

| Part | Type | What it does | Height and width |
|---|---|---|---|
| S0, the stem | convolution | two 3 x 3 convolutions | 1/2 of the input |
| S1 | MBConv | depthwise convolution with squeeze-and-excitation | 1/4 |
| S2 | MBConv | the same | 1/8 |
| S3 | Transformer | relative attention | 1/16 |
| S4 | Transformer | the same | 1/32 |
| Head | classifier | layer normalisation, average pooling and classification | one number for each class |

Arrays always have the order {channels, height, width}.

## Variants

The blocks and channels are listed for the stem first, then for S1 to S4. The parameters are
counted with [`CoAtNetParameterCount`](pages/CoAtNetParameterCount.md), for 224 x 224 colour
images and 1,000 classes.

| Variant | Blocks | Channels | Parameters (millions) | Design |
|---|---|---|---:|---|
| CoAtNet-0 | 2, 2, 3, 5, 2 | 64, 96, 192, 384, 768 | 24.4 | paper |
| CoAtNet-1 | 2, 2, 6, 14, 2 | 64, 96, 192, 384, 768 | 41.6 | paper |
| CoAtNet-2 | 2, 2, 6, 14, 2 | 128, 128, 256, 512, 1024 | 73.6 | paper |
| CoAtNet-3 | 2, 2, 6, 14, 2 | 192, 192, 384, 768, 1536 | 164.5 | paper |
| CoAtNet-4 | 2, 2, 12, 28, 2 | 192, 192, 384, 768, 1536 | 273.0 | paper |
| CoAtNet-Nano | 2, 1, 1, 1, 1 | 16, 16, 32, 64, 128 | 0.38 | this paclet |
| CoAtNet-Nano-rw | 2, 3, 4, 6, 3 | 64, 64, 128, 256, 512 | 15.1 | timm |
| CoAtNet-0-rw | 2, 2, 3, 7, 2 | 64, 96, 192, 384, 768 | 27.4 | timm |
| CoAtNet-1-rw | 2, 2, 6, 14, 2 | 64, 96, 192, 384, 768 | 41.7 | timm |
| CoAtNet-2-rw | 2, 2, 6, 14, 2 | 128, 128, 256, 512, 1024 | 73.9 | timm |

The blocks and channels of CoAtNet-0 to CoAtNet-4 come from Table 3 of the paper, with one
correction: the paper prints 1026 channels for the last stage of CoAtNet-2, and this paclet uses
1024. The paper gives 25, 42, 75, 168 and 275 million parameters. It does not describe every
detail, for example of the head, so the numbers here differ slightly. The code for these variants
is written from scratch.

CoAtNet-Nano is not in the paper. It is built like the paper's variants, but it is very small, for
tests and quick trials. The variants from timm are explained [below](#the-timm-variants).

## The blocks

### MBConv block (S1 and S2)

```text
input -> batch norm -> 1 x 1 convolution, more channels -> batch norm -> GELU
      -> 3 x 3 depthwise convolution -> batch norm -> GELU
      -> squeeze-and-excitation -> 1 x 1 convolution, fewer channels -> add the shortcut
```

A depthwise convolution filters each channel on its own. Squeeze-and-excitation then scales
each channel by a factor that it computes from the whole image. The shortcut is the input of the
block. When the size halves, the shortcut uses 2 x 2 pooling and a 1 x 1 convolution.

### Transformer block (S3 and S4)

```text
x <- shortcut(x) + attention(norm(x))
x <- x + MLP(norm(x))
```

Here `norm` is layer normalisation, and `MLP` is two 1 x 1 convolutions with GELU between them.
When the size halves, the normalised input is pooled before attention, and the shortcut uses
pooling and a 1 x 1 convolution, as in equation 5 of the paper.

### Relative attention

Attention compares every position in the image with every other position, and gives each pair a
score. In relative attention, the score also depends on the offset between the two positions
(equation 3 of the paper). Each attention head learns one number for each offset. For `h x w`
positions, these numbers form a table of size `(2h - 1) x (2w - 1)`. The same offset always gets
the same number, wherever the two positions are in the image.

Wolfram has no layer that looks up numbers in a table. The paclet does the lookup exactly, with
two matrix products and fixed arrays of zeros and ones. Training changes the table, but never
the fixed arrays.

The size of the table depends on the image size, so a network works for one image size only. Use
[`CoAtNetResize`](pages/CoAtNetResize.md) to move a trained network to another size.

### Stochastic depth

The option [`"StochasticDepth"`](pages/CoAtNet.md#stochasticdepth) leaves out parts of the
network at random during training. Wolfram has no layer for this either. The paclet applies a
`DropoutLayer` to a single number for each image, and multiplies the output of the block's branch
by it. The number is 0 when the branch is left out, and `1 / (1 - rate)` when it is kept. On a GPU,
this makes training about 9% slower.

## The timm variants

The variants whose names end in `-rw` copy the CoAtNet networks of the PyTorch library
[timm](https://github.com/huggingface/pytorch-image-models) layer for layer (its file
`maxxvit.py`), so that timm's ImageNet weights fit. They are the timm author's own designs, made
before referring to [Google's public code](https://github.com/google-research/maxvit).

You can build, train and resize them like the other variants. They differ from the paper's
variants as follows:

| | Paper's variants | `-rw` variants |
|---|---|---|
| Blocks in S3 of CoAtNet-0 | 5 | 7 |
| Stem | both convolutions have the same width, with GELU between them | the first has half the channels, with SiLU between them, and neither has biases |
| **MBConv blocks** | | |
| Activation | GELU | SiLU |
| Inner width | 4 times the output channels | 4 times the input channels |
| After the first batch norm | no activation | SiLU, except in Nano-rw |
| How the size halves | stride of the depthwise convolution | average pooling before the first convolution (Nano-rw, 0-rw), or stride of the depthwise convolution (1-rw, 2-rw) |
| Width of squeeze-and-excitation | a quarter of the input channels | a quarter of the inner width |
| Place of squeeze-and-excitation | before the last convolution | the same (Nano-rw, 2-rw), or directly after the depthwise convolution (0-rw, 1-rw) |
| Activation in squeeze-and-excitation | SiLU | SiLU (Nano-rw, 2-rw) or ReLU (0-rw, 1-rw) |
| Biases in convolutions | yes | no, except in the last convolution and the shortcut of Nano-rw |
| **Transformer blocks** | | |
| Width of attention | the output channels | the input channels, so the first block of a stage has half as many heads |
| Queries, keys and values | three 1 x 1 convolutions | one 1 x 1 convolution |
| Biases in the convolution of the shortcut | yes | only in Nano-rw and 2-rw |
| **Normalisation** | | |
| Epsilon | Wolfram's default | 0.00001 for batch norm, 0.000001 for layer norm |
| Colours of the input image | mean and standard deviation of ImageNet | 0.5 for both |

The tables of relative attention are the same in both designs. `CoAtNetConfig["CoAtNet-0-rw"]`
shows the settings of a variant.
