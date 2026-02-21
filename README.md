# Neural Style Transfer with VGG-19

A simple style transfer project using a pretrained VGG-19 network in PyTorch. Given a content image and a style image, the model optimizes a target image to combine the content of one with the artistic style of the other.

## Approach

Two approaches are implemented:

- **Single-output** (`vgg19_conv3.ipynb`) — Uses the first 2 conv blocks. Style is extracted from one feature map at the end.
- **Multi-output** (`vgg19_full.ipynb`) — Uses the full VGG-19. Style is extracted from 5 feature maps (conv1-5), capturing style at multiple scales for richer results.

Both use Gram matrices for style representation, MSE loss, and Adam optimizer to directly optimize pixel values of the target image.

## Results

### Input

| Content | Style |
|:---:|:---:|
| ![content](images/tyler.jpg) | ![style](images/style.jpg) |

### Output

| Single-output (conv3_1) | Multi-output (conv1-5) |
|:---:|:---:|
| ![single](output/vgg19conv_1.png) | ![full](output/vgg19full.png) |

## Setup

- Python 3, PyTorch, torchvision
- GPU recommended (trained on Google Colab T4)
