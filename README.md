# Neural Network Backpropagation Verification

This is the supporting code to my LinkedIn post on the backpropagation hand calculations and patterns in neural networks. These patterns can be demonstrated by a network that simply takes 2 as the input, is 3 layers with ReLU applied at the hidden and output layers and 1 as the target value.

This code is standalone and will show the effect of backpropagation on the loss function and model weights which are printed before and after. In addition the backpropagation gradients are also shown.

This will enable you to cross reference the calculations from the presentation and establish how to implement a very basic neural network in PyTorch.

## Requirements

```bash
pip install -r requirements.txt 
```

## Usage

```bash
python backprop_by_hand.py
```

## LinkedIn Post
[Backpropagation Patterns from First Principles](https://www.linkedin.com/posts/savvas-shiangoli-26bb6330_backpropagation-patterns-from-first-principle-activity-7369277315865911296-cLlL?utm_source=share&utm_medium=member_desktop&rcm=ACoAAAaT_7MBiYyoKYgXAv904OdE6pi0SK2Gxes)