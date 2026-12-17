"""PyTorch port of third_party/sac/sac/misc/mlp.py.

Original: ReLU hidden layers, Xavier(-uniform) weights, zero biases, and the
inputs (e.g. observation and action for Q) are concatenated along the last axis.
"""
import torch
import torch.nn as nn


def mlp(input_dim, layer_sizes, nonlinearity=nn.ReLU, output_nonlinearity=None):
    """Same contract as the original `mlp(inputs, layer_sizes, ...)`.

    `layer_sizes` includes the output layer, e.g. (256, 256, 1).
    """
    layers, in_dim = [], input_dim
    for i, out_dim in enumerate(layer_sizes):
        linear = nn.Linear(in_dim, out_dim)
        nn.init.xavier_uniform_(linear.weight)   # tf.contrib.layers.xavier_initializer
        nn.init.zeros_(linear.bias)              # tf.constant_initializer(0.)
        layers.append(linear)
        is_last = i == len(layer_sizes) - 1
        act = output_nonlinearity if is_last else nonlinearity
        if act is not None:
            layers.append(act())
        in_dim = out_dim
    return nn.Sequential(*layers)


class MLPFunction(nn.Module):
    """Port of `MLPFunction`: scalar-output MLP over the concatenated inputs."""

    def __init__(self, input_dim, hidden_layer_sizes=(100, 100)):
        super().__init__()
        self._net = mlp(input_dim, list(hidden_layer_sizes) + [1])

    def get_output_for(self, *inputs):
        return self._net(torch.cat(inputs, dim=-1)).squeeze(-1)  # N

    forward = get_output_for
