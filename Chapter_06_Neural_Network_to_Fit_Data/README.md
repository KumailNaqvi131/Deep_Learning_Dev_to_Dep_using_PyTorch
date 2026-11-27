# Chapter 6: Using a neural network to fit the data

This chapter replaces the hand-written linear model from Chapter 5 with `torch.nn`, first as `nn.Linear` and then as a small neural network.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | The artificial neuron, activation functions (tanh, ReLU, sigmoid, ...), why non-linearity matters | 6.1 | `01_neurons_and_activations.py` |
| 2 | `nn.Linear`, `__call__` vs `forward`, batch dimension, `nn.MSELoss`, `parameters()` | 6.2 | `02_nn_module_linear.py` |
| 3 | `nn.Sequential`, named submodules with `OrderedDict`, `named_parameters()`, training and comparing with the linear fit | 6.3 | `03_first_neural_network.py` |

## Run

```bash
cd Chapter_06_Neural_Network_to_Fit_Data
python 01_neurons_and_activations.py
python 02_nn_module_linear.py
python 03_first_neural_network.py
```

## Key takeaways
- A neuron is `activation(w·x + b)`. Without activations, stacked linear layers collapse into a single linear layer.
- `nn` modules take inputs with a leading batch dimension: `[B, features]`.
- Call `model(x)`, not `model.forward(x)`.
- `model.parameters()` hands every weight and bias to the optimizer.
- A network with 13 hidden units already fits a curve. It can also overfit, so watch the validation loss.
