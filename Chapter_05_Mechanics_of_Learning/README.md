# Chapter 5: The mechanics of learning

How a model learns, step by step, on one small problem: converting readings from a thermometer in unknown units to Celsius with a linear model `t_c = w * t_u + b`.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | The data, the linear model, the mean-squared-error loss, broadcasting | 5.1-5.3 | `01_thermometer_linear_model.py` |
| 2 | Gradient descent by hand: finite differences, analytic gradient, training loop, learning rate, normalising inputs | 5.4 | `02_gradient_descent_by_hand.py` |
| 3 | Autograd: `requires_grad`, `backward()`, accumulating gradients, `zero_()` | 5.5.1 | `03_autograd.py` |
| 4 | Optimizers: `torch.optim.SGD` and `Adam`, `zero_grad()` and `step()` | 5.5.2 | `04_optimizers.py` |
| 5 | Train/validation split, overfitting, `torch.no_grad()`, `set_grad_enabled()` | 5.5.3-5.5.4 | `05_train_val_split_overfitting.py` |

## Run

```bash
cd Chapter_05_Mechanics_of_Learning
python 01_thermometer_linear_model.py
python 02_gradient_descent_by_hand.py
python 03_autograd.py
python 04_optimizers.py
python 05_train_val_split_overfitting.py
```

Plots are saved to `outputs/` when matplotlib is installed.

## Key takeaways
- Learning means changing parameters to make a loss smaller.
- The gradient points uphill, so we step against it, scaled by the learning rate. Too large a rate diverges and too small a rate crawls.
- Normalising inputs keeps the gradients of different parameters on similar scales.
- Gradients accumulate in `.grad`. Call `optimizer.zero_grad()` every iteration.
- Always watch a validation loss: when it rises while the training loss falls, the model is overfitting.
