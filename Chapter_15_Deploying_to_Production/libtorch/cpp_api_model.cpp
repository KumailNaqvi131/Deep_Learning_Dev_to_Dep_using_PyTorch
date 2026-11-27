// Book section 15.4.2: C++ from the start, with the PyTorch C++ API (the "frontend").
//
// The C++ API mirrors Python closely: torch::nn::Module, register_module, forward,
// torch::optim. Here: a tiny LunaBlock-style 3D convnet, trained for a few steps on
// random data, to show the syntax.
#include <torch/torch.h>

#include <iostream>

struct LunaBlockImpl : torch::nn::Module {
  LunaBlockImpl(int64_t in_channels, int64_t conv_channels)
      : conv1(torch::nn::Conv3dOptions(in_channels, conv_channels, 3).padding(1)),
        conv2(torch::nn::Conv3dOptions(conv_channels, conv_channels, 3).padding(1)) {
    register_module("conv1", conv1);
    register_module("conv2", conv2);
  }
  torch::Tensor forward(torch::Tensor x) {
    x = torch::relu(conv1(x));
    x = torch::relu(conv2(x));
    return torch::max_pool3d(x, 2, 2);
  }
  torch::nn::Conv3d conv1, conv2;
};
TORCH_MODULE(LunaBlock);   // creates the `LunaBlock` holder type (like a shared_ptr)

struct TinyLunaImpl : torch::nn::Module {
  TinyLunaImpl() : block1(1, 8), block2(8, 16), head(16 * 8 * 12 * 12, 2) {
    register_module("block1", block1);
    register_module("block2", block2);
    register_module("head", head);
  }
  torch::Tensor forward(torch::Tensor x) {
    x = block2(block1(x));
    return head(x.flatten(1));
  }
  LunaBlock block1, block2;
  torch::nn::Linear head;
};
TORCH_MODULE(TinyLuna);

int main() {
  torch::manual_seed(0);
  TinyLuna model;
  torch::optim::SGD optimizer(model->parameters(), torch::optim::SGDOptions(1e-3).momentum(0.9));

  auto inputs = torch::randn({8, 1, 32, 48, 48});
  auto labels = torch::randint(0, 2, {8});
  for (int step = 1; step <= 5; ++step) {
    optimizer.zero_grad();
    auto loss = torch::nn::functional::cross_entropy(model->forward(inputs), labels);
    loss.backward();
    optimizer.step();
    std::cout << "step " << step << " loss " << loss.item<float>() << "\n";
  }
  torch::save(model, "tiny_luna_cpp.pt");
  std::cout << "saved tiny_luna_cpp.pt\n";
  return 0;
}
