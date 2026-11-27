// Book section 15.4.1: running a JITed (traced) model from C++.
//
// Loads the TorchScript file written by 05_tracing.py / 07_export_for_cpp.py, reads a
// raw float32 input written by 07_export_for_cpp.py, runs the model and prints a summary.
// No Python needed at run time.
#include <torch/script.h>

#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: run_traced_model model.pt [input.raw]\n";
    return 1;
  }
  torch::NoGradGuard no_grad;                       // like `with torch.no_grad():`
  torch::jit::script::Module module = torch::jit::load(argv[1]);
  module.eval();

  // Input: 1 x 7 x 160 x 160 floats (a CT slice with 3 context slices on each side)
  torch::Tensor input = torch::randn({1, 7, 160, 160});
  if (argc >= 3) {
    std::ifstream f(argv[2], std::ios::binary);
    std::vector<float> data(1 * 7 * 160 * 160);
    f.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float));
    input = torch::from_blob(data.data(), {1, 7, 160, 160}).clone();
  }

  std::vector<torch::jit::IValue> inputs{input};
  torch::Tensor output = module.forward(inputs).toTensor();

  std::cout << "output shape: " << output.sizes() << "\n";
  std::cout << "pixels with nodule probability > 0.5: "
            << (output > 0.5).sum().item<int64_t>() << "\n";
  return 0;
}
