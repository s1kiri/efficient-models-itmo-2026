#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: native_probe MODEL.pte INPUT.f32 OUTPUT.f32\n";
    return 1;
  }
  constexpr int size = 256;
  std::vector<float> input(3 * size * size);
  std::ifstream input_file(argv[2], std::ios::binary);
  if (!input_file.read(reinterpret_cast<char*>(input.data()), input.size() * sizeof(float))) {
    std::cerr << "Cannot read a full NCHW RGB float32 input\n";
    return 1;
  }
  executorch::extension::Module module(argv[1]);
  auto input_tensor = executorch::extension::make_tensor_ptr({1, 3, size, size}, input.data());
  auto start = std::chrono::steady_clock::now();
  auto output = module.forward(*input_tensor);
  if (!output.ok()) {
    std::cerr << "ExecuTorch forward failed: " << static_cast<int>(output.error()) << '\n';
    return 1;
  }
  auto tensor = output.get()[0].toTensor();
  std::ofstream output_file(argv[3], std::ios::binary);
  output_file.write(static_cast<const char*>(tensor.const_data_ptr()), tensor.nbytes());
  std::cout << "forward_bytes=" << tensor.nbytes() << " cold_ms="
            << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() << '\n';
  return output_file ? 0 : 1;
}
