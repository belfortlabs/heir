// The GPU server of the bootstrap target level end-to-end test. It prepares
// the context, waits for the client's keys and encrypted inputs, runs the two
// bootstraps, checks the levels they land at and writes the encrypted results.
// It holds no secret key. See README.md.

#include <cuda_runtime.h>

#include <exception>
#include <filesystem>
#include <iostream>
#include <sstream>

#include "exchange.h"
#include "two_levels_server.h"

namespace api = heir::generated::two_levels::server;
using namespace heir::examples::max_pool;

int main(int argc, char** argv) try {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <exchange directory>\n";
    return 2;
  }
  std::filesystem::path directory = argv[1];

  auto context = api::Setup();
  auto prepared = api::Preprocess(*context, directory.string());

  std::stringstream keyWire(waitForFile(directory / "keys.bin"));
  auto keys = heir::cyclops::readKeys(context->param_, keyWire);
  std::stringstream inputWire(waitForFile(directory / "inputs.bin"));
  auto inputs = heir::cyclops::readValues<api::EncryptedInputs>(context->param_,
                                                                inputWire);

  auto outputs = api::Evaluate(*context, &keys, prepared, inputs, nullptr);
  cudaDeviceSynchronize();

  // The model returns the bootstraps' results as they are, so their levels
  // are the levels the bootstraps landed at.
  int levels[3] = {context->param_.NPToLevel(std::get<0>(outputs).GetNP()),
                   context->param_.NPToLevel(std::get<1>(outputs).GetNP()),
                   context->param_.NPToLevel(std::get<2>(outputs).GetNP())};
  std::cout << "server: the bootstraps landed at levels " << levels[0] << ", "
            << levels[1] << " and " << levels[2] << "\n";
  if (levels[0] != 4 || levels[1] != 9 || levels[2] != 14) {
    std::cerr << "server: expected levels 4, 9 and 14\n";
    return 1;
  }

  std::stringstream outputWire;
  heir::cyclops::writeValues(context->param_, outputs, outputWire);
  writeFileAtomically(directory / "outputs.bin", outputWire.str());
  std::cout << "server: wrote the encrypted results\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "server: " << error.what() << "\n";
  return 1;
}
