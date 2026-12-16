// The CPU client of the bootstrap target level end-to-end test. It generates
// the keys, including those of the two lower bootstrap profiles, encrypts two
// inputs, waits for the server's results, decrypts them, and compares them
// with the inputs. See README.md.

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>

#include "exchange.h"
#include "two_levels_client.h"

namespace api = heir::generated::two_levels::client;
using namespace heir::examples::max_pool;

namespace {

// A bootstrap of values in [-1, 1] on the 35-bit scale of param_35.json keeps
// them to well within this error.
constexpr double kTolerance = 1e-3;

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <exchange directory>\n";
    return 2;
  }
  std::filesystem::path directory = argv[1];

  auto context = api::Setup();
  auto keys = api::KeyGen(context);
  std::stringstream keyWire;
  heir::cyclops::writeKeys(context->param_, keys.storage->GetEvkMap(), keyWire);
  writeFileAtomically(directory / "keys.bin", keyWire.str());

  std::mt19937 gen(20261215);
  std::uniform_real_distribution<float> value(-1.0f, 1.0f);
  auto inputs = std::make_unique<api::CleartextInputs>();
  for (float& v : std::get<0>(*inputs)) v = value(gen);
  for (float& v : std::get<1>(*inputs)) v = value(gen);
  for (float& v : std::get<2>(*inputs)) v = value(gen);
  auto encrypted = api::Encrypt(*context, keys.secret_key, *inputs);
  std::stringstream inputWire;
  heir::cyclops::writeValues(context->param_, encrypted, inputWire);
  writeFileAtomically(directory / "inputs.bin", inputWire.str());
  std::cout << "client: wrote the keys and the encrypted inputs\n";

  std::stringstream outputWire(waitForFile(directory / "outputs.bin"));
  auto outputs = heir::cyclops::readValues<api::EncryptedOutputs>(
      context->param_, outputWire);
  auto result = std::make_unique<api::Outputs>(
      api::Decrypt(*context, keys.secret_key, outputs));

  // A value that is not finite fails the comparison: std::max would skip a
  // NaN.
  auto worst = [](const auto& got, const auto& expected) {
    double error = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      double difference = std::abs(double(got[i]) - double(expected[i]));
      if (!std::isfinite(difference))
        return std::numeric_limits<double>::infinity();
      error = std::max(error, difference);
    }
    return error;
  };
  double errors[3] = {worst(std::get<0>(*result), std::get<0>(*inputs)),
                      worst(std::get<1>(*result), std::get<1>(*inputs)),
                      worst(std::get<2>(*result), std::get<2>(*inputs))};
  std::cout << "client: worst error " << errors[0] << " after the bootstrap "
            << "to level 4, " << errors[1]
            << " after the bootstrap to level 9, " << errors[2]
            << " after the bootstrap to level 14 (tolerance " << kTolerance
            << ")\n";
  if (!(errors[0] <= kTolerance && errors[1] <= kTolerance &&
        errors[2] <= kTolerance)) {
    std::cerr << "client: a bootstrap result is wrong\n";
    return 1;
  }
  std::cout << "bootstrap target level end-to-end test passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "client: " << error.what() << "\n";
  return 1;
}
