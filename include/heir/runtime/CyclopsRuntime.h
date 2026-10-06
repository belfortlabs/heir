#ifndef INCLUDE_HEIR_RUNTIME_CYCLOPSRUNTIME_H_
#define INCLUDE_HEIR_RUNTIME_CYCLOPSRUNTIME_H_

#include <algorithm>
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/string.hpp>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <istream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/EvkMap.h"
#include "core/EvkRequest.h"
#include "core/GaloisKeyExecution.h"
#include "core/GaloisKeyPlan.h"
#include "serialize/Transfer.h"

// Serialization and debugging helpers shared by the generated Cyclops client
// and server. Everything is generic over the runtime's word type: the
// generated code fixes it (`using word = std::uint32_t;` or
// `std::uint64_t;`), and these helpers deduce it from the Parameter they are
// handed.
namespace heir::cyclops {
template <typename Word>
using Parameter = ::cyclops::Parameter<Word>;
template <typename Word>
using Ciphertext = ::cyclops::Ciphertext<Word>;
template <typename Word>
using Plaintext = ::cyclops::Plaintext<Word>;
template <typename Word>
using EvaluationKeys = ::cyclops::EvkMap<Word>;
using EvaluationKeyRequest = ::cyclops::EvkRequest;

inline void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename T, typename Fn>
void forEachLeaf(T&& value, Fn&& fn) {
  using V = std::remove_cvref_t<T>;
  if constexpr (requires {
                  value.begin();
                  value.end();
                }) {
    for (auto&& element : value) forEachLeaf(element, fn);
  } else if constexpr (requires { std::tuple_size<V>::value; }) {
    std::apply([&](auto&&... fields) { (forEachLeaf(fields, fn), ...); },
               value);
  } else {
    fn(value);
  }
}

// Calls fn(index, leaf) for each leaf of each element of a tuple of outputs,
// with the element's index: the index to pass to the generated
// OutputParameter, which says which parameter serializes that output.
template <typename Tuple, typename Fn>
void forEachOutputLeaf(Tuple&& outputs, Fn&& fn) {
  constexpr std::size_t size = std::tuple_size_v<std::remove_cvref_t<Tuple>>;
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (forEachLeaf(std::get<I>(outputs), [&](auto&& leaf) { fn(I, leaf); }), ...);
  }(std::make_index_sequence<size>{});
}

template <typename Word, typename T>
void writeLeaf(cereal::PortableBinaryOutputArchive& ar,
               const Parameter<Word>& parameter, const T& value) {
  if constexpr (std::is_same_v<T, Ciphertext<Word>>) {
    ar(::cyclops::SendCiphertextCereal(parameter, value));
  } else if constexpr (std::is_same_v<T, Plaintext<Word>>) {
    ar(::cyclops::SendPlaintextCereal(parameter, value,
                                      parameter.NPToLevel(value.GetNP())));
  } else {
    static_assert(std::is_arithmetic_v<T>, "unsupported input/output leaf");
    ar(value);
  }
}

template <typename Word, typename T>
void readLeaf(cereal::PortableBinaryInputArchive& ar,
              const Parameter<Word>& parameter, T& value) {
  if constexpr (std::is_same_v<T, Ciphertext<Word>>) {
    std::string bytes;
    ar(bytes);
    auto received = ::cyclops::ReceiveCiphertextCereal(parameter, bytes);
    require(!received.boosted_deflation, "unsupported ciphertext encoding");
    value = std::move(received.ct);
  } else if constexpr (std::is_same_v<T, Plaintext<Word>>) {
    std::string bytes;
    ar(bytes);
    auto received = ::cyclops::ReceivePlaintextCereal(parameter, bytes);
    value = std::move(received.value);
  } else {
    static_assert(std::is_arithmetic_v<T>, "unsupported input/output leaf");
    ar(value);
  }
}

template <typename Word, typename Aggregate>
void writeValues(const Parameter<Word>& parameter, const Aggregate& values,
                 std::ostream& out) {
  cereal::PortableBinaryOutputArchive ar(out);
  forEachLeaf(values,
              [&](const auto& value) { writeLeaf(ar, parameter, value); });
}

template <typename Aggregate, typename Word>
Aggregate readValues(const Parameter<Word>& parameter, std::istream& in) {
  cereal::PortableBinaryInputArchive ar(in);
  Aggregate result{};
  forEachLeaf(result, [&](auto& value) { readLeaf(ar, parameter, value); });
  return result;
}

// Like writeValues and readValues for EncryptedOutputs, with the parameter of
// each output from `parameterFor(index)`, e.g.
// [&](std::size_t k) -> auto& { return OutputParameter(context, k); }:
// an output may be returned in a smaller ring than the inputs.
template <typename Outputs, typename ParameterFor>
void writeOutputs(ParameterFor&& parameterFor, const Outputs& outputs,
                  std::ostream& out) {
  cereal::PortableBinaryOutputArchive ar(out);
  forEachOutputLeaf(outputs, [&](std::size_t index, const auto& value) {
    writeLeaf(ar, parameterFor(index), value);
  });
}

template <typename Outputs, typename ParameterFor>
Outputs readOutputs(ParameterFor&& parameterFor, std::istream& in) {
  cereal::PortableBinaryInputArchive ar(in);
  Outputs result{};
  forEachOutputLeaf(result, [&](std::size_t index, auto& value) {
    readLeaf(ar, parameterFor(index), value);
  });
  return result;
}

template <typename Word>
void writeKeys(const Parameter<Word>& parameter,
               const EvaluationKeys<Word>& keys, std::ostream& out) {
  cereal::PortableBinaryOutputArchive ar(out);
  ar(static_cast<std::uint32_t>(keys.size()));
  for (const auto& [index, key] : keys) {
    bool sparse = index.idx == EvaluationKeys<Word>::kSparseToDenseKeyIndex;
    ar(sparse ? ::cyclops::SendSparseToDenseKeyCereal(parameter, key)
              : ::cyclops::SendEvaluationKeyCereal(parameter, key, index.idx));
  }
}
template <typename Word>
EvaluationKeys<Word> readKeys(const Parameter<Word>& parameter,
                              std::istream& in) {
  cereal::PortableBinaryInputArchive ar(in);
  std::uint32_t count;
  ar(count);
  EvaluationKeys<Word> result;
  for (std::uint32_t i = 0; i < count; ++i) {
    // Decode one key at a time: Cyclops' aggregate API otherwise retains
    // serialized bytes for the entire evaluation-key map.
    std::vector<std::string> bytes(1);
    ar(bytes.front());
    auto key = ::cyclops::ReceiveEvkMapCereal<Word>(parameter, bytes);
    for (auto& [index, value] : key)
      result.insert_or_assign(index, std::move(value));
  }
  return result;
}

// A ring ckks.ring_switch moves results to: its degree and the secret of the
// parameter file's ring_chain profile for that degree. A hammingWeight of 0
// stands for Parameter::LowerRing's default dense secret.
struct OutputRing {
  int logDegree = 0;
  int hammingWeight = 0;
  double maxLogPq = 0.0;

  std::optional<::cyclops::SecretProfile> secret() const {
    if (hammingWeight == 0) return std::nullopt;
    return ::cyclops::SecretProfile{hammingWeight, maxLogPq};
  }
};

// Everything Parameter::LowerRing reads from `upper` for level 0, and the
// output ring.
template <typename Word>
using OutputRingKey =
    std::tuple<int, int, double, int, double, std::pair<int, int>,
               std::vector<Word>, std::vector<Word>, std::vector<Word>,
               std::pair<int, int>, int, bool, int>;

template <typename Word>
OutputRingKey<Word> outputRingKey(const Parameter<Word>& upper,
                                  const OutputRing& ring) {
  return {ring.logDegree,
          upper.log_degree_,
          upper.base_scale_,
          ring.hammingWeight,
          ring.maxLogPq,
          upper.level_config_.front(),
          upper.main_primes_,
          upper.aux_primes_,
          upper.ter_primes_,
          upper.additional_base_,
          upper.alpha_,
          upper.IsLevelSpecificKS(),
          upper.GetMaxKeySwitchAux()};
}

// The parameter of the output ring `ring` below `upper`, built
// once per parameter set and degree and never destroyed, so contexts may
// reference it. Serialize an output in that ring with this parameter.
template <typename Word>
const Parameter<Word>& outputRingParameter(const Parameter<Word>& upper,
                                           const OutputRing& ring) {
  static auto* mutex = new std::mutex;
  static auto* rings =
      new std::map<OutputRingKey<Word>, std::unique_ptr<Parameter<Word>>>;
  std::lock_guard lock(*mutex);
  auto key = outputRingKey(upper, ring);
  auto it = rings->find(key);
  if (it == rings->end())
    it =
        rings
            ->emplace(std::move(key),
                      // The ring ckks.ring_switch moves results to: level 0 of
                      // `upper` in the smaller degree, with that ring's secret.
                      std::make_unique<Parameter<Word>>(upper.LowerRing(
                          ring.logDegree, /*max_level=*/0, ring.secret())))
            .first;
  return *it->second;
}

// The context of that output ring. `ContextT` is the context class to build
// (Context<word> on the server, ClientContext<word> on the client). The
// contexts are never destroyed: a device context must not outlive the runtime
// that static destruction may already have torn down. The cache is not keyed
// by device: like the rest of the generated code, it assumes one GPU per
// process.
template <typename ContextT, typename Word>
const std::shared_ptr<ContextT>& outputRingContext(const Parameter<Word>& upper,
                                                   const OutputRing& ring) {
  static auto* mutex = new std::mutex;
  static auto* rings =
      new std::map<OutputRingKey<Word>, std::shared_ptr<ContextT>>;
  const Parameter<Word>& parameter = outputRingParameter(upper, ring);
  std::lock_guard lock(*mutex);
  auto key = outputRingKey(upper, ring);
  auto it = rings->find(key);
  if (it == rings->end())
    it = rings->emplace(std::move(key), ContextT::Create(parameter)).first;
  return it->second;
}

// The encoder of that output ring.
template <typename ContextT, typename UpperContext>
decltype(auto) outputRingEncoder(const UpperContext* upper,
                                 const OutputRing& ring) {
  return (outputRingContext<ContextT>(upper->param_, ring)->encoder_);
}

// A client of the output ring `ring` below `upperParameter`, with the secret
// `upper` derives for that ring from its seed. `options` are the
// UserInterface arguments between the context and the seed. Nothing keeps the
// client: callers use it for one key generation or decryption, so Cyclops
// wipes the derived secret when it goes away, as it does the KeyPair's own.
template <typename ContextT, typename UserInterfaceT, typename Word,
          typename... Options>
std::unique_ptr<UserInterfaceT> outputRingClient(
    const Parameter<Word>& upperParameter, const UserInterfaceT& upper,
    const OutputRing& ring, Options... options) {
  return std::make_unique<UserInterfaceT>(
      outputRingContext<ContextT>(upperParameter, ring), options...,
      upper.GetSecretSeed());
}

// Moves `input`, at level 0, to the output ring `ring` with
// one key switch: coset 0 of SplitToLowerRing, whose slot j averages the
// input's slots j + k * 2^(ring.logDegree - 1).
template <typename ContextT, typename Word>
void ringSwitch(const ContextT& upper, Ciphertext<Word>& result,
                const Ciphertext<Word>& input, const EvaluationKeys<Word>& keys,
                const OutputRing& ring) {
  const auto& lower = outputRingContext<ContextT>(upper.param_, ring);
  int ratio = 1 << (upper.param_.log_degree_ - ring.logDegree);
  std::vector<Ciphertext<Word>> otherCosets(ratio - 1);
  std::vector<Ciphertext<Word>*> cosets{&result};
  for (auto& coset : otherCosets) cosets.push_back(&coset);
  const Ciphertext<Word>* packed[] = {&input};
  upper.SplitToLowerRing(std::span<Ciphertext<Word>* const>(cosets), *lower,
                         std::span<const Ciphertext<Word>* const>(packed),
                         keys);
}

// Hierarchical Galois keys: instead of every rotation key, the client uploads a
// few seed keys per key-switching layout, and the server derives the rotation
// keys from them. Both sides plan from the same EvaluationKeyRequest, so the
// plans are never sent.

// A request with every key except the rotation keys, for a KeyGen whose
// rotation keys the server derives.
// (num_main, num_ter, num_aux) of a key-switching layout.
using KeySwitchShape = std::tuple<int, int, int>;

// The rotation keys of a request, each with the key-switching layout
// UserInterface::PrepareRotationKey would build it at: a request whose level
// resolves to the default key gets that rotation's default key, as wide as its
// widest such request, and every other request its level's exact key.
// PrepareRotationKey also drops an exact key a default or wider key serves as
// well; the derivation keeps it, so the evaluator may find a better fit.
template <typename Word>
std::vector<std::pair<::cyclops::EvkRequestKey, KeySwitchShape>>
rotationKeyShapes(const Parameter<Word>& parameter,
                  const EvaluationKeyRequest& request) {
  const ::cyclops::SecretId secret = parameter.NativeSecretId();
  std::map<int, int> defaultMain;
  std::vector<std::pair<::cyclops::EvkRequestKey, ::cyclops::KeySwitchConfig>>
      resolved;
  for (const auto& [key, count] : request.AllRequests()) {
    if (key.rot_idx == 0) continue;
    require(key.rot_idx > 0, "rotationKeyShapes: negative rotation index");
    const auto config = parameter.ResolveKeySwitchConfig(
        key.level, key.key_mode, /*is_relin=*/false, secret);
    require(key.required_num_aux < 0 || config.num_aux == key.required_num_aux,
            "rotationKeyShapes: planned key aux count does not match request "
            "constraint");
    if (config.use_default) {
      auto [it, inserted] =
          defaultMain.try_emplace(key.rot_idx, config.num_main);
      if (!inserted) it->second = std::max(it->second, config.num_main);
    }
    resolved.push_back({key, config});
  }
  std::vector<std::pair<::cyclops::EvkRequestKey, KeySwitchShape>> shapes;
  for (const auto& [key, config] : resolved) {
    const auto used = config.use_default
                          ? parameter.DefaultKeySwitchConfigForMain(
                                defaultMain.at(key.rot_idx), secret)
                          : config;
    shapes.push_back({key, {used.num_main, used.num_ter, used.num_aux}});
  }
  return shapes;
}

template <typename Word>
std::map<KeySwitchShape, std::vector<int>> galoisKeyGroups(
    const Parameter<Word>& parameter, const EvaluationKeyRequest& request) {
  std::map<KeySwitchShape, std::vector<int>> groups;
  for (const auto& [key, shape] : rotationKeyShapes(parameter, request))
    groups[shape].push_back(key.rot_idx);
  for (auto& [shape, rotations] : groups) {
    std::sort(rotations.begin(), rotations.end());
    rotations.erase(std::unique(rotations.begin(), rotations.end()),
                    rotations.end());
  }
  return groups;
}

// Plans in the parameter's ring only: a Parameter alone has no 2N profile.
template <typename Word>
::cyclops::GaloisKeyPlan<Word> planGaloisKeys(
    const Parameter<Word>& parameter, const KeySwitchShape& shape,
    const std::vector<int>& rotations) {
  const auto [numMain, numTer, numAux] = shape;
  return ::cyclops::PlanGaloisKeys<Word>(
      parameter,
      ::cyclops::KeySwitchLayout<Word>(
          parameter, ::cyclops::NPInfo(numMain, numTer, numAux)),
      rotations);
}

// The layouts whose Galois plan uploads fewer bytes than their rotation keys
// as seeds, with their plans. The other layouts' rotation keys stay in KeyGen.
// Client and server decide alike, from the same request and parameter.
template <typename Word>
std::map<KeySwitchShape, ::cyclops::GaloisKeyPlan<Word>> galoisKeyPlans(
    const Parameter<Word>& parameter, const EvaluationKeyRequest& request) {
  std::map<KeySwitchShape, ::cyclops::GaloisKeyPlan<Word>> plans;
  for (const auto& [shape, rotations] : galoisKeyGroups(parameter, request)) {
    auto plan = planGaloisKeys(parameter, shape, rotations);
    const auto& hot = plan.hot.layout;
    const std::size_t direct = rotations.size() * hot.NumDigits() *
                               (hot.Basis().PolynomialSize() * sizeof(Word) +
                                ::cyclops::prng::Seed::kBytes);
    if (plan.cost.upload_bytes < direct) plans.emplace(shape, std::move(plan));
  }
  return plans;
}

// A request without the rotation keys the Galois key upload carries: KeyGen
// generates the rest, including the rotation keys of layouts whose Galois plan
// would upload more than they do.
template <typename Word>
EvaluationKeyRequest withoutRotationKeys(const EvaluationKeyRequest& request,
                                         const Parameter<Word>& parameter) {
  const auto plans = galoisKeyPlans(parameter, request);
  EvaluationKeyRequest result;
  for (const auto& [key, shape] : rotationKeyShapes(parameter, request))
    if (!plans.count(shape))
      result.AddRequest(key.rot_idx, key.level, key.key_mode,
                        key.required_num_aux);
  for (const auto& [key, count] : request.ConjugationRequests())
    for (int i = 0; i < count; ++i)
      result.RequestConjugationKey(key.level, key.key_mode,
                                   key.required_num_aux);
  for (const auto& [key, count] : request.MultiplicationRequests())
    for (int i = 0; i < count; ++i)
      result.RequestMultiplicationKey(key.level, key.key_mode,
                                      key.required_num_aux);
  for (const auto& [key, count] : request.RotatedMultiplicationRequests())
    for (int i = 0; i < count; ++i)
      result.RequestRotatedMultiplicationKey(
          key.rot_idx, key.level, key.key_mode, key.required_num_aux);
  return result;
}

// Client: one Galois key upload per layout galoisKeyPlans keeps.
// `client` is the UserInterface of the KeyPair from KeyGen(..., false).
template <typename UserInterface, typename Word>
void writeGaloisKeys(const UserInterface& client,
                     const Parameter<Word>& parameter,
                     const EvaluationKeyRequest& request, std::ostream& out) {
  cereal::PortableBinaryOutputArchive ar(out);
  const auto plans = galoisKeyPlans(parameter, request);
  ar(static_cast<std::uint32_t>(plans.size()));
  for (const auto& [shape, plan] : plans)
    ar(::cyclops::SendGaloisKeyUpload<Word>(
        ::cyclops::WireSerializer::kCereal,
        client.GenerateGaloisKeyUpload(plan)));
}

// Server: derive the request's rotation keys from the client's uploads into
// `keys`, where the evaluator looks them up. Each upload is checked against
// the server's own plan before any key is derived from it.
template <typename Word>
void readGaloisKeys(const Parameter<Word>& parameter,
                    const EvaluationKeyRequest& request, std::istream& in,
                    EvaluationKeys<Word>& keys) {
  cereal::PortableBinaryInputArchive ar(in);
  const auto plans = galoisKeyPlans(parameter, request);
  std::uint32_t count;
  ar(count);
  require(count == plans.size(),
          "readGaloisKeys: the upload does not match the planned layouts");
  for (const auto& [shape, plan] : plans) {
    std::string bytes;
    ar(bytes);
    auto cold = ::cyclops::DeriveGaloisColdStorage(
        plan, ::cyclops::ReceiveGaloisKeyUpload(plan, bytes));
    ::cyclops::DeriveGaloisHotKeys(plan, std::move(cold), parameter, keys);
  }
}

// Encrypted intermediate values for debugging. The evaluator passes them to
// the callback for client-side decryption; it does not need the secret key.
// Ciphertext pointers are valid only for the duration of the callback.
template <typename Word>
struct Checkpoint {
  const char* name;
  const char* metadata;
  std::vector<const Ciphertext<Word>*> ciphertexts;
};
template <typename Word>
using DebugSink = std::function<void(const Checkpoint<Word>&)>;

template <typename Word, typename T>
void emitCheckpoint(const DebugSink<Word>* sink, const T& value,
                    const char* name, const char* metadata) {
  if (!sink || !*sink) return;
  Checkpoint<Word> checkpoint{name, metadata, {}};
  forEachLeaf(value,
              [&](const auto& ct) { checkpoint.ciphertexts.push_back(&ct); });
  (*sink)(checkpoint);
}
template <typename Word>
void emitCheckpoint(const DebugSink<Word>* sink, const Ciphertext<Word>* values,
                    std::size_t count, const char* name, const char* metadata) {
  emitCheckpoint(sink, std::span(values, count), name, metadata);
}
}  // namespace heir::cyclops
#endif  // INCLUDE_HEIR_RUNTIME_CYCLOPSRUNTIME_H_
