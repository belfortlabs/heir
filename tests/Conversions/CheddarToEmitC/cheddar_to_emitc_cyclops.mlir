// RUN: heir-opt --cheddar-bufferize --fold-memref-alias-ops --canonicalize --drop-equivalent-buffer-results "--buffer-results-to-out-params=hoist-static-allocs=true modify-public-functions=true add-result-attr=true" --canonicalize --convert-to-emitc=filter-dialects=cheddar,arith,scf --cheddar-emitc-boundary --reconcile-unrealized-casts %s | FileCheck %s

!ciphertext = !cheddar.ciphertext
!context = !cheddar.context
!evk_map = !cheddar.evk_map

module attributes {cheddar.runtime = "cyclops"} {
  // CHECK: func.func @keygen
  // CHECK: emitc.verbatim "{} = std::make_unique<UserInterface<word>>({}, true);"
  func.func @keygen(%ctx: tensor<!cheddar.client_context>) -> tensor<!cheddar.user_interface> {
    %dest = tensor.empty() : tensor<!cheddar.user_interface>
    %ui = cheddar.create_user_interface %ctx, %dest : (tensor<!cheddar.client_context>, tensor<!cheddar.user_interface>) -> tensor<!cheddar.user_interface>
    return %ui : tensor<!cheddar.user_interface>
  }

  // CHECK: func.func @keygen_from_seed
  // CHECK-SAME: !emitc.opaque<"const std::optional<::cyclops::prng::Seed>&">
  // CHECK: emitc.verbatim "{} = std::make_unique<UserInterface<word>>({}, true, ::cyclops::prng::Backend::kShake128, true, {});"
  func.func @keygen_from_seed(%ctx: tensor<!cheddar.client_context>, %seed: !cheddar.secret_seed) -> tensor<!cheddar.user_interface> {
    %dest = tensor.empty() : tensor<!cheddar.user_interface>
    %ui = cheddar.create_user_interface %ctx, %seed, %dest : (tensor<!cheddar.client_context>, !cheddar.secret_seed, tensor<!cheddar.user_interface>) -> tensor<!cheddar.user_interface>
    return %ui : tensor<!cheddar.user_interface>
  }

  // CHECK: func.func @hrot
  // CHECK: emitc.verbatim "{}->HRot({}, {}, {}.GetRotationKey(5, {}->NativeSecretId(), {}->param_, 4, KeyMode::kInherit), 5);"
  func.func @hrot(%ctx: !context, %evk: !evk_map, %ct: tensor<!ciphertext>) -> tensor<!ciphertext> {
    %dest = tensor.empty() : tensor<!ciphertext>
    %result = cheddar.hrot %ctx, %evk, %ct, %dest {level = 4 : i64, static_distance = 5 : i64} : (!context, !evk_map, tensor<!ciphertext>, tensor<!ciphertext>) -> tensor<!ciphertext>
    return %result : tensor<!ciphertext>
  }

  // A relinearization keyed by the map looks its key up for the op's level:
  // the default key when the ring holds one, the level-specific key otherwise.
  // CHECK: func.func @relinearize
  // CHECK: emitc.verbatim "{}->Relinearize({}, {}, {}.GetMultiplicationKey({}->NativeSecretId(), {}->param_, 3, KeyMode::kDefault));"
  // CHECK: emitc.verbatim "{}->RelinearizeRescale({}, {}, {}.GetMultiplicationKey({}->NativeSecretId(), {}->param_, 3, KeyMode::kDefault));"
  func.func @relinearize(%ctx: !context, %evk: !evk_map, %ct: tensor<!ciphertext>) -> tensor<!ciphertext> {
    %dest = tensor.empty() : tensor<!ciphertext>
    %relin = cheddar.relinearize %ctx, %ct, %evk, %dest {level = 3 : i64} : (!context, tensor<!ciphertext>, !evk_map, tensor<!ciphertext>) -> tensor<!ciphertext>
    %dest2 = tensor.empty() : tensor<!ciphertext>
    %result = cheddar.relinearize_rescale %ctx, %relin, %evk, %dest2 {level = 3 : i64} : (!context, tensor<!ciphertext>, !evk_map, tensor<!ciphertext>) -> tensor<!ciphertext>
    return %result : tensor<!ciphertext>
  }

  // CHECK: func.func @hmult
  // CHECK: emitc.verbatim "{}->HMult({}, {}, {}, {}.GetMultiplicationKey({}->NativeSecretId(), {}->param_, 2, KeyMode::kDefault), true);"
  func.func @hmult(%ctx: !context, %evk: !evk_map, %a: tensor<!ciphertext>, %b: tensor<!ciphertext>) -> tensor<!ciphertext> {
    %dest = tensor.empty() : tensor<!ciphertext>
    %result = cheddar.hmult %ctx, %a, %b, %evk, %dest {level = 2 : i64, rescale = true} : (!context, tensor<!ciphertext>, tensor<!ciphertext>, !evk_map, tensor<!ciphertext>) -> tensor<!ciphertext>
    return %result : tensor<!ciphertext>
  }

  // CHECK: func.func @hconj_add
  // CHECK: emitc.verbatim "{}->HConjAdd({}, {}, {}, {}.GetConjugationKey({}->NativeSecretId()));"
  func.func @hconj_add(%ctx: !context, %evk: !evk_map, %lhs: tensor<!ciphertext>, %rhs: tensor<!ciphertext>) -> tensor<!ciphertext> {
    %dest = tensor.empty() : tensor<!ciphertext>
    %result = cheddar.hconj_add %ctx, %evk, %lhs, %rhs, %dest : (!context, !evk_map, tensor<!ciphertext>, tensor<!ciphertext>, tensor<!ciphertext>) -> tensor<!ciphertext>
    return %result : tensor<!ciphertext>
  }

  // The preparation constructs and compiles one Cyclops MaxPool on the boot
  // context, at the canonical scale of the input level. The assert fails fast
  // if Cyclops disagrees with HEIR's level model.
  // CHECK: func.func @prepare_max_pool
  // CHECK-SAME: !emitc.opaque<"std::shared_ptr<MaxPool<word>>&">
  // CHECK: emitc.verbatim "ConstContextPtr<word> _mp_cp(ConstContextPtr<word>(), {});"
  // CHECK: emitc.verbatim "std::shared_ptr<BootContext<word>> _mp_bc(std::shared_ptr<BootContext<word>>(), {});"
  // CHECK: emitc.verbatim "_mp_cfg.total_slots = 8192;"
  // CHECK: emitc.verbatim "_mp_cfg.input_length = 4736;"
  // CHECK: emitc.verbatim "_mp_cfg.window_size = 2;"
  // CHECK: emitc.verbatim "_mp_cfg.stride = 2;"
  // CHECK: emitc.verbatim "_mp_cfg.dilation = 1;"
  // CHECK: emitc.verbatim "_mp_cfg.value_bound = 0.5;"
  // CHECK: emitc.verbatim "_mp_cfg.pad_value = -0.5;"
  // CHECK: emitc.verbatim "_mp_cfg.compact_output = true;"
  // CHECK: emitc.verbatim "_mp_cfg.ceil_mode = false;"
  // CHECK: emitc.verbatim "_mp_cfg.output_level = 5;"
  // CHECK: emitc.verbatim "{} = std::make_shared<MaxPool<word>>(_mp_cfg, 9, {}->param_.GetScale(9));"
  // CHECK: emitc.verbatim "{}->Compile(_mp_cp, _mp_bc);"
  // CHECK: emitc.verbatim "AssertTrue({}->GetOutputLevel() == 5,
  func.func @prepare_max_pool(%ctx: !cheddar.boot_context) -> tensor<!cheddar.max_pool> {
    %dest = tensor.empty() : tensor<!cheddar.max_pool>
    %pool = cheddar.prepare_max_pool %ctx, %dest {num_slots = 8192 : i64, input_length = 4736 : i64, window_size = 2 : i64, stride = 2 : i64, dilation = 1 : i64, ceil_mode = false, level = 9 : i64, levelConsumption = 4 : i64, value_bound = 0.5 : f64} : (!cheddar.boot_context, tensor<!cheddar.max_pool>) -> tensor<!cheddar.max_pool>
    return %pool : tensor<!cheddar.max_pool>
  }

  // The application only evaluates the prepared pool. Cyclops checks the
  // level and the scale of the input.
  // CHECK: func.func @apply_max_pool
  // CHECK-SAME: !emitc.opaque<"const std::shared_ptr<MaxPool<word>>&">
  // CHECK-NOT: MaxPoolConfig
  // CHECK: emitc.verbatim "{}->EvaluateMax(_mp_cp, {}[0], {}[0], {}, _mp_bc);"
  func.func @apply_max_pool(%ctx: !cheddar.boot_context, %evk: !evk_map, %ct: tensor<1x!ciphertext>, %pool: tensor<!cheddar.max_pool>) -> tensor<1x!ciphertext> {
    %dest = tensor.empty() : tensor<1x!ciphertext>
    %result = cheddar.apply_prepared_max_pool %ctx, %ct, %evk, %pool, %dest : (!cheddar.boot_context, tensor<1x!ciphertext>, !evk_map, tensor<!cheddar.max_pool>, tensor<1x!ciphertext>) -> tensor<1x!ciphertext>
    return %result : tensor<1x!ciphertext>
  }

  // Cyclops' max encryption level is the top of the chain, where a
  // bootstrap's ModRaise lands, even when fresh ciphertexts sit below it.
  // CHECK: func.func @parameter
  // CHECK: emitc.verbatim "static Parameter<word> cheddar_param(14, static_cast<double>(UINT64_C(1) << 45), 2, std::vector<std::pair<int, int>>{{[{][{]}}1, 0}, {2, 0}, {3, 0}}, std::vector<word>{1ULL, 2ULL, 3ULL}, std::vector<word>{4ULL, 5ULL});"
  func.func @parameter() -> tensor<!context> {
    %p = cheddar.make_parameter {parameterSet = #cheddar.parameter_set<logN = 14, logScale = 45, mainPrimes = [1, 2, 3], auxPrimes = [4, 5], defaultEncryptionLevel = 1>} : !cheddar.parameter
    %dest = tensor.empty() : tensor<!context>
    %context = cheddar.create_context %p, %dest : (!cheddar.parameter, tensor<!context>) -> tensor<!context>
    return %context : tensor<!context>
  }
}
