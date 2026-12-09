// Operations that rename, select or copy elements of a secret tensor.

// A transpose and the flattening behind it are free. Taking every fourth
// element of the flat vector is not: those elements are not at regular
// positions, so the slice moves them.
func.func @transpose_matvec(%x: tensor<2x3x4xf32> {secret.secret}, %m: tensor<5x6xf32>) -> tensor<5xf32> {
  %empty = tensor.empty() : tensor<4x2x3xf32>
  %t = linalg.transpose ins(%x : tensor<2x3x4xf32>) outs(%empty : tensor<4x2x3xf32>) permutation = [2, 0, 1]
  %flat = tensor.collapse_shape %t [[0, 1, 2]] : tensor<4x2x3xf32> into tensor<24xf32>
  %s = tensor.extract_slice %flat[0] [6] [4] : tensor<24xf32> to tensor<6xf32>
  %init = arith.constant dense<0.0> : tensor<5xf32>
  %out = linalg.matvec ins(%m, %s : tensor<5x6xf32>, tensor<6xf32>) outs(%init : tensor<5xf32>) -> tensor<5xf32>
  return %out : tensor<5xf32>
}

// Every second row, starting at row 1, with the unit axis dropped.
func.func @slice_rows(%x: tensor<1x8x8xf32> {secret.secret}) -> tensor<4x8xf32> {
  %s = tensor.extract_slice %x[0, 1, 0] [1, 4, 8] [1, 2, 1] : tensor<1x8x8xf32> to tensor<4x8xf32>
  return %s : tensor<4x8xf32>
}

// A secret vector broadcast along a new axis and added to a secret matrix.
func.func @broadcast_add(%x: tensor<4xf32> {secret.secret}, %y: tensor<4x8xf32> {secret.secret}) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %b = linalg.broadcast ins(%x : tensor<4xf32>) outs(%empty : tensor<4x8xf32>) dimensions = [1]
  %out = arith.addf %b, %y : tensor<4x8xf32>
  return %out : tensor<4x8xf32>
}

// Two secret tensors concatenated along the channel axis.
func.func @concat(%x: tensor<1x2x4x4xf32> {secret.secret}, %y: tensor<1x3x4x4xf32> {secret.secret}) -> tensor<1x5x4x4xf32> {
  %out = tensor.concat dim(1) %x, %y : (tensor<1x2x4x4xf32>, tensor<1x3x4x4xf32>) -> tensor<1x5x4x4xf32>
  return %out : tensor<1x5x4x4xf32>
}

// A batch normalization whose statistics are cleartext arguments, between a
// strided convolution, which leaves gaps in the layout, and a second
// convolution, which reads across those gaps. It is written in the form the
// preprocessing passes leave it in: the mean is the initial value of the
// first convolution, computed in cleartext, and the scale is a broadcast
// cleartext factor.
func.func @conv_clear_init(%x: tensor<1x2x8x8xf32> {secret.secret}, %mean: tensor<3xf32>, %scale: tensor<3xf32>, %w1: tensor<3x2x2x2xf32>, %w2: tensor<2x3x3x3xf32>) -> tensor<1x2x4x4xf32> {
  %zero = arith.constant 0.0 : f32
  %zeros = arith.constant dense<0.0> : tensor<1x3x4x4xf32>
  %e1 = tensor.empty() : tensor<1x3x4x4xf32>
  %bm = linalg.broadcast ins(%mean : tensor<3xf32>) outs(%e1 : tensor<1x3x4x4xf32>) dimensions = [0, 2, 3]
  // The scale is computed in cleartext, as a batch normalization computes it
  // from the variance.
  %half = arith.constant dense<0.5> : tensor<3xf32>
  %twice = arith.addf %scale, %scale : tensor<3xf32>
  %computed = arith.mulf %twice, %half : tensor<3xf32>
  %bs = linalg.broadcast ins(%computed : tensor<3xf32>) outs(%e1 : tensor<1x3x4x4xf32>) dimensions = [0, 2, 3]
  %init = arith.subf %zeros, %bm : tensor<1x3x4x4xf32>
  %c1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%x, %w1 : tensor<1x2x8x8xf32>, tensor<3x2x2x2xf32>) outs(%init : tensor<1x3x4x4xf32>) -> tensor<1x3x4x4xf32>
  %mul = arith.mulf %c1, %bs : tensor<1x3x4x4xf32>
  %padded = tensor.pad %mul low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%a: index, %b: index, %c: index, %d: index):
    tensor.yield %zero : f32
  } : tensor<1x3x4x4xf32> to tensor<1x3x6x6xf32>
  %e2 = tensor.empty() : tensor<1x2x4x4xf32>
  %f2 = linalg.fill ins(%zero : f32) outs(%e2 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %c2 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%padded, %w2 : tensor<1x3x6x6xf32>, tensor<2x3x3x3xf32>) outs(%f2 : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  return %c2 : tensor<1x2x4x4xf32>
}

// The sum of every channel plane of a tensor in two ciphertexts. The planes
// are aligned to a power-of-two stride, so each sum is rotations and
// additions of one ciphertext.
func.func @global_sum(%x: tensor<1x20x8x8xf32> {secret.secret}) -> tensor<1x20xf32> {
  %init = arith.constant dense<0.0> : tensor<1x20xf32>
  %out = linalg.reduce { arith.addf } ins(%x : tensor<1x20x8x8xf32>) outs(%init : tensor<1x20xf32>) dimensions = [2, 3]
  return %out : tensor<1x20xf32>
}

// A 3x2 sum pool with stride 2 on planes of 7x6 elements, which are not a
// power of two.
func.func @sum_pool_multi(%x: tensor<1x30x7x6xf32> {secret.secret}) -> tensor<1x30x3x3xf32> {
  %window = tensor.empty() : tensor<3x2xf32>
  %init = arith.constant dense<0.0> : tensor<1x30x3x3xf32>
  %out = linalg.pooling_nchw_sum {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%x, %window : tensor<1x30x7x6xf32>, tensor<3x2xf32>) outs(%init : tensor<1x30x3x3xf32>) -> tensor<1x30x3x3xf32>
  return %out : tensor<1x30x3x3xf32>
}

// A squeeze-and-excite scale without its fully connected layers: every
// channel is multiplied by the sum of its plane. The sums stay at the first
// position of each plane, and the broadcast copies them over the plane with
// rotations, into the layout of the tensor they multiply.
func.func @channel_scale(%x: tensor<1x20x8x8xf32> {secret.secret}) -> tensor<1x20x8x8xf32> {
  %init = arith.constant dense<0.0> : tensor<20xf32>
  %squeezed = tensor.collapse_shape %x [[0, 1], [2], [3]] : tensor<1x20x8x8xf32> into tensor<20x8x8xf32>
  %sums = linalg.reduce { arith.addf } ins(%squeezed : tensor<20x8x8xf32>) outs(%init : tensor<20xf32>) dimensions = [1, 2]
  %empty = tensor.empty() : tensor<1x20x8x8xf32>
  %scale = linalg.broadcast ins(%sums : tensor<20xf32>) outs(%empty : tensor<1x20x8x8xf32>) dimensions = [0, 2, 3]
  %out = arith.mulf %x, %scale : tensor<1x20x8x8xf32>
  return %out : tensor<1x20x8x8xf32>
}

// An average pool as torch-mlir writes it, a sum pool divided by the window
// size, followed by a convolution that reads the result.
func.func @avg_pool_conv(%x: tensor<1x2x8x8xf32> {secret.secret}, %w: tensor<3x2x1x1xf32>) -> tensor<1x3x4x4xf32> {
  %window = tensor.empty() : tensor<2x2xf32>
  %zeros = arith.constant dense<0.0> : tensor<1x2x4x4xf32>
  %sums = linalg.pooling_nchw_sum {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%x, %window : tensor<1x2x8x8xf32>, tensor<2x2xf32>) outs(%zeros : tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
  %four = arith.constant dense<4.0> : tensor<1x2x4x4xf32>
  %avg = arith.divf %sums, %four : tensor<1x2x4x4xf32>
  %init = arith.constant dense<0.0> : tensor<1x3x4x4xf32>
  %out = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%avg, %w : tensor<1x2x4x4xf32>, tensor<3x2x1x1xf32>) outs(%init : tensor<1x3x4x4xf32>) -> tensor<1x3x4x4xf32>
  return %out : tensor<1x3x4x4xf32>
}

// Two matrix-vector products and a broadcast. The intermediate vectors fit
// one ciphertext many times over and are stored periodically, with periods 8
// and 16. The broadcast reads whichever copy is nearest to each output slot,
// so every copy of the second product has to exist.
func.func @periodic_chain(%x: tensor<16xf32> {secret.secret}, %m1: tensor<8x16xf32>, %m2: tensor<16x8xf32>) -> tensor<16x4x4xf32> {
  %z1 = arith.constant dense<0.0> : tensor<8xf32>
  %a = linalg.matvec ins(%m1, %x : tensor<8x16xf32>, tensor<16xf32>) outs(%z1 : tensor<8xf32>) -> tensor<8xf32>
  %z2 = arith.constant dense<0.0> : tensor<16xf32>
  %b = linalg.matvec ins(%m2, %a : tensor<16x8xf32>, tensor<8xf32>) outs(%z2 : tensor<16xf32>) -> tensor<16xf32>
  %empty = tensor.empty() : tensor<16x4x4xf32>
  %out = linalg.broadcast ins(%b : tensor<16xf32>) outs(%empty : tensor<16x4x4xf32>) dimensions = [1, 2]
  return %out : tensor<16x4x4xf32>
}

// A product over the last axis: slices and slotwise products.
func.func @product_reduce(%x: tensor<4x6xf32> {secret.secret}) -> tensor<4xf32> {
  %ones = arith.constant dense<1.0> : tensor<4xf32>
  %out = linalg.reduce ins(%x : tensor<4x6xf32>) outs(%ones : tensor<4xf32>) dimensions = [1]
    (%in: f32, %init: f32) {
      %0 = arith.mulf %in, %init : f32
      linalg.yield %0 : f32
    }
  return %out : tensor<4xf32>
}

// Secret and cleartext tensors concatenated: the first secret tensor is
// inserted into a cleartext tensor, and the second cleartext tensor is
// inserted into a secret one.
func.func @concat_cleartext(%x: tensor<2x4xf32> {secret.secret}, %y: tensor<1x4xf32> {secret.secret}, %c1: tensor<3x4xf32>, %c2: tensor<2x4xf32>) -> tensor<8x4xf32> {
  %out = tensor.concat dim(0) %c1, %x, %c2, %y : (tensor<3x4xf32>, tensor<2x4xf32>, tensor<2x4xf32>, tensor<1x4xf32>) -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// A secret tensor that overwrites a box of a cleartext tensor.
func.func @insert_into_cleartext(%x: tensor<2x4xf32> {secret.secret}, %d: tensor<8x4xf32>) -> tensor<8x4xf32> {
  %out = tensor.insert_slice %x into %d[3, 0] [2, 4] [1, 1] : tensor<2x4xf32> into tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// A cleartext tensor that overwrites a box of a secret tensor.
func.func @insert_cleartext(%x: tensor<8x4xf32> {secret.secret}, %c: tensor<2x4xf32>) -> tensor<8x4xf32> {
  %out = tensor.insert_slice %c into %x[3, 0] [2, 4] [1, 1] : tensor<2x4xf32> into tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// A product of two secret matrices: broadcasts, a slotwise product and a sum.
func.func @secret_matmul(%a: tensor<4x6xf32> {secret.secret}, %b: tensor<6x3xf32> {secret.secret}) -> tensor<4x3xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x3xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x3xf32>) -> tensor<4x3xf32>
  %out = linalg.matmul ins(%a, %b : tensor<4x6xf32>, tensor<6x3xf32>) outs(%init : tensor<4x3xf32>) -> tensor<4x3xf32>
  return %out : tensor<4x3xf32>
}

// A batch of such products whose tensor over all loops needs two ciphertexts.
func.func @secret_batch_matmul(%a: tensor<5x8x6xf32> {secret.secret}, %b: tensor<5x6x7xf32> {secret.secret}) -> tensor<5x8x7xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<5x8x7xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<5x8x7xf32>) -> tensor<5x8x7xf32>
  %out = linalg.batch_matmul ins(%a, %b : tensor<5x8x6xf32>, tensor<5x6x7xf32>) outs(%init : tensor<5x8x7xf32>) -> tensor<5x8x7xf32>
  return %out : tensor<5x8x7xf32>
}

// A nearest-neighbour upsampling by two, in the form the torch importer
// produces, added to a secret tensor of the upsampled shape.
func.func @upsample_add(%x: tensor<1x3x4x4xf32> {secret.secret}, %y: tensor<1x3x8x8xf32> {secret.secret}) -> tensor<1x3x8x8xf32> {
  %c0 = arith.constant 0 : index
  %two = arith.constant 2.000000e+00 : f32
  %zero = arith.constant 0.000000e+00 : f32
  %three = arith.constant 3.000000e+00 : f32
  %init = tensor.empty() : tensor<1x3x8x8xf32>
  %up = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} outs(%init : tensor<1x3x8x8xf32>) {
  ^bb0(%out: f32):
    %i1 = linalg.index 1 : index
    %i2 = linalg.index 2 : index
    %i3 = linalg.index 3 : index
    %1 = arith.index_cast %i2 : index to i64
    %2 = arith.sitofp %1 : i64 to f32
    %3 = arith.divf %2, %two : f32
    %4 = math.floor %3 : f32
    %5 = arith.maximumf %4, %zero : f32
    %6 = arith.minimumf %5, %three : f32
    %7 = arith.fptosi %6 : f32 to i64
    %8 = arith.index_cast %7 : i64 to index
    %9 = arith.index_cast %i3 : index to i64
    %10 = arith.sitofp %9 : i64 to f32
    %11 = arith.divf %10, %two : f32
    %12 = math.floor %11 : f32
    %13 = arith.maximumf %12, %zero : f32
    %14 = arith.minimumf %13, %three : f32
    %15 = arith.fptosi %14 : f32 to i64
    %16 = arith.index_cast %15 : i64 to index
    %extracted = tensor.extract %x[%c0, %i1, %8, %16] : tensor<1x3x4x4xf32>
    linalg.yield %extracted : f32
  } -> tensor<1x3x8x8xf32>
  %sum = arith.addf %up, %y : tensor<1x3x8x8xf32>
  return %sum : tensor<1x3x8x8xf32>
}

// The first channels of a tensor that needs three ciphertexts. The slice
// stays in the slots of its operand and ends in the first ciphertext.
func.func @leading_channels(%x: tensor<1x40x8x8xf32> {secret.secret}) -> tensor<1x10x8x8xf32> {
  %s = tensor.extract_slice %x[0, 0, 0, 0] [1, 10, 8, 8] [1, 1, 1, 1] : tensor<1x40x8x8xf32> to tensor<1x10x8x8xf32>
  %out = arith.mulf %s, %s : tensor<1x10x8x8xf32>
  return %out : tensor<1x10x8x8xf32>
}

// The minimum over all elements, and the maximum over the columns of a
// matrix in the form torch exports for max(dim). The attributes give the
// range of the input, from which each ReLU of the decomposition gets its
// domain.
func.func @minimum_of_all(%x: tensor<1x8xf32> {secret.secret}) -> tensor<1xf32> {
  %inf = arith.constant 0x7F800000 : f32
  %e = tensor.empty() : tensor<f32>
  %init = linalg.fill ins(%inf : f32) outs(%e : tensor<f32>) -> tensor<f32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>], iterator_types = ["reduction", "reduction"]} ins(%x : tensor<1x8xf32>) outs(%init : tensor<f32>) attrs = {degree = 63 : i32, domain_lower = -1.0, domain_upper = 1.0} {
  ^bb0(%in: f32, %out: f32):
    %min = arith.minimumf %in, %out : f32
    linalg.yield %min : f32
  } -> tensor<f32>
  %1 = tensor.expand_shape %0 [] output_shape [1] : tensor<f32> into tensor<1xf32>
  return %1 : tensor<1xf32>
}

func.func @row_maximum(%x: tensor<3x5xf32> {secret.secret}) -> tensor<3xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %c0 = arith.constant 0 : i64
  %e0 = tensor.empty() : tensor<3xf32>
  %e1 = tensor.empty() : tensor<3xi64>
  %init = linalg.fill ins(%neg_inf : f32) outs(%e0 : tensor<3xf32>) -> tensor<3xf32>
  %idx = linalg.fill ins(%c0 : i64) outs(%e1 : tensor<3xi64>) -> tensor<3xi64>
  %0:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%x : tensor<3x5xf32>) outs(%init, %idx : tensor<3xf32>, tensor<3xi64>) attrs = {degree = 63 : i32, domain_lower = -1.0, domain_upper = 1.0} {
  ^bb0(%in: f32, %out: f32, %out_idx: i64):
    %i = linalg.index 1 : index
    %i64 = arith.index_cast %i : index to i64
    %max = arith.maximumf %in, %out : f32
    %gt = arith.cmpf ogt, %in, %out : f32
    %sel = arith.select %gt, %i64, %out_idx : i64
    linalg.yield %max, %sel : f32, i64
  } -> (tensor<3xf32>, tensor<3xi64>)
  return %0#0 : tensor<3xf32>
}

// A gather at constant positions, as torch exports index_select.
func.func @constant_gather(%x: tensor<1x12xf32> {secret.secret}) -> tensor<1x5xf32> {
  %c0 = arith.constant 0 : index
  %indices = arith.constant dense<[7, 0, 11, 3, 7]> : tensor<5xi64>
  %init = tensor.empty() : tensor<1x5xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%indices : tensor<5xi64>) outs(%init : tensor<1x5xf32>) {
  ^bb0(%in: i64, %out: f32):
    %i = arith.index_cast %in : i64 to index
    %e = tensor.extract %x[%c0, %i] : tensor<1x12xf32>
    linalg.yield %e : f32
  } -> tensor<1x5xf32>
  return %0 : tensor<1x5xf32>
}

// The sum of squares of an L2 norm, with the square inside the reduction.
func.func @sum_of_squares(%x: tensor<3x5xf32> {secret.secret}) -> tensor<3xf32> {
  %zero = arith.constant 0.0 : f32
  %two = arith.constant 2.0 : f32
  %e = tensor.empty() : tensor<3xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e : tensor<3xf32>) -> tensor<3xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%x : tensor<3x5xf32>) outs(%init : tensor<3xf32>) {
  ^bb0(%in: f32, %out: f32):
    %abs = math.absf %in : f32
    %sq = math.powf %abs, %two : f32
    %sum = arith.addf %sq, %out : f32
    linalg.yield %sum : f32
  } -> tensor<3xf32>
  return %0 : tensor<3xf32>
}
