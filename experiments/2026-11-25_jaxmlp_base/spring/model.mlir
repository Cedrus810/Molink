module @jit_fn attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x3xf64>, %arg2: tensor<1xf64>, %arg3: tensor<2x3xf32> {tf.aliasing_output = 0 : i32}, %arg4: tensor<1xf64> {tf.aliasing_output = 1 : i32}, %arg5: tensor<1xi32> {tf.aliasing_output = 2 : i32}) -> (tensor<2x3xf32> {jax.result_info = "result[0]"}, tensor<1xf64> {jax.result_info = "result[1]"}, tensor<1xi32> {jax.result_info = "result[2]"}) {
    %0 = stablehlo.convert %arg0 : (tensor<2x3xf32>) -> tensor<2x3xf64>
    %1 = stablehlo.slice %0 [0:1, 0:3] : (tensor<2x3xf64>) -> tensor<1x3xf64>
    %2 = stablehlo.reshape %1 : (tensor<1x3xf64>) -> tensor<3xf64>
    %3 = stablehlo.slice %0 [1:2, 0:3] : (tensor<2x3xf64>) -> tensor<1x3xf64>
    %4 = stablehlo.reshape %3 : (tensor<1x3xf64>) -> tensor<3xf64>
    %5 = stablehlo.subtract %2, %4 : tensor<3xf64>
    %6 = stablehlo.reshape %arg2 : (tensor<1xf64>) -> tensor<f64>
    %cst = stablehlo.constant dense<5.000000e-01> : tensor<f64>
    %7 = stablehlo.multiply %cst, %6 : tensor<f64>
    %8 = stablehlo.multiply %5, %5 : tensor<3xf64>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %9 = stablehlo.reduce(%8 init: %cst_0) applies stablehlo.add across dimensions = [0] : (tensor<3xf64>, tensor<f64>) -> tensor<f64>
    %10 = stablehlo.multiply %7, %9 : tensor<f64>
    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
    %11 = stablehlo.multiply %7, %cst_1 : tensor<f64>
    %12 = stablehlo.broadcast_in_dim %11, dims = [] : (tensor<f64>) -> tensor<3xf64>
    %13 = stablehlo.multiply %5, %12 : tensor<3xf64>
    %14 = stablehlo.multiply %12, %5 : tensor<3xf64>
    %15 = stablehlo.add %13, %14 : tensor<3xf64>
    %16 = stablehlo.negate %15 : tensor<3xf64>
    %17 = stablehlo.broadcast_in_dim %16, dims = [1] : (tensor<3xf64>) -> tensor<1x3xf64>
    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %18 = stablehlo.pad %17, %cst_2, low = [1, 0], high = [0, 0], interior = [0, 0] : (tensor<1x3xf64>, tensor<f64>) -> tensor<2x3xf64>
    %19 = stablehlo.broadcast_in_dim %15, dims = [1] : (tensor<3xf64>) -> tensor<1x3xf64>
    %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %20 = stablehlo.pad %19, %cst_3, low = [0, 0], high = [1, 0], interior = [0, 0] : (tensor<1x3xf64>, tensor<f64>) -> tensor<2x3xf64>
    %21 = stablehlo.add %18, %20 : tensor<2x3xf64>
    %22 = stablehlo.convert %21 : (tensor<2x3xf64>) -> tensor<2x3xf32>
    %23 = stablehlo.negate %22 : tensor<2x3xf32>
    %24 = stablehlo.reshape %10 : (tensor<f64>) -> tensor<1xf64>
    return %23, %24, %arg5 : tensor<2x3xf32>, tensor<1xf64>, tensor<1xi32>
  }
}
