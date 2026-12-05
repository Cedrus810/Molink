module @jit_fn attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  sdy.mesh @empty_mesh = <[]> {stablehlo.mesh = {axes = []}}
  func.func public @main(%arg0: tensor<15837x160xf32> {sdy.sharding = #sdy.sharding<@empty_mesh, [{}, {}]>}, %arg1: tensor<306x128xf32> {sdy.sharding = #sdy.sharding<@empty_mesh, [{}, {}]>}, %arg2: tensor<15837x9xf32> {sdy.sharding = #sdy.sharding<@empty_mesh, [{}, {}]>}, %arg3: tensor<15837xi32> {sdy.sharding = #sdy.sharding<@empty_mesh, [{}]>}, %arg4: tensor<15837xi32> {sdy.sharding = #sdy.sharding<@empty_mesh, [{}]>}) -> (tensor<f32> {jax.result_info = "result", sdy.sharding = #sdy.sharding<@empty_mesh, []>}) {
    %0 = stablehlo.reshape %arg0 : (tensor<15837x160xf32>) -> tensor<15837x5x32xf32>
    %1 = stablehlo.reshape %arg1 : (tensor<306x128xf32>) -> tensor<306x4x32xf32>
    %2 = stablehlo.reshape %arg2 : (tensor<15837x9xf32>) -> tensor<15837x9x1xf32>
    %3 = stablehlo.custom_call @uniform_1d_cuda(%0, %1, %2, %arg3, %arg4) {backend_config = "", mhlo.backend_config = {first_batch_size = 15837 : i64, handle = 0 : i64, num_indices = 2 : i64}, operand_layouts = [dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>], result_layouts = [dense<[2, 1, 0]> : tensor<3xindex>]} : (tensor<15837x5x32xf32>, tensor<306x4x32xf32>, tensor<15837x9x1xf32>, tensor<15837xi32>, tensor<15837xi32>) -> tensor<306x11x32xf32>
    %4 = stablehlo.reshape %3 : (tensor<306x11x32xf32>) -> tensor<306x352xf32>
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %5 = stablehlo.reduce(%4 init: %cst) applies stablehlo.add across dimensions = [0, 1] : (tensor<306x352xf32>, tensor<f32>) -> tensor<f32>
    return %5 : tensor<f32>
  }
}
