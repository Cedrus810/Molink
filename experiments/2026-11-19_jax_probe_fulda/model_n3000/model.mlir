module @jit_model attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<3000x3xf32>, %arg1: tensor<2999x2xi32>, %arg2: tensor<2xf32>, %arg3: tensor<3000x3xf32> {tf.aliasing_output = 0 : i32}, %arg4: tensor<1xf64> {tf.aliasing_output = 1 : i32}) -> (tensor<3000x3xf32> {jax.result_info = "result[0]"}, tensor<1xf64> {jax.result_info = "result[1]"}) {
    %0 = stablehlo.slice %arg2 [0:1] : (tensor<2xf32>) -> tensor<1xf32>
    %1 = stablehlo.reshape %0 : (tensor<1xf32>) -> tensor<f32>
    %2 = stablehlo.slice %arg2 [1:2] : (tensor<2xf32>) -> tensor<1xf32>
    %3 = stablehlo.reshape %2 : (tensor<1xf32>) -> tensor<f32>
    %4 = stablehlo.slice %arg1 [0:2999, 0:1] : (tensor<2999x2xi32>) -> tensor<2999x1xi32>
    %5 = stablehlo.reshape %4 : (tensor<2999x1xi32>) -> tensor<2999xi32>
    %c = stablehlo.constant dense<0> : tensor<i32>
    %6 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i32>) -> tensor<2999xi32>
    %7 = stablehlo.compare LT, %5, %6, SIGNED : (tensor<2999xi32>, tensor<2999xi32>) -> tensor<2999xi1>
    %c_0 = stablehlo.constant dense<3000> : tensor<i32>
    %8 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i32>) -> tensor<2999xi32>
    %9 = stablehlo.add %5, %8 : tensor<2999xi32>
    %10 = stablehlo.select %7, %9, %5 : tensor<2999xi1>, tensor<2999xi32>
    %11 = stablehlo.broadcast_in_dim %10, dims = [0] : (tensor<2999xi32>) -> tensor<2999x1xi32>
    %12 = "stablehlo.gather"(%arg0, %11) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 3>}> : (tensor<3000x3xf32>, tensor<2999x1xi32>) -> tensor<2999x3xf32>
    %13 = stablehlo.slice %arg1 [0:2999, 1:2] : (tensor<2999x2xi32>) -> tensor<2999x1xi32>
    %14 = stablehlo.reshape %13 : (tensor<2999x1xi32>) -> tensor<2999xi32>
    %c_1 = stablehlo.constant dense<0> : tensor<i32>
    %15 = stablehlo.broadcast_in_dim %c_1, dims = [] : (tensor<i32>) -> tensor<2999xi32>
    %16 = stablehlo.compare LT, %14, %15, SIGNED : (tensor<2999xi32>, tensor<2999xi32>) -> tensor<2999xi1>
    %c_2 = stablehlo.constant dense<3000> : tensor<i32>
    %17 = stablehlo.broadcast_in_dim %c_2, dims = [] : (tensor<i32>) -> tensor<2999xi32>
    %18 = stablehlo.add %14, %17 : tensor<2999xi32>
    %19 = stablehlo.select %16, %18, %14 : tensor<2999xi1>, tensor<2999xi32>
    %20 = stablehlo.broadcast_in_dim %19, dims = [0] : (tensor<2999xi32>) -> tensor<2999x1xi32>
    %21 = "stablehlo.gather"(%arg0, %20) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 3>}> : (tensor<3000x3xf32>, tensor<2999x1xi32>) -> tensor<2999x3xf32>
    %22 = stablehlo.subtract %12, %21 : tensor<2999x3xf32>
    %23 = stablehlo.multiply %22, %22 : tensor<2999x3xf32>
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %24 = stablehlo.reduce(%23 init: %cst) applies stablehlo.add across dimensions = [1] : (tensor<2999x3xf32>, tensor<f32>) -> tensor<2999xf32>
    %25 = stablehlo.sqrt %24 : tensor<2999xf32>
    %cst_3 = stablehlo.constant dense<5.000000e-01> : tensor<f32>
    %26 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<2999xf32>
    %27 = stablehlo.divide %26, %25 : tensor<2999xf32>
    %cst_4 = stablehlo.constant dense<5.000000e-01> : tensor<f32>
    %28 = stablehlo.multiply %cst_4, %1 : tensor<f32>
    %29 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<2999xf32>
    %30 = stablehlo.subtract %25, %29 : tensor<2999xf32>
    %31 = stablehlo.multiply %30, %30 : tensor<2999xf32>
    %cst_5 = stablehlo.constant dense<2.000000e+00> : tensor<f32>
    %32 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<2999xf32>
    %33 = stablehlo.multiply %32, %30 : tensor<2999xf32>
    %cst_6 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %34 = stablehlo.reduce(%31 init: %cst_6) applies stablehlo.add across dimensions = [0] : (tensor<2999xf32>, tensor<f32>) -> tensor<f32>
    %35 = stablehlo.multiply %28, %34 : tensor<f32>
    %cst_7 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %36 = stablehlo.multiply %28, %cst_7 : tensor<f32>
    %37 = stablehlo.broadcast_in_dim %36, dims = [] : (tensor<f32>) -> tensor<2999xf32>
    %38 = stablehlo.multiply %37, %33 : tensor<2999xf32>
    %39 = stablehlo.multiply %38, %27 : tensor<2999xf32>
    %40 = stablehlo.broadcast_in_dim %39, dims = [0] : (tensor<2999xf32>) -> tensor<2999x3xf32>
    %41 = stablehlo.multiply %22, %40 : tensor<2999x3xf32>
    %42 = stablehlo.multiply %40, %22 : tensor<2999x3xf32>
    %43 = stablehlo.add %41, %42 : tensor<2999x3xf32>
    %44 = stablehlo.negate %43 : tensor<2999x3xf32>
    %cst_8 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %45 = stablehlo.broadcast_in_dim %cst_8, dims = [] : (tensor<f32>) -> tensor<3000x3xf32>
    %46 = "stablehlo.scatter"(%45, %20, %44) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
    ^bb0(%arg5: tensor<f32>, %arg6: tensor<f32>):
      %53 = stablehlo.add %arg5, %arg6 : tensor<f32>
      stablehlo.return %53 : tensor<f32>
    }) : (tensor<3000x3xf32>, tensor<2999x1xi32>, tensor<2999x3xf32>) -> tensor<3000x3xf32>
    %cst_9 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %47 = stablehlo.broadcast_in_dim %cst_9, dims = [] : (tensor<f32>) -> tensor<3000x3xf32>
    %48 = "stablehlo.scatter"(%47, %11, %43) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
    ^bb0(%arg5: tensor<f32>, %arg6: tensor<f32>):
      %53 = stablehlo.add %arg5, %arg6 : tensor<f32>
      stablehlo.return %53 : tensor<f32>
    }) : (tensor<3000x3xf32>, tensor<2999x1xi32>, tensor<2999x3xf32>) -> tensor<3000x3xf32>
    %49 = stablehlo.add %46, %48 : tensor<3000x3xf32>
    %50 = stablehlo.negate %49 : tensor<3000x3xf32>
    %51 = stablehlo.convert %35 : (tensor<f32>) -> tensor<f64>
    %52 = stablehlo.reshape %51 : (tensor<f64>) -> tensor<1xf64>
    return %50, %52 : tensor<3000x3xf32>, tensor<1xf64>
  }
}
