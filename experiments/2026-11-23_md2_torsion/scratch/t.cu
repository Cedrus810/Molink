__global__ void k_atan2(const double* a, double* o) { o[0] = atan2(a[0], a[1]); }
__global__ void k_cos(const double* a, double* o) { o[0] = cos(a[0]); }
__global__ void k_sincos(const double* a, double* o) { o[0] = cos(a[0]) + sin(a[1]); }
__global__ void k_floor(const double* a, double* o) { o[0] = floor(a[0]); }
