
#include <iostream>

__global__ void matrixVectorMul(float *M, float *v, float *v_out, int size) {

  int idx = blockDim.x * blockIdx.x + threadIdx.x;

  if (idx < size) {
    v_out[idx] = 0;
    for (int i = 0; i < size; ++i) {
      v_out[idx] += M[idx * size + i] * v[i];
    }
  }
}

int main() {

  const int size = 3;
  float *h_M = new float[size * size];
  float *h_v = new float[size];
  float *h_v_out = new float[size];

  // inizializza matrice h_M e vettore h_v
  for (int i = 0; i < size; ++i) {
    for (int j = 0; j < size; ++j)
      h_M[size * i + j] = static_cast<float>(i * size + j + 1);
    h_v[i] = static_cast<float>(i+1);
  }

  float *d_M, *d_v, *d_v_out;

  cudaMalloc(&d_M, size * size * sizeof(float));
  cudaMalloc(&d_v, size * sizeof(float));
  cudaMalloc(&d_v_out, size * sizeof(float));

  cudaMemcpy(d_M, h_M, size * size * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_v, h_v, size * sizeof(float), cudaMemcpyHostToDevice);

  matrixVectorMul<<<(size + 16 - 1) / 16, 16>>>(d_M, d_v, d_v_out, size);

  cudaMemcpy(h_v_out, d_v_out, size*sizeof(float), cudaMemcpyDeviceToHost);

  for (int i = 0; i < size; ++i) {
    std::cout << h_v_out[i];
    std::cout << std::endl;
  }
}

// [1,2,3,
//  4,5,6,
//  7,8,9]

// [1,
//  2,
//  3]

// [14,
//  32,
//  50] 