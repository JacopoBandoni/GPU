#include <iostream>

// 1. In this chapter we implemented a matrix multiplication kernel that has each
// thread produce one output matrix element. In this question, you will
// implement different matrix-matrix multiplication kernels and compare them.
// a. Write a kernel that has each thread produce one output matrix row. Fill in
// the execution configuration parameters for the design.
// b. Write a kernel that has each thread produce one output matrix column. Fill
// in the execution configuration parameters for the design.
// c. Analyze the pros and cons of each of the two kernel designs.

__global__ void matrixMulKernel(float *M, float *N, float *P, int size) {

  // matrix multiplication kernel for square matrixes
  // each thread computes one element of the resulting matrix

  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if ((row < size) && (col < size)) {
    int p_val = 0;
    for (int k = 0; k < size; ++k) {
      p_val += M[row * size + k] * N[size * k + col];
    }
    P[row * size + col] = p_val;
  }
}

__global__ void matrixMulKernelRow(float *M, float *N, float *P, int size) {

  // matrix multiplication kernel for square matrixes
  // each thread computes one row of the resulting matrix

  int row = blockIdx.x*blockDim.x + threadIdx.x;
  if (row < size) {
    for (int col = 0; col < size; ++col){
      int p_val = 0;
      for (int k = 0; k < size; ++k){
        p_val += M[row*size + k] * N[ k*size + col];
      }
      P[row*size + col] = p_val;
    }
  }
}

__global__ void matrixMulKernelCol(float *M, float *N, float *P, int size) {

  // matrix multiplication kernel for square matrixes
  // each thread computes one column of the resulting matrix

  int col = blockIdx.x*blockDim.x + threadIdx.x;
  if (col < size) {
    for (int row = 0; row < size; ++row){
      int p_val = 0;
      for (int k = 0; k < size; ++k){
        p_val += M[row*size + k] * N[ k*size + col];
      }
      P[row*size + col] = p_val;
    }
  }
}

// [1,2,3, [1,2,3
//  4,5,6,  4,5,6
//  7,8,9]  7,8,9]

// [30, 36, 42
//  66, 81, 96,
//  102,126,250]

void print_matrix(float* M, int size){
 // Print result
  for (int i = 0; i < size; ++i) {
    for (int j = 0; j < size; ++j) {
      std::cout << M[i * size + j] << " ";
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;
  std::cout << std::endl;
}


int main() {
  const int size = 16;
  const int bytes = size * size * sizeof(float);

  // Allocate and initialize host matrices
  float* h_M = new float[size * size];
  float* h_N = new float[size * size];
  float* h_P = new float[size * size];
  for (int i = 0; i < size * size; ++i) {
    h_M[i] = static_cast<float>(i + 1); // 1,2,3,...
    h_N[i] = static_cast<float>(i + 1);
  }

  float *d_M, *d_N, *d_P;
  cudaMalloc(&d_M, bytes);
  cudaMalloc(&d_N, bytes);
  cudaMalloc(&d_P, bytes);

  cudaMemcpy(d_M, h_M, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_N, h_N, bytes, cudaMemcpyHostToDevice);

  dim3 threadsPerBlock(8, 8);
  dim3 numBlocks((size + 7) / 8, (size + 7) / 8);
  matrixMulKernel<<<numBlocks, threadsPerBlock>>>(d_M, d_N, d_P, size);
  cudaMemcpy(h_P, d_P, bytes, cudaMemcpyDeviceToHost);
  print_matrix(h_P, size);

  matrixMulKernelRow<<<(size + 7) / 8, 8>>>(d_M, d_N, d_P, size);
  cudaMemcpy(h_P, d_P, bytes, cudaMemcpyDeviceToHost);
  print_matrix(h_P, size);
  
  matrixMulKernelCol<<<(size + 7) / 8, 8>>>(d_M, d_N, d_P, size);
  cudaMemcpy(h_P, d_P, bytes, cudaMemcpyDeviceToHost);
  print_matrix(h_P, size);

  cudaFree(d_M);
  cudaFree(d_N);
  cudaFree(d_P);

  delete[] h_M;
  delete[] h_N;
  delete[] h_P;


  return 0;
}