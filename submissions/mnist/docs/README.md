# LeNet-5: Privacy-Preserving Encrypted Inference

This submission implements a LeNet-5 convolutional network using the FHEON framework for privacy-preserving machine learning inference on MNIST images.

## FHEON Framework

**FHEON** is a configurable framework designed to facilitate the implementation of privacy-preserving neural network inference using FHE. Built on top of OpenFHE, FHEON provides high-level abstractions for common deep learning components while optimizing for the unique constraints of homomorphic computation.

For more information, visit the [official website](https://fheon.pqcsecure.org/), explore the [source code](https://github.com/stamcenter/fheon), or read the [research paper](https://arxiv.org/abs/2510.03996).

## Model Architecture: LeNet-5 (diagonal primitives)

The LeNet-5 model is from FHEON's `HEDiagonalSingleModels/LeNet5Diagonal`.

- **Architecture**: `conv1` 5x5 1 -> 6, ReLU, average pooling, `conv2` 5x5 6 -> 16, ReLU, average pooling, `fc1` 256 -> 120, ReLU, `fc2` 120 -> 84, ReLU, `fc3` 84 -> 10.
- **Dataset**: MNIST
- **Bootstrapping**: none at 128 bits (leveled circuit).
- **ReLU**: Chebyshev approximation of degree 27 with fixed scales that bound the ReLU input of every MNIST image.
- **Keys**: one rotation key file (`lenet5.bin`).
- **Implementation**: `submissions/mnist/src/lenet5_fheon.cpp`

---

## Security Level

The security level is set by `toyMode` in `include/lenet5_fheon.h`: `false` (the default) for 128 bits, `true` for toy parameters. At 128 bits LeNet-5 satisfies the **128-bit security level** of the HomomorphicEncryption.org security guidelines, [ePrint 2024/463](https://eprint.iacr.org/2024/463).

### CKKS Parameters, 128 bits
- **Ciphertexts depth**: 28
- **Scale / first modulus**: 25 / 52 bits, 8 key-switching digits
- **log Q / log QP**: 731 / 851 (`HEORG24_128` allows log QP <= 868 at this ring dimension)
- **Ring dimension**: 32768
- **Secret key distribution**: `UNIFORM_TERNARY`, since the circuit has no bootstrapping.

### Toy parameters (`toyMode = true`)

Ring dimension 8192, with one bootstrapping before the `fc2` ReLU, so the secret key distribution is `HYBRID_TERNARY`. Not secure: for testing only.

---

### Execution Paths
- **Weights**: `submissions/mnist/weights/lenet5/`
- **Keys**: Generated and managed via model-specific `client_key_generation` utilities.
