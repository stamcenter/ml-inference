# MLP: Privacy-Preserving Encrypted Inference

This submission implements a three-layer MLP using the FHEON framework for privacy-preserving machine learning inference on MNIST images.

## FHEON Framework

**FHEON** is a configurable framework designed to facilitate the implementation of privacy-preserving neural network inference using FHE. Built on top of OpenFHE, FHEON provides high-level abstractions for common deep learning components while optimizing for the unique constraints of homomorphic computation.

For more information, visit the [official website](https://fheon.pqcsecure.org/), explore the [source code](https://github.com/stamcenter/fheon), or read the [research paper](https://arxiv.org/abs/2510.03996).

## Model Architecture: MLP (diagonal primitives)

The MLP model is from FHEON's `HEDiagonalSingleModels/MLPDiagonal`.

- **Architecture**: `fc1` 784 -> 128, ReLU, `fc2` 128 -> 64, ReLU, `fc3` 64 -> 10.
- **Dataset**: MNIST
- **Bootstrapping**: none (leveled circuit, 13 levels).
- **ReLU**: Chebyshev approximation of degree 27 with fixed scales that bound the ReLU input of every MNIST image.
- **Keys**: one rotation key file (`mlp.bin`).
- **Implementation**: `submissions/mnist/src/mlp_fheon.cpp`

---

## Security Level

The security level is set by `toyMode` in `include/mlp_fheon.h`: `false` (the default) for 128 bits, `true` for toy parameters. At 128 bits the MLP satisfies the **128-bit security level** of the HomomorphicEncryption.org security guidelines, [ePrint 2024/463](https://eprint.iacr.org/2024/463).

### CKKS Parameters, 128 bits
- **Ciphertexts depth**: 14
- **Scale**: 24 bits, 8 key-switching digits
- **log Q / log QP**: 365 / 425 (`HEORG24_128` allows log QP <= 430 at this ring dimension)
- **Ring dimension**: 16384
- **Secret key distribution**: `UNIFORM_TERNARY`, since the circuit has no bootstrapping.

### Toy parameters (`toyMode = true`)

Ring dimension 2048, 32-bit scale, with the same depth and the same `UNIFORM_TERNARY` secret key distribution. Not secure: for testing only.

---

### Execution Paths
- **Weights**: `submissions/mnist/weights/mlp/`
- **Keys**: Generated and managed via model-specific `client_key_generation` utilities.
