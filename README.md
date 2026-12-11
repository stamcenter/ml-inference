# FHE Benchmarking Suite — ML Inference: FHEON VGG-11 submission

A submission for the [HomomorphicEncryption.org](https://www.HomomorphicEncryption.org)
`ml-inference` benchmark (`--dataset cifar10`), built on [FHEON](https://fheon.pqcsecure.org/) and
[OpenFHE](https://github.com/openfheorg/openfhe-development) (CKKS). The submission lives under
[`submissions/cifar10/`](submissions/cifar10/).

The model is a VGG-11 network, eight convolutions (16 to 128 channels) with average pooling and
three fully connected layers, with degree-119 Chebyshev ReLUs. It is evaluated with the FHEON
channel-diagonal primitives and 13 CKKS bootstrappings per image at 128-bit security (`HEORG24_128`).

- Design, parameters and security:
  [submissions/cifar10/docs/README.md](submissions/cifar10/docs/README.md)
- Upstream harness documentation:
  [fhe-benchmarking/ml-inference](https://github.com/fhe-benchmarking/ml-inference)

## Running the submission

```console
python -m venv bmenv
source ./bmenv/bin/activate
pip install -r requirements.txt

python3 harness/run_submission.py <size> --dataset cifar10 --model vgg11 --num_runs 3
```

`<size>` is 0 (single), 1 (small), 2 (medium) or 3 (large). The harness builds OpenFHE
(`scripts/get_openfhe.sh`), LibTorch and the submission on the first run.

## Benchmark results

Measured on CPU, running `python3 harness/run_submission.py <size> --dataset cifar10 --model vgg11 --num_runs 3`.
The values are the averages of the three runs under [`measurements/cifar10/`](measurements/cifar10/).

| | size 0 (1) | size 1 (100) |
| --- | --- | --- |
| Harness `Key Generation` | 259.50 s | 31.20 s |
| Harness `Encrypted model preprocessing` | 0.108 s | 0.016 s |
| Harness `Input encryption` | 0.31 s | 4.30 s |
| Harness `Encrypted computation` | 207.22 s | 13336.75 s |
| └─ per image | **207.22 s** | **133.37 s** |
| Harness `Result decryption` | 0.35 s | 7.71 s |
| Public + evaluation keys | 65.7G | 43.9G |
| Encrypted input | 13.0M | 1.3G |
| Encrypted results | 3.0M | 300.2M |
| **Accuracy** | n/a | **0.88** |
| Harness plaintext model | n/a | 0.93 |

`Encrypted computation` is the number the benchmark scores; the per-image row divides it by the
number of images.

## License

The repository is Apache-2.0; see [LICENSE.md](LICENSE.md).
