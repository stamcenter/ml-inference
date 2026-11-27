// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#ifndef MLP_FHEON_H_
#define MLP_FHEON_H_

#include "FHEONANNDiagonalController.h"
#include "FHEONHEController.h"
#include "openfhe.h"

using namespace std;
using namespace lbcrypto;

/** The MLP of FHEON with the diagonal primitives (HEDiagonalSingleModels/MLPDiagonal) */
using ANNController = ANNDiagonalController;

/** false: 128-bit security (HEORG24_128), true: performance-efficient parameters */
const bool performanceMode = false;
/** security level of the CKKS context in bits (0 = performance efficient), see FHEONHEController::HEConfig */
const int mlpSecurityLevel = performanceMode ? 0 : 128;

/** degree of the ReLU approximation: 6 levels at degree 59, 5 at 27 and 4 at 13. */
const int reluDegree = 27;
const int chebyshevLevels = (reluDegree > 27) ? 6 : (reluDegree > 13) ? 5 : 4;
/** fc1 + ReLU + fc2 + ReLU + fc3 */
const int circuitLevels = 3 + 2*chebyshevLevels;

/** 784 -> 128 -> 64 -> 10 */
const vector<int> channels = {784, 128, 64, 10};
/** log2 of the slots of the input ciphertext: the 784 pixels, rounded up to a power of two */
const int inputSlotsLog2 = 10;
/** slots of the input ciphertext of every layer (each layer outputs as many slots as it has diagonals) */
const vector<int> fcSlots = {1 << inputSlotsLog2, 128, 64};

/** FHEON log verbosity: 0 silent, 1 layer names, 2 timings and memory of every operation */
const int fheonVerboseLevel = 0;

/** sets the FHEON verbosity and starts the clock of the "Total" timings: call once at the start of each stage */
inline void mlp_init_fheon() {
    utils::verbose_level = fheonVerboseLevel;
    utils::program_start_time = std::chrono::steady_clock::now();
}

/** the key file of the rotation keys the client generates and the server loads */
const string mlpKeyFile = "mlp.bin";

/** level the input is encrypted at: the whole circuit ends with 3 towers */
int mlp_input_level(const CryptoContext<DCRTPoly> &context);

/** rotations of the three linear layers */
vector<int> mlp_rotation_keys(ANNController &fheonANNController);

/** the plaintext weights of the MLP, as trained (the CSV files of the weights folder) */
struct MLPWeights {
    vector<vector<double>> fc1Weight, fc2Weight, fc3Weight;
    vector<double> fc1Bias, fc2Bias, fc3Bias;
};

/** the network with its weights encoded once for all the images */
class MLP {
public:
    MLP(FHEONHEController &fheonHEController, ANNController &fheonANNController, MLPWeights weights);
    /** encrypted inference of one image, without decryption: the 10 logits in the first slots */
    Ctext infer(const Ctext &encryptedImage);

private:
    FHEONHEController &fheonHEController;
    ANNController &fheonANNController;
    vector<Ptext> fc1Weights, fc2Weights, fc3Weights;
    Ptext fc1Bias, fc2Bias, fc3Bias;
};

#endif // ifndef MLP_FHEON_H_
