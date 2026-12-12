# Neuromorphic Crossbar Array Simulation
## CS 441/541 Classical AI - Final Project
Christopher Gowdy, Felipe Sanchez, Grant Conklin, Kaevin Barta, and Keita Bacon

**[Link to the Full Paper](Final_Report.pdf)**


## Purpose
This project investigates neural network inference using a resistor based differential crossbar array simulated in LTspice. A trained neural network's weights are mapped to conductance values in the crossbar, allowing analog vector matrix multiplication to perform classification on digits 0-5.

The project implements an ideal crossbar, and is then extended to investigate non-idealities of device variability and parasitic wire resistance.

## Repository Structure
```text
├── results/                               # Generated visual plots and figures (.png)
├── simulation/                            # Simulation outputs and accuracy benchmarks (.csv)
├── spiceSims/                             # SPICE circuit simulation files
│   ├── LTSpiceFiles/                      # Generated LTspice schematics (.asc) and databases (.db) per digit
│   ├── negativesIncluded/                 # Crossbar generator scripts supporting negative weights
│   ├── positiveOnly/                      # Crossbar generator scripts restricted to positive-only weights
│   ├── generate_mnist_crossbar.py         # Main script to map MNIST weights to crossbar arrays
│   └── generate_mnist_parasitic_wires.py  # Adds wire parasitics/resistance modeling to circuits
├── training/                              # Neural network training and weight extraction
│   ├── mnist_data/                        # Raw MNIST dataset files
│   ├── toyDataset.py                      # Dataset loader and preprocessing
│   ├── train_net.py                       # Neural network training script
│   └── trained_weights.npy                # Exported weight matrices
├── .gitignore
├── Final_Report.pdf                       # Finalized project write-up
├── LICENSE
└── README.md
```


## Dataset
The dataset is the MNIST handwritten digit dataset filtered to digits 0 through 5. Each image is downsampled from 28x28 to 8x8 pixels using Lanczos resampling, resulting in 64 input features normalized to the range [0,1]. The training set contains 200 samples per class with a separate test dataset for evaluating generalization.


## Neural Network Training
Classification is done using a single-layer linear neural network with 64 input features, 6 output features, and no bias term. Implemented in PyTorch, the model is trained for 2,000 epochs using Stochastic Gradient Descent with a learning rate of 0.1 and cross-entropy loss. Trained weights are exported to a NumPy array for crossbar mapping


## Crossbar Mapping
To represent both positive and negative synaptic weights in analog hardware, trained weights are mapped onto a differential resistor crossbar with separate positive and negative conductance branches. Global weight normalization scales the weights to a maximum conductance of 1 mS, and pixel inputs are scaled to a maximum voltage of 0.1 V. During inference, the predicted digit is determined by the output column with the largest differential output current.


## SPICE Simulation
Python scripts load the exported weight matrix to map conductance values onto the crossbar. Normalized test images are converted into input voltages and written to generated LTspice schematic files (```.asc ```). LTspice then executes the schematics in batch-mode through Python. Output currents are extracted automatically from simulation log files, and differential outputs are parsed to determine the predicted digit. Classification accuracy is calculated automatically across test samples.


## Baseline and Ideal Crossbar Results

### Overall Accuracy
| Evaluation Method | Sample Size | Accuracy |
| :--- | :---: | :---: |
| **Digital Network (Training)** | 1,200 | ~92.00% |
| **Digital Network (Test)** | 6,031 | **93.37%** |
| **Ideal LTspice Crossbar** | 500 | **92.00%** (460 / 500) |

*Note: Ideal SPICE output currents were verified against analytical Python calculations prior to full-batch evaluation.*

### Per-Digit Digital Inference
| Digit | 0 | 1 | 2 | 3 | 4 | 5 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Accuracy** | 97.65% | 97.97% | 91.76% | 87.52% | 95.82% | 88.57% |


## Non-Ideal Behavior Experiments
To evaluate analog robustness under physical constraints, parasitic interconnect resistance and device-level conductance variability are applied to the ideal crossbar model individually and then tested for accuracy degradation. Python scripts automate the simulation trials and statistical accuracy comparisons.


### Device Variability
Small device-level mismatches can have a big impact on the network's weights. To model and test this behavior, a small value is drawn using Normal distribution scaled by the standard deviation. The drawn number is then added to 1 and multiplied by the ideal conductance. This gives us a non-ideal mapping.
```python
rng = np.random.default_rng(42)

variability = 0.10  # 10% 

epsilon = rng.normal(0, variability)

actual_conductance = ideal_conductance * (1 + epsilon)
```

### Parasitic Wire Resistance
In physical crossbar arrays, metal interconnects exhibit resistance that causes cumulative IR voltage drops along each column as current flows towards the sensors. To model this behavior, series resistors are inserted between adjacent crosspoint taps in the generated LTspice schematics. They are evaluated across resistances of `0 Ω`, `0.25 Ω`, `0.5 Ω`, `1 Ω`, and `2 Ω` to measure signal degradation and classification accuracy drop.


## Requirements
- Python
- NumPy
- PyTorch
- Torchvision
- Pillow
- LTspice


## Reproduction
1. Download the filtered MNIST data
   - ```toyDataset.py```
2. Train the neural network
   - ```train_net.py ```
3. Run both the ideal crossbar and non-ideal device variability simulations
   - ```generate_mnist_crossbar.py```
4. Run the non-ideal parasitic wires simulation
   - ```generate_mnist_parasitic_wires.py```
