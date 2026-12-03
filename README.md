# Quantum Error Mitigation

## Project Overview
This research evaluates the effectiveness of measurement error mitigation using calibration matrix inversion in a two-qubit Bell-state circuit under simulated NISQ conditions.

## Software and Tools
- Python 3.10.5
- Qiskit 1.4.2
- Qiskit Aer 0.15.1
- NumPy 2.2.6
- Matplotlib 3.10.9

## Source Code
- final-benchmarking.py: Compares ideal, gate-noise-only, noisy and mitigated results.
- noise-sensitivity.py: Evaluates mitigation performance under different readout error rates.

## Installation
pip install qiskit==1.4.2 qiskit-aer==0.15.1 numpy==2.2.6 matplotlib==3.10.9

## Execution
Run the following commands:

python final-benchmarking.py

python noise-sensitivity.py

## Evaluation Metrics
- Success Probability
- Total Variation Distance (TVD)
- Standard Deviation

## Dataset
No external dataset is required. Measurement data are generated through quantum circuit simulations.

## Key Results
Measurement error mitigation improved mean success probability from 80.26% to 94.33% and reduced TVD by approximately 71.29% under the tested simulation conditions.
