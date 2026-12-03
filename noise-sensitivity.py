import os
import numpy as np
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    depolarizing_error,
    ReadoutError
)

# Experimental settings
shots = 1000
repeats = 5
states = ["00", "01", "10", "11"]
noise_levels = [0, 0.05, 0.10, 0.15, 0.20, 0.25]

# Bell-state circuit
qc = QuantumCircuit(2, 2)
qc.h(0)
qc.cx(0, 1)
qc.measure([0, 1], [0, 1])

def run_circuit(circuit, simulator, seed):
    compiled = transpile(
        circuit, simulator,
        seed_transpiler=seed
    )

    result = simulator.run(
        compiled,
        shots=shots,
        seed_simulator=seed
    ).result()

    counts = result.get_counts()

    return np.array([
        counts.get(s, 0) / shots
        for s in states
    ])

def success(p):
    return (p[0] + p[3]) * 100

ideal_means = []
noisy_means = []
mitigated_means = []

noisy_sd = []
mitigated_sd = []

ideal_sim = AerSimulator()

# Noise sensitivity experiment
for rate in noise_levels:

    noise_model = NoiseModel()

    noise_model.add_all_qubit_quantum_error(
        depolarizing_error(0.05, 1), ["h"]
    )

    noise_model.add_all_qubit_quantum_error(
        depolarizing_error(0.10, 2), ["cx"]
    )

    readout = ReadoutError([
        [1 - rate, rate],
        [rate, 1 - rate]
    ])

    noise_model.add_all_qubit_readout_error(
        readout
    )

    noisy_sim = AerSimulator(
        noise_model=noise_model
    )

    # Readout-only calibration
    calibration_noise = NoiseModel()

    calibration_noise.add_all_qubit_readout_error(
        readout
    )

    calibration_sim = AerSimulator(
        noise_model=calibration_noise
    )

    ideal_runs = []
    noisy_runs = []
    mitigated_runs = []

    for r in range(repeats):

        seed = 100 + r * 10

        ideal = run_circuit(
            qc, ideal_sim, seed
        )

        noisy = run_circuit(
            qc, noisy_sim, seed + 1
        )

        A = np.zeros((4, 4))

        for i, state in enumerate(states):

            cal = QuantumCircuit(2, 2)

            for qubit, bit in enumerate(state[::-1]):
                if bit == "1":
                    cal.x(qubit)

            cal.measure([0, 1], [0, 1])

            A[:, i] = run_circuit(
                cal, calibration_sim, seed + 2 + i
            )

        # Calibration matrix inversion
        mitigated = np.linalg.solve(A, noisy)

        mitigated = np.clip(mitigated, 0, None)
        mitigated = mitigated / mitigated.sum()

        ideal_runs.append(success(ideal))
        noisy_runs.append(success(noisy))
        mitigated_runs.append(success(mitigated))

    ideal_means.append(np.mean(ideal_runs))
    noisy_means.append(np.mean(noisy_runs))
    mitigated_means.append(np.mean(mitigated_runs))

    noisy_sd.append(np.std(noisy_runs, ddof=1))
    mitigated_sd.append(
        np.std(mitigated_runs, ddof=1)
    )

    print("\nReadout Noise:", rate * 100, "%")
    print("Ideal:", round(ideal_means[-1], 2), "%")
    print("Noisy:", round(noisy_means[-1], 2), "%")
    print("Mitigated:", round(mitigated_means[-1], 2), "%")

# Generate line graph
x = np.array(noise_levels) * 100

plt.figure(figsize=(9, 5))

plt.plot(
    x, ideal_means,
    marker="o",
    label="Ideal"
)

plt.errorbar(
    x, noisy_means,
    yerr=noisy_sd,
    marker="s",
    capsize=4,
    label="Unmitigated"
)

plt.errorbar(
    x, mitigated_means,
    yerr=mitigated_sd,
    marker="^",
    capsize=4,
    label="Mitigated"
)

plt.xlabel("Readout Error Rate (%)")
plt.ylabel("Mean Success Probability (%)")

plt.title(
    "Effect of Readout Noise on Error Mitigation"
)

plt.xticks(x)
plt.ylim(0, 105)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

# Save new graph separately
folder = os.path.expanduser("~/QuantumResults")
os.makedirs(folder, exist_ok=True)

plt.savefig(
    os.path.join(
        folder, "Final_Noise_Sensitivity.png"
    ),
    dpi=300
)

plt.close()

print("\nNoise sensitivity graph saved successfully.")