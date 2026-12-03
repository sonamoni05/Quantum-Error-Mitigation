import os
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_aer.noise import ReadoutError, depolarizing_error
import numpy as np
import matplotlib.pyplot as plt

shots = 1000
repetitions = 5
states = ["00", "01", "10", "11"]
reference = np.array([0.5, 0, 0, 0.5])

# 1. Bell-state circuit
qc = QuantumCircuit(2, 2)
qc.h(0)
qc.cx(0, 1)
qc.measure([0, 1], [0, 1])

# 2. Noise models
gate_noise = NoiseModel()

gate_noise.add_all_qubit_quantum_error(
    depolarizing_error(0.05, 1), ["h"]
)

gate_noise.add_all_qubit_quantum_error(
    depolarizing_error(0.10, 2), ["cx"]
)

noise_model = NoiseModel()

noise_model.add_all_qubit_quantum_error(
    depolarizing_error(0.05, 1), ["h"]
)

noise_model.add_all_qubit_quantum_error(
    depolarizing_error(0.10, 2), ["cx"]
)

noise_model.add_all_qubit_readout_error(
    ReadoutError([
        [0.90, 0.10],
        [0.08, 0.92]
    ])
)

ideal_sim = AerSimulator()
gate_sim = AerSimulator(noise_model=gate_noise)
noisy_sim = AerSimulator(noise_model=noise_model)
readout_noise = NoiseModel()

readout_noise.add_all_qubit_readout_error(
    ReadoutError([
        [0.90, 0.10],
        [0.08, 0.92]
    ])
)

calibration_sim = AerSimulator(
    noise_model=readout_noise
)

# 3. Probability calculation
def run_circuit(circuit, simulator, seed):
    compiled = transpile(
        circuit, simulator,
        optimization_level=0,
        seed_transpiler=42
    )

    counts = simulator.run(
        compiled,
        shots=shots,
        seed_simulator=seed
    ).result().get_counts()

    return np.array([
        counts.get(s, 0) / shots
        for s in states
    ])

def success(p):
    return (p[0] + p[3]) * 100

def tvd(p):
    return 0.5 * np.sum(
        np.abs(reference - p)
    )

# 4. Repeated benchmarking
results = {
    "Ideal": [],
    "Gate noise only": [],
    "Noisy": [],
    "Mitigated": []
}

for run in range(repetitions):

    seed = 1000 + run * 10

    ideal = run_circuit(
        qc, ideal_sim, seed
    )

    gate_only = run_circuit(
        qc, gate_sim, seed + 1
    )

    noisy = run_circuit(
        qc, noisy_sim, seed + 2
    )

    # Calibration matrix
    A = np.zeros((4, 4))

    for i, state in enumerate(states):

        cal = QuantumCircuit(2, 2)

        for qubit, bit in enumerate(state[::-1]):
            if bit == "1":
                cal.x(qubit)

        cal.measure([0, 1], [0, 1])
        A[:, i] = run_circuit(
        cal, calibration_sim, seed + 3 + i
        )

        
    # Measurement error mitigation
    mitigated = np.linalg.solve(A, noisy)

    mitigated = np.clip(mitigated, 0, None)
    mitigated = mitigated / mitigated.sum()

    results["Ideal"].append(ideal)
    results["Gate noise only"].append(gate_only)
    results["Noisy"].append(noisy)
    results["Mitigated"].append(mitigated)

    print("\nRun:", run + 1)

    print("Calibration Matrix:")
    print(np.round(A, 4))

    for name in results:
        p = results[name][-1]

        print(
            name,
            "Success:", round(success(p), 2),
            "% | TVD:", round(tvd(p), 4)
        )

# 5. Statistical analysis
labels = list(results.keys())

mean_probs = []
mean_success = []
std_success = []
mean_tvd = []
std_tvd = []

print("\n----- FINAL BENCHMARKING -----")

for name in labels:

    data = np.array(results[name])

    s = [success(p) for p in data]
    t = [tvd(p) for p in data]

    mean_probs.append(np.mean(data, axis=0))
    mean_success.append(np.mean(s))
    std_success.append(np.std(s, ddof=1))
    mean_tvd.append(np.mean(t))
    std_tvd.append(np.std(t, ddof=1))

    print("\n", name)
    print("Mean probabilities:",
          np.round(mean_probs[-1], 4))
    print("Mean success:",
          round(mean_success[-1], 2), "%")
    print("Success SD:",
          round(std_success[-1], 4))
    print("Mean TVD:",
          round(mean_tvd[-1], 4))
    print("TVD SD:",
          round(std_tvd[-1], 4))

improvement = mean_success[3] - mean_success[2]

reduction = (
    (mean_tvd[2] - mean_tvd[3])
    / mean_tvd[2] * 100
)

print("\nSuccess improvement:",
      round(improvement, 2),
      "percentage points")

print("TVD reduction:",
      round(reduction, 2), "%")

# 6. Graph 1: Probability distribution
x = np.arange(len(states))
width = 0.18

plt.figure(figsize=(9, 5))

for i, name in enumerate(labels):
    plt.bar(
        x + (i - 1.5) * width,
        mean_probs[i],
        width,
        label=name
    )

plt.xticks(x, states)
plt.xlabel("Quantum Measurement State")
plt.ylabel("Mean Probability")
plt.title("Bell-State Probability Distribution")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.expanduser("~/QuantumResults/Final_Probability.png"), dpi=300)
plt.close()

# 7. Graph 2: Success probability
plt.figure(figsize=(9, 5))

plt.bar(
    labels,
    mean_success,
    yerr=std_success,
    capsize=5
)

plt.ylabel("Mean Success Probability (%)")
plt.title("Success Probability Benchmarking")
plt.ylim(0, 110)
plt.tight_layout()
plt.savefig(os.path.expanduser("~/QuantumResults/Final_Success.png"), dpi=300)
plt.close()

# 8. Graph 3: TVD comparison
plt.figure(figsize=(9, 5))

plt.bar(
    labels,
    mean_tvd,
    yerr=std_tvd,
    capsize=5
)

plt.ylabel("Mean Total Variation Distance")
plt.title("Total Variation Distance Benchmarking")
plt.tight_layout()
plt.savefig(os.path.expanduser("~/QuantumResults/Final_TVD.png"), dpi=300)
plt.close()

print("\nAll three graphs saved successfully.")
