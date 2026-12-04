"""Check real Aer batch results against independent exact statevectors."""

import numpy as np
import pytest
import torch
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from qgan_v2.models.qml_torch2 import AmpEvalBackend
from qgan_v2.models.qnn import prepare_eval_circuit_amp


@pytest.mark.parametrize('method', ['statevector', 'density_matrix'])
@pytest.mark.parametrize('bind_before_run', [False, True])
@pytest.mark.parametrize('randomized', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_amplitude_batch_matches_individual_samples_and_statevectors(
    method, bind_before_run, randomized, dtype,
):
    circuit = QuantumCircuit(2)
    generator_param = Parameter('θ_g[0]')
    circuit.ry(generator_param, 0)
    circuit.cx(0, 1)
    if randomized:
        random_param = Parameter('θ_r[0]')
        circuit.ry(random_param, 1)
        inputs = torch.tensor([[0.2], [1.1], [2.4]], dtype=dtype)
    else:
        inputs = torch.empty((3, 0), dtype=dtype)
    weights = torch.tensor([0.37], dtype=dtype)
    model = AmpEvalBackend(
        prepare_eval_circuit_amp(circuit.copy()),
        AerSimulator(method=method, max_parallel_threads=1),
        bind_before_run=bind_before_run,
    )

    batch = model(inputs, weights)
    assert batch.shape == (3, 4)
    assert batch.dtype == dtype
    assert batch.device == weights.device
    assert torch.all(batch >= 0)
    torch.testing.assert_close(batch.sum(dim=1), torch.ones(3, dtype=dtype))

    expected = []
    for row in inputs:
        bindings = {generator_param: weights[0].item()}
        if randomized:
            bindings[random_param] = row[0].item()
        expected.append(Statevector(circuit.assign_parameters(bindings)).probabilities())
    torch.testing.assert_close(batch, torch.tensor(np.asarray(expected), dtype=dtype))

    individual = torch.cat([model(row.unsqueeze(0), weights) for row in inputs])
    torch.testing.assert_close(batch, individual)
    if randomized:
        assert not torch.allclose(batch[0], batch[1])
