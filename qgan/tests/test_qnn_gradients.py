import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from qgan_v2.execution.backend import create_noiseless_backend, create_sim_estimator
from qgan_v2.models.qnn import generate_train_qnns, get_gradient_method, get_observables


def test_parameter_shift_handles_identical_real_circuits():
    backend = create_noiseless_backend({'shots': None, 'max_parallel_threads': 1})
    estimator = create_sim_estimator(backend)
    gradient = get_gradient_method('PSR', estimator, seed=0)
    observable = get_observables(1)[0]

    fake = QuantumCircuit(1)
    fake.ry(Parameter('θ_g[0]'), 0)
    fake.ry(Parameter('θ_d[0]'), 0)
    real = QuantumCircuit(1)
    real.ry(0.2, 0)
    real.ry(Parameter('θ_d[0]'), 0)
    _, _, real_qnns = generate_train_qnns(
        [real, real.copy()], fake, [[observable], [observable]], [observable], gradient, estimator,
    )

    # Each QNN renames its weights independently, even for identical circuits.
    for qnn in real_qnns:
        _, weight_gradient = qnn.backward(None, np.array([0.3]))
        np.testing.assert_allclose(weight_gradient, [[[-np.sin(0.5)]]], atol=1e-10)
