"""Angle image round-trips through encoding, evaluation, and plotting."""

import numpy as np
import pytest
import torch
from pathlib import Path
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qgan_v2.circuits.encoding import generate_ang_circuit
from qgan_v2.config.loader import load_config_file
from qgan_v2.datasets.images import image_to_angles, z_expectations_to_pixels
from qgan_v2.evaluation.torch_metrics import batch_evaluation, evaluate_gradient
from qgan_v2.execution.backend import create_backends, create_noiseless_backend, create_noisy_backend, create_sim_estimator
from qgan_v2.models.qml_torch2 import generate_eval_g, generate_eval_model, RealDiscriminatorAngle
from qgan_v2.models.qnn import compose_circuits, get_observables
from qgan_v2.visualization.utils import _generated_output


@pytest.mark.parametrize('pixels', [
    [[0.0, 0.2], [0.7, 1.0]],
    [[0.05, 0.17, 0.9], [0.42, 0.68, 0.5]],
])
def test_angle_encoder_maps_row_major_pixels_to_logical_qubits(pixels):
    image = np.asarray(pixels)
    circuit = generate_ang_circuit(image.size)
    circuit = circuit.assign_parameters(image_to_angles(image).flatten())
    state = Statevector(circuit)
    training_observable, observables = get_observables(image.size)
    assert training_observable.to_list() == [('Z' + 'I' * (image.size - 1), 1.0)]
    expectations = np.asarray([
        state.expectation_value(observable).real for observable in observables
    ])
    np.testing.assert_allclose(expectations, np.cos(np.pi * image.flatten()), atol=1e-12)
    decoded = z_expectations_to_pixels(expectations)
    np.testing.assert_allclose(decoded.reshape(image.shape), image, atol=1e-7)


@pytest.mark.parametrize('tensor', [False, True])
@pytest.mark.parametrize('single', [False, True])
def test_angle_decoder_preserves_shapes_precision_and_endpoints(tensor, single):
    for dtype in (np.float32, np.float64):
        pixels = np.array([[0, 0.2, 0.7, 1], [1, 0.9, 0.3, 0]], dtype=dtype)
        values = np.cos(np.pi * pixels)
        if single:
            values = values[0]
            pixels = pixels[0]
        if tensor:
            values = torch.from_numpy(values)
        decoded = z_expectations_to_pixels(values)
        assert decoded.shape == values.shape
        assert decoded.dtype == values.dtype
        if tensor:
            assert decoded.device == values.device
            decoded = decoded.numpy()
        np.testing.assert_allclose(decoded, pixels, atol=2e-7)
    overshoot = np.array([1 + 5e-7, -1 - 5e-7])
    decoded = z_expectations_to_pixels(torch.from_numpy(overshoot) if tensor else overshoot)
    np.testing.assert_allclose(decoded, [0, 1])


@pytest.mark.parametrize('layout', [None, [2, 0, 3, 1]])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_angle_evaluation_and_plotting_roundtrip_with_layout(layout, dtype, monkeypatch):
    pixels = torch.tensor([[0, 0.2, 0.7, 1], [1, 0.9, 0.3, 0]], dtype=dtype)
    generator = QuantumCircuit(4)
    for index, param in enumerate(ParameterVector('θ_g', 4)):
        generator.ry(param, index)
    # Exercise SWAP routing without changing the state
    generator.cx(0, 3)
    generator.cx(0, 3)
    randomized = compose_circuits(generate_ang_circuit(4), generator)
    weights = torch.tensor([0, 0.07, -0.04, 0], dtype=dtype)
    inputs = pixels * torch.pi - weights
    backend = create_noiseless_backend({'method': 'statevector', 'shots': None, 'max_parallel_threads': 1})
    pm = generate_preset_pass_manager(
        basis_gates=['ry', 'cx'], optimization_level=0, initial_layout=layout,
        coupling_map=[[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]],
        routing_method='basic', seed_transpiler=0,
    )
    estimator = create_sim_estimator(backend)
    qnn = generate_eval_model('angle', randomized, get_observables(4)[1], estimator, pm)
    eval_g = generate_eval_g('angle', qnn, backend, {})
    with torch.no_grad():
        decoded = eval_g(inputs, weights)
        # Discriminator outputs remain raw expectations
        raw = RealDiscriminatorAngle(qnn)(inputs, weights)
        torch.testing.assert_close(raw, torch.cos(torch.pi * pixels).to(raw), atol=2e-6, rtol=0)
        assert decoded.dtype == dtype
        torch.testing.assert_close(decoded, pixels, atol=2e-4, rtol=0)
        torch.testing.assert_close(eval_g(inputs[:1], weights), pixels[:1], atol=2e-4, rtol=0)

    run = {'config': {'encoding': {'type': 'angle'}}, 'generator_circuit': generator,
           'X': pixels.numpy().reshape(2, 2, 2)}
    for index in range(2):
        plotted = _generated_output(run, randomized, inputs[index].numpy(), weights.numpy())
        np.testing.assert_allclose(plotted, pixels[index].numpy().reshape(2, 2), atol=2e-4)
        np.testing.assert_allclose(plotted.flatten(), decoded[index].numpy(), atol=2e-4)

    monkeypatch.setattr('qgan_v2.evaluation.torch_metrics.generate_random_input', lambda *args: inputs)
    score = batch_evaluation('gradient', 1, eval_g, 2, 4, torch.device('cpu'), dtype, eval_weights=weights)
    assert score == pytest.approx(evaluate_gradient(pixels), abs=2e-4)


def test_backend_factory_uses_exact_precision_for_noiseless_execution():
    battery = Path(__file__).resolve().parents[1] / 'configs/batteries/test/test_cpu.yaml'
    config = load_config_file(battery)['default_config_values']
    config['backend']['save_backend_file'] = False
    config['backend']['simulator']['max_parallel_threads'] = 1
    session, _, train_estimator, _, _, estimator, _ = create_backends(config, save_real_backend_info=False)
    assert session is None
    assert train_estimator.options.default_precision == 0.0
    assert estimator.options.default_precision == 0.0


@pytest.mark.parametrize('shots', [None, 128])
@pytest.mark.parametrize('noisy', [False, True])
def test_simulator_keeps_configured_shots(shots, noisy):
    from qiskit_aer.noise import NoiseModel

    options = {'method': 'statevector', 'shots': shots}
    if noisy:
        backend = create_noisy_backend(options, {'noise_model': NoiseModel()}, 'noise_model')
    else:
        backend = create_noiseless_backend(options)
    assert backend.options.shots == shots
    expected_precision = 0.0 if shots is None else 1 / np.sqrt(shots)
    assert create_sim_estimator(backend).options.default_precision == expected_precision
