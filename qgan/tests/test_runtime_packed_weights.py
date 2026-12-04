"""Exercise real primitive execution across packed parameter lifecycle changes."""

import numpy as np
import pytest
import torch
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorEstimator
from qiskit.transpiler import PassManager
from qiskit_algorithms.gradients import ParamShiftEstimatorGradient

from qgan_v2.models.packed_circuits import (
    prepare_angle_disc_job,
    prepare_angle_real_job,
    prepare_direct_disc_job,
    prepare_gen_job,
)
from qgan_v2.models.runtime_packed import (
    AngleJoinedDiscriminator,
    DirectJoinedDiscriminator,
    Generator,
    SeparateDiscriminator,
)
from qgan_v2.training.data import initialize_model_params


KINDS = ('generator', 'separate_angle', 'separate_fixed', 'joined_direct', 'joined_angle')


def make_model(kind):
    estimator = StatevectorEstimator()
    gradient = ParamShiftEstimatorGradient(estimator)
    pm = PassManager()
    randomizer = QuantumCircuit(1)
    generator = QuantumCircuit(1)
    generator.ry(Parameter('θ_g[0]'), 0)
    discriminator = QuantumCircuit(1)
    discriminator.ry(Parameter('θ_d[0]'), 0)
    real = QuantumCircuit(1)
    real.ry(Parameter('θ_r[0]') if 'angle' in kind else 0.3, 0)
    gen_job = prepare_gen_job(randomizer, generator, discriminator, 2, pm)
    if kind == 'generator':
        return Generator(estimator, gradient, gen_job)
    if kind.startswith('separate'):
        real_job = prepare_angle_real_job(real, discriminator, 2, pm) if 'angle' in kind else None
        return SeparateDiscriminator(
            'angle' if 'angle' in kind else 'amplitude',
            estimator, gradient, pm, gen_job, real_job, discriminator, [real],
        )
    if kind == 'joined_direct':
        job = prepare_direct_disc_job(randomizer, generator, discriminator, real, pm)
        return DirectJoinedDiscriminator(estimator, gradient, [job])
    job = prepare_angle_disc_job(randomizer, generator, discriminator, real, 2, pm)
    return AngleJoinedDiscriminator(estimator, gradient, job)


def evaluate(model, kind):
    random_inputs = torch.empty((2, 0), dtype=model.weight.dtype)
    other_weights = np.array([0.4])
    if kind == 'generator':
        output, _ = model(random_inputs, other_weights)
        return output.detach().numpy()
    real_inputs = torch.tensor([[0.2], [0.6]]) if 'angle' in kind else torch.tensor([0, 0])
    real, fake, _, _ = model(real_inputs, random_inputs, other_weights)
    return torch.cat((real.reshape(-1), fake.reshape(-1))).detach().numpy()


def expected_output(model, kind):
    weight = model.weight.item()
    fake = np.cos(weight + 0.4)
    if kind == 'generator':
        return [fake, fake]
    if kind == 'separate_angle':
        return [np.cos(weight + 0.2), np.cos(weight + 0.6), fake, fake]
    if kind == 'separate_fixed':
        return [np.cos(weight + 0.3)] * 2 + [fake] * 2
    return [np.cos(weight + (0.2 if kind == 'joined_angle' else 0.3)), fake]


@pytest.mark.parametrize('kind', KINDS)
def test_packed_execution_follows_initialization_optimizer_and_checkpoint(kind, tmp_path):
    model = make_model(kind)
    np.random.seed(7)
    initialize_model_params(model, init_scale=0.5)
    initial_output = evaluate(model, kind)
    np.testing.assert_allclose(initial_output, expected_output(model, kind), atol=1e-7)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    updated_output = evaluate(model, kind)
    np.testing.assert_allclose(updated_output, expected_output(model, kind), atol=1e-7)
    assert not np.allclose(updated_output, initial_output)

    checkpoint = tmp_path / 'model.pth'
    torch.save(model.state_dict(), checkpoint)
    restored = make_model(kind)
    initialize_model_params(restored, init_scale=0.1)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    np.testing.assert_allclose(evaluate(restored, kind), updated_output, atol=1e-7)

    # Check weights after dtype conversion
    restored.float()
    np.testing.assert_allclose(evaluate(restored, kind), expected_output(restored, kind), atol=1e-6)
