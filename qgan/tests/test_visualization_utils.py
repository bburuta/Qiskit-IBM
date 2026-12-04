import numpy as np
import pytest
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit

from qgan_v2.circuits.encoding import generate_ang_circuit
from qgan_v2.visualization import utils
from qgan_v2.visualization.utils import _amplitude_probabilities_to_pixels


def test_amplitude_probabilities_are_converted_back_to_unit_pixel_range():
    probabilities = np.array([0.0, 0.1, 0.4, 0.5])

    pixels = _amplitude_probabilities_to_pixels(probabilities, intensity_power=1)

    np.testing.assert_allclose(pixels, [0.0, 0.2, 0.8, 1.0])


def test_amplitude_probability_conversion_undoes_contrast_power():
    original_pixels = np.array([0.0, 0.25, 0.5, 1.0])
    weights = original_pixels**2
    probabilities = weights / weights.sum()

    pixels = _amplitude_probabilities_to_pixels(probabilities, intensity_power=2)

    np.testing.assert_allclose(pixels, original_pixels)


def test_amplitude_probability_conversion_handles_all_zero_values():
    pixels = _amplitude_probabilities_to_pixels(np.zeros(4), intensity_power=1)

    np.testing.assert_array_equal(pixels, np.zeros(4))


def test_angle_probability_plot_uses_encoded_pixels(monkeypatch):
    probabilities = []
    monkeypatch.setattr(
        utils, 'get_gen_params',
        lambda params: [(name, np.array([])) for name in ['Initial', 'Last', 'Best']],
    )
    monkeypatch.setattr(
        utils, 'get_randomized_generator', lambda run: (QuantumCircuit(2), np.array([])),
    )
    monkeypatch.setattr(
        utils, 'plot_histogram', lambda values, **kwargs: probabilities.append(values),
    )
    monkeypatch.setattr(plt, 'show', lambda: None)
    run = {
        'config': {'encoding': {'type': 'angle'}},
        'params': object(),
        'X': np.array([[[0.0, 1.0]]]),
        'real_circuits': [generate_ang_circuit(2)],
    }
    utils.show_generated_probabilities(run, {'draw_results': True, 'draw_probs': True})
    figure = plt.gcf()
    try:
        # Black on qubit 0 and white on qubit 1 encode the basis state |10>.
        assert probabilities[-1].get('10', 0) == pytest.approx(1.0, abs=1e-12)
    finally:
        plt.close(figure)


@pytest.mark.parametrize('legacy', [False, True])
def test_image_plots_preserve_pixel_brightness(legacy, monkeypatch):
    generated = np.full((2, 2), 0.6)
    target = np.full((2, 2), 0.4)
    titles = ['Generated', 'Target']
    monkeypatch.setattr(plt, 'show', lambda: None)
    if legacy:
        utils.show_result_images([generated, target], titles)
        figure = plt.gcf()
    else:
        figure, _ = utils._plot_output_panels({}, [generated], target, titles)
    try:
        for axis, pixels in zip(figure.axes, [generated, target]):
            assert axis.images[0].get_clim() == (0.0, 1.0)
            np.testing.assert_array_equal(axis.images[0].get_array(), pixels)
    finally:
        plt.close(figure)
