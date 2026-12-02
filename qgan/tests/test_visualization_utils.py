import numpy as np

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
