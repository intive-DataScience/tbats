import pytest
import numpy as np

import tbats.error as error
from tbats import BATS


class TestBATS(object):

    def test_input_validation(self):
        estimator = BATS()
        with pytest.raises(error.InputArgsException):
            estimator.fit([])
        with pytest.raises(error.InputArgsException):
            estimator.fit('string')

    def test_seasonal_periods_input_validation(self):
        with pytest.warns(error.InputArgsWarning):
            BATS(seasonal_periods=[1, 3])
        with pytest.warns(error.InputArgsWarning):
            BATS(seasonal_periods=[0, 3])

    def test_get_params(self):
        params = BATS(use_trend=True, show_warnings=False, n_jobs=1, multiprocessing_start_method='fork').get_params()
        assert params['use_trend'] is True
        assert params['show_warnings'] is False
        assert params['n_jobs'] == 1
        assert params['multiprocessing_start_method'] == 'fork'

    def test_constant_model(self):
        y = [2.9] * 20
        estimator = BATS()
        model = estimator.fit(y)
        assert np.allclose([0.0] * len(y), model.resid)
        assert np.allclose(y, model.y_hat)
        assert np.allclose([2.9] * 5, model.forecast(steps=5))

    def test_constant_model_with_rounding_errors(self):
        y = [0.1 + 0.2, 0.3] * 10
        model = BATS().fit(y)
        assert np.allclose([0.3] * 5, model.forecast(steps=5))
        assert np.array_equal([0.0], [model.params.alpha])

    @pytest.mark.parametrize(
        "start, step",
        [
            [10000000.0, 1.0],  # a slow counter, changes are small in comparison to its value
            [5e-9, 1e-10],  # all values are small
        ]
    )
    def test_small_changes_are_not_a_constant_model(self, start, step):
        y = start + step * np.arange(0, 33)
        estimator = BATS(use_box_cox=False, use_arma_errors=False, n_jobs=1)
        model = estimator.fit(y[:30])
        assert np.allclose(y[30:], model.forecast(steps=3), rtol=0, atol=step / 100)

    def test_fit_only_alpha(self):
        alpha = 0.8
        np.random.seed(333)
        T = 200

        l = 1
        y = [0] * T
        for t in range(0, T):
            d = np.random.normal()
            y[t] = l + d
            l = l + alpha * d

        # pytest does not work well with spawn multiprocessing method
        # https://github.com/pytest-dev/pytest/issues/958
        estimator = BATS(multiprocessing_start_method='fork')
        model = estimator.fit(y)
        assert np.isclose(alpha, model.params.alpha, atol=0.1)
