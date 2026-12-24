import numpy as np
import pytest

from tbats.tbats import Components, ModelParams


class TestTBATSModelParams(object):

    @pytest.mark.parametrize(
        "components, params, expected_gamma, expected_gamma_1, expected_gamma_2",
        [
            [  # no seasonal periods, empty gammas
                dict(),
                dict(alpha=1),
                [], [], [],
            ],
            [  # one seasonal period
                dict(seasonal_periods=[4.2]),
                dict(alpha=1, gamma_params=[0.5, 1.1]),
                [0.5, 1.1], [0.5], [1.1],
            ],
            [  # 3 periods, 3 coefs in each gamma vector
                dict(seasonal_periods=[3, 4, 5]),
                dict(alpha=1, gamma_params=[1.1, 1.2, 2.1, 2.2, 3.1, 3.2]),
                [1.1, 1.2, 2.1, 2.2, 3.1, 3.2], [1.1, 2.1, 3.1], [1.2, 2.2, 3.2],
            ],
            [  # should initialize gamma to zeros
                dict(seasonal_periods=[3, 4, 5]),
                dict(alpha=1, beta=0.2),
                [0.] * 6, [0., 0., 0.], [0., 0., 0.],
            ],
        ]
    )
    def test_gamma(self, components, params, expected_gamma, expected_gamma_1, expected_gamma_2):
        c = Components(**components)
        p = ModelParams(c, **params)

        assert np.array_equal(expected_gamma, p.gamma_params)
        assert np.array_equal(expected_gamma_1, p.gamma_1())
        assert np.array_equal(expected_gamma_2, p.gamma_2())

    def test_with_vector_values(self):
        # there are two gamma parameters for each seasonal period
        c = Components(use_trend=True, use_damped_trend=True, use_arma_errors=True, use_box_cox=True,
                       seasonal_periods=[7, 30], seasonal_harmonics=[2, 3], p=1, q=2)
        p = ModelParams(c, alpha=0.1, box_cox_lambda=1.4, beta=0.2, phi=0.3, gamma_params=[0.4, 0.5, 0.6, 0.7],
                        ar_coefs=[-0.3], ma_coefs=[-0.4, 0.8])
        v = p.to_vector()
        assert np.array_equal([0.1, 1.4, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, -0.3, -0.4, 0.8], v)

        p = ModelParams(c, alpha=0.9, box_cox_lambda=1.4)
        p = p.with_vector_values(v)
        assert np.array_equal([0.4, 0.5, 0.6, 0.7], p.gamma_params)
        assert np.array_equal([-0.3], p.ar_coefs)
        assert np.array_equal([-0.4, 0.8], p.ma_coefs)
