import pathlib
import pickle

import numpy as np
import pytest
import torch
import veccs.orderings

import batram.legmods as legmods
from batram.legacy import fit_map
from batram.legmods import (
    AugmentData,
    Data,
    Nugget,
    OldTransportMapKernel,
    SimpleTM,
    TransportMapKernel,
)

from . import find_nn_l2


@pytest.fixture
def simple_data() -> Data:
    test_folder = pathlib.Path(__file__).parent
    data_fp = test_folder.joinpath("data/simple_data.pkl")
    with open(data_fp, "rb") as fh:
        pickled_data: dict[str, np.ndarray] = pickle.load(fh)

    # data is ordered
    locs = pickled_data["locations"]
    obs = torch.as_tensor(pickled_data["observations"])

    max_size_cs = 30
    nn = find_nn_l2(locs, max_size_cs)

    data = Data.new(torch.as_tensor(locs), obs, torch.as_tensor(nn))
    return data


def test_create_data() -> None:
    response = torch.linspace(0, 0.5, 6).reshape(2, 3)  # 2 replicates, 3 locations
    locations = torch.linspace(0, 1, 6).reshape(3, 2)
    cond_set = torch.tensor([[-1, -1], [0, -1], [1, 0]])

    data = Data.new(locations, response, cond_set)

    augment_response = torch.tensor(
        [
            [
                [0.0000, torch.nan, torch.nan],
                [0.1000, 0.0000, torch.nan],
                [0.2000, 0.1000, 0.0000],
            ],
            [
                [0.3000, torch.nan, torch.nan],
                [0.4000, 0.3000, torch.nan],
                [0.5000, 0.4000, 0.3000],
            ],
        ]
    )

    assert torch.allclose(data.augmented_response, augment_response, equal_nan=True)


def test_legmods_intlik_simple_data(simple_data: Data) -> None:
    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )

    tm = SimpleTM(simple_data, theta_init, False, smooth=1.5, nug_mult=4.0)

    with torch.no_grad():
        intlik: float = float(tm(None))
    assert intlik == pytest.approx(-128.11582946777344, rel=1e-3)


def test_legmods__intlik_mini_batch_simple_data(simple_data: Data) -> None:
    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )

    tm = SimpleTM(simple_data, theta_init, False, smooth=1.5, nug_mult=4.0)

    with torch.no_grad():
        idx = torch.arange(simple_data.response.shape[1]).flip(0)
        intlik: float = float(tm(idx))
    assert intlik == pytest.approx(-128.11582946777344, rel=1e-3)


def test_legmods_cond_samp_bayes(simple_data: Data) -> None:
    torch.manual_seed(0)
    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )

    tm = SimpleTM(simple_data, theta_init, False, smooth=1.5, nug_mult=4.0)

    with torch.no_grad():
        torch.manual_seed(123)
        sample = tm.cond_sample()
        sample_abs_sum = sample.abs().sum()

    # NOTE: This is just a fingerprint. It can change if the implementation
    # changes. It can also change if the data (from the `simple_data` fixture) or
    # RNG changes.
    assert sample_abs_sum == pytest.approx(56.2531)


def test_legmods_cond_samp_multi_samples(simple_data: Data) -> None:
    tm = SimpleTM(simple_data)
    with torch.no_grad():
        sample = tm.cond_sample(num_samples=10)
    assert sample.shape == (10, simple_data.response.shape[1])


def test_legmods_score(simple_data: Data) -> None:
    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )

    tm = SimpleTM(simple_data, theta_init, False, smooth=1.5, nug_mult=4.0)
    with torch.no_grad():
        score = tm.score(simple_data.response[0, :])

    assert score == pytest.approx(-49.6071, abs=1e-3)


def test_legmods_score_with_xfix(simple_data: Data) -> None:
    tm = SimpleTM(simple_data)
    x_fix = simple_data.response[0, :]
    with torch.no_grad():
        score = tm.score(simple_data.response[0, :], x_fix)
    assert score == pytest.approx(0.0, 1e-5)


def test_legmods_score_last_index(simple_data: Data) -> None:
    tm = SimpleTM(simple_data)
    last_index = 50
    obs = simple_data.response[0, :]
    with torch.no_grad():
        score = tm.score(obs, last_ind=last_index)
    assert score == pytest.approx(-31.9104, 1e-5)


def test_legmods_score_xfix_greater_than_last_ind(simple_data: Data) -> None:
    tm = SimpleTM(simple_data)
    last_index = 5
    obs = simple_data.response[0, :]
    x_fix = simple_data.response[1, :6]
    with torch.no_grad(), pytest.raises(ValueError):
        tm.score(obs, x_fix, last_ind=last_index)


def test_legmods_prediction_uses_learned_m(simple_data: Data) -> None:
    # sanity check that prediction and evaluation use the learned m
    # rather than the size of the stored conditioning sets
    # dropping extra neighbors from the stored conditioning sets shouldn't
    # change the scores, map, or map inverse

    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )

    tm = SimpleTM(simple_data, theta_init, False, smooth=1.5, nug_mult=4.0)
    max_m = simple_data.conditioning_sets.shape[1]
    m = int(tm.kernel._determine_m(max_m))
    assert m < max_m  # otherwise this test is vacuous

    data_m = Data.new(
        simple_data.locs,
        simple_data.response,
        simple_data.conditioning_sets[:, :m],
    )
    tm_m = SimpleTM(data_m, theta_init, False, smooth=1.5, nug_mult=4.0)

    obs = simple_data.response[:2, :]
    gen = torch.Generator().manual_seed(0)
    z = torch.randn(obs.shape, generator=gen, dtype=obs.dtype)
    with torch.no_grad():
        # the truncated model is the same model: same m, same training loss
        assert int(tm_m.kernel._determine_m(m)) == m
        assert torch.allclose(tm(), tm_m())

        # scores should be the same
        assert torch.allclose(tm.score(obs[0]), tm_m.score(obs[0]))

        # the map and its log-determinants should be the same
        z_full, logdet_full = tm.map_and_logdet(obs)
        z_m, logdet_m = tm_m.map_and_logdet(obs)
        assert torch.allclose(z_full, z_m)
        assert torch.allclose(logdet_full, logdet_m)

        # inverse map should be the same
        x_full = tm.inverse_map(z, sample_nugget=False)
        x_m = tm_m.inverse_map(z, sample_nugget=False)
        assert torch.allclose(x_full, x_m)


def test_legmods_lazy_data_trains_like_materialized(simple_data: Data) -> None:
    # the lazy augmented response gives the same losses and gradients as the
    # materialized one, so fitting with it gives the same result

    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )
    lazy_data = Data.new(
        simple_data.locs,
        simple_data.response,
        simple_data.conditioning_sets,
        lazy=True,
    )

    tm = SimpleTM(simple_data, theta_init.clone(), False, smooth=1.5, nug_mult=4.0)
    tm_lazy = SimpleTM(lazy_data, theta_init.clone(), False, smooth=1.5, nug_mult=4.0)

    nlocs = simple_data.response.shape[1]
    for batch_idx in [None, torch.arange(0, nlocs, 3)]:
        loss = tm(batch_idx)
        loss.backward()
        loss_lazy = tm_lazy(batch_idx)
        loss_lazy.backward()
        assert torch.allclose(loss, loss_lazy)
        for p, p_lazy in zip(tm.parameters(), tm_lazy.parameters()):
            # gpytorch's own lengthscale is not used and has no gradient
            if p.grad is not None:
                assert p_lazy.grad is not None
                assert torch.allclose(p.grad, p_lazy.grad)
        tm.zero_grad()
        tm_lazy.zero_grad()

    # fit() records the loss on all locations block-wise
    with torch.no_grad():
        assert tm_lazy._full_loss(block_size=7) == pytest.approx(float(tm()), rel=1e-6)

    torch.manual_seed(0)
    res = tm.fit(20, 0.1, batch_size=50, silent=True)
    torch.manual_seed(0)
    res_lazy = tm_lazy.fit(20, 0.1, batch_size=50, silent=True)
    assert np.allclose(res.losses, res_lazy.losses)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("block_size", [1, 7])
def test_legmods_blocked_score_matches_unblocked(
    simple_data: Data, block_size: int, lazy: bool
) -> None:
    # computing the kernel for a few locations at a time does not change the scores
    # (up to float32 rounding)

    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )
    nlocs = simple_data.response.shape[1]
    data = Data.new(
        simple_data.locs,
        simple_data.response,
        simple_data.conditioning_sets,
        lazy=lazy,
    )

    tm = SimpleTM(simple_data, theta_init, False, smooth=1.5, nug_mult=4.0)
    tm_blocked = SimpleTM(data, theta_init, False, smooth=1.5, nug_mult=4.0)

    obs = simple_data.response[:3, :]
    x_fix = simple_data.response[0, :5]
    with torch.no_grad():
        lp = tm.log_prob_contributions(obs, block_size=nlocs)
        lp_blocked = tm_blocked.log_prob_contributions(obs, block_size=block_size)
        assert torch.allclose(lp, lp_blocked, atol=1e-5)

        score = tm.score(obs[1], x_fix, last_ind=50, block_size=nlocs)
        score_blocked = tm_blocked.score(
            obs[1], x_fix, last_ind=50, block_size=block_size
        )
        assert torch.allclose(score, score_blocked, atol=1e-5)


@pytest.mark.parametrize("block_size", [1, 7])
def test_legmods_blocked_cond_sample_matches_unblocked(
    simple_data: Data, block_size: int
) -> None:
    # computing the kernel for a few locations at a time does not change the samples
    # (up to float32 rounding)

    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )
    nlocs = simple_data.response.shape[1]
    tm = SimpleTM(simple_data, theta_init, False, smooth=1.5, nug_mult=4.0)
    x_fix = simple_data.response[0, :5]

    with torch.no_grad():
        torch.manual_seed(123)
        sample = tm.cond_sample(x_fix, num_samples=3, block_size=nlocs)
        torch.manual_seed(123)
        sample_blocked = tm.cond_sample(x_fix, num_samples=3, block_size=block_size)
    assert torch.allclose(sample, sample_blocked, atol=1e-5)


def test_legmods_nugget_mean(simple_data: Data) -> None:
    augdata = AugmentData()(simple_data)
    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )

    nugget = legmods.Nugget(theta_init[:2])

    n_locs = augdata.scales.numel()
    legacy_nugget = fit_map.nug_fun(torch.arange(n_locs), theta_init, augdata.scales)
    new_nugget = nugget(augdata).squeeze()
    assert torch.allclose(new_nugget, legacy_nugget)


def test_kernel_equiv(simple_data: Data) -> None:
    augdata = legmods.AugmentData()(simple_data, None)

    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )

    theta = legmods.ParameterBox(theta_init)
    nugget = Nugget(theta_init[:2])
    kernel = OldTransportMapKernel(theta, fix_m=simple_data.conditioning_sets.shape[1])

    with torch.no_grad():
        # Currently equiv to calling the following:
        #   new = kernel(augdata, new_method = True)
        #   old = kernel(augdata, new_method = False)
        # This implementation runs ~32x faster than the legacy method
        nugget_mean = nugget(augdata)
        new = kernel.new_forward(augdata, nugget_mean)
        old = kernel.old_forward(augdata, nugget_mean)

    assert torch.allclose(new.G, old.G, rtol=1e-2)
    assert torch.allclose(new.GChol, old.GChol, rtol=1e-1)
    assert torch.allclose(new.nug_mean.squeeze(), old.nug_mean.squeeze())


def test_refactored_kernel(simple_data: Data) -> None:
    augdata = legmods.AugmentData()(simple_data, None)
    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )

    nugget = legmods.Nugget(theta_init[:2])
    theta = legmods.ParameterBox(theta_init)
    kernel = OldTransportMapKernel(theta, fix_m=augdata.max_m)
    refactored_kernel = TransportMapKernel(theta_init[2:], fix_m=augdata.max_m)

    with torch.no_grad():
        nugget_mean = nugget(augdata)
        ker = kernel(augdata, nugget_mean)
        refac = refactored_kernel.forward(augdata, nugget_mean)

    assert torch.allclose(ker.G, refac.G, rtol=1e-2)
    assert torch.allclose(ker.GChol, refac.GChol, rtol=1e-1)


def test_optim_simple(simple_data: Data) -> None:
    # sanity check that the minibatch and non-minibatch versions
    # yield similar results

    torch.manual_seed(0)

    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )

    tm = SimpleTM(simple_data, theta_init.clone(), False, smooth=1.5, nug_mult=4.0)
    res = tm.fit(100, 0.3, test_data=tm.data)

    tm = SimpleTM(simple_data, theta_init.clone(), False, smooth=1.5, nug_mult=4.0)
    res2 = tm.fit(100, 0.3, batch_size=50, test_data=tm.data)
    assert res2.losses[-1] == pytest.approx(res.losses[-1], abs=1e-1)


def test_optim_no_theta_init(simple_data: Data) -> None:
    torch.manual_seed(0)

    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.3, 0.0, 0.0, 0.1, -1.0]
    )

    no_theta = SimpleTM(simple_data)
    use_theta = SimpleTM(simple_data, theta_init.clone())

    no_theta_res = no_theta.fit(100, 0.3, test_data=no_theta.data)
    use_theta_res = use_theta.fit(100, 0.3, test_data=use_theta.data)

    assert no_theta_res.losses[-1] == pytest.approx(use_theta_res.losses[-1], abs=1e-1)


def test_init(simple_data) -> None:
    theta_init = torch.tensor(
        [simple_data.response[:, 0].square().mean().log(), 0.2, 0.0, 0.0, 0.0, -1.0]
    )

    tm_no_theta = SimpleTM(simple_data)
    no_theta_params = torch.nn.ParameterList(tm_no_theta.parameters())
    tm_theta = SimpleTM(simple_data, theta_init)
    theta_params = torch.nn.ParameterList(tm_theta.parameters())

    for ntp, tp in zip(no_theta_params, theta_params):
        assert torch.allclose(ntp, tp)


def test_linear_tm_raises(simple_data) -> None:
    with pytest.raises(ValueError):
        SimpleTM(simple_data, linear=True)


def test_optim_simNR900() -> None:
    # sanity check if performs silimar to the legacy code
    # the optimizer is not yet converged, but the loss is similar
    # should be replaced with a better test

    test_folder = pathlib.Path(__file__).parent
    data_fp = test_folder.joinpath("data/simNR900.pkl")
    with open(data_fp, "rb") as fh:
        data: dict[str, np.ndarray] = pickle.load(fh)

    locs = data["locations"]
    obs = torch.as_tensor(data["observations"])

    # use only a subset of the available ensemble
    obs = obs[:10, :]

    # order data and determine conditioning sets
    ord = veccs.orderings.maxmin_cpp(locs)
    locs = locs[ord, :]
    obs = obs[:, ord]

    max_size_cs = 30
    nn = find_nn_l2(locs, max_nn=max_size_cs)

    tmdata = Data.new(torch.as_tensor(locs), obs, torch.as_tensor(nn))
    theta_init = torch.tensor(
        [tmdata.response[:, 0].square().mean().log(), 0.2, 0.0, 0.0, 0.0, -1.0]
    )

    tm = SimpleTM(tmdata, theta_init, False, smooth=1.5, nug_mult=4.0)
    opt = torch.optim.Adam(tm.parameters(), lr=0.01)

    # catch the warning that the conditioning set is not large enough
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = tm.fit(100, 1.0, test_data=tm.data, optimizer=opt, silent=True)
    assert res.test_losses[-1] == pytest.approx(10055.03, rel=3e-3)  # type: ignore
