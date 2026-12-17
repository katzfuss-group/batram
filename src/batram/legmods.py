import logging
import math
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

import numpy as np
import torch
from gpytorch.kernels import MaternKernel
from matplotlib import pyplot as plt
from matplotlib.axes import Axes as MPLAxes
from pyro.distributions import InverseGamma
from scipy import stats
from torch.distributions import Normal
from tqdm import tqdm

from .base_functions import compute_scale
from .stopper import PEarlyStopper

Array = Any


def nug_fun(i, theta, scales):
    """Scales nugget (d) at location i."""
    return torch.exp(torch.log(scales[i]).mul(theta[1]).add(theta[0]))


def scaling_fun(k, theta):
    """Scales distance to kth nearest neighbors."""
    theta_pos = torch.exp(theta[2])
    return torch.sqrt(torch.exp(-k * theta_pos))


def sigma_fun(i, theta, scales):
    """Scales nonlinearities (sigma) at location i."""
    return torch.exp(torch.log(scales[i]).mul(theta[4]).add(theta[3]))


def range_fun(theta):
    """Sets lengthscale of nonlinear kernel transformation."""
    return torch.exp(theta[5])


def varscale_fun(i, theta, scales):
    return torch.exp(torch.log(scales[i]).mul(theta[7]).add(theta[6]))


def con_fun(i, theta, scales):
    return torch.exp(torch.log(scales[i]).mul(theta[9]).add(theta[8]))


def t_score_to_z_score_hill(x, df):
    """
    Implements the following transformation as a numerically more stable approximation::

        normal_dist.quantile(t_dist.cdf(x))

    See:

    Hill, G. W. (1970). Algorithm 396: Student's t-quantiles.
    Communications of the ACM, 13(10), 619-620.
    """

    A = df - 0.5
    B = 48 * A * A
    z = A * torch.log1p((x / df) * x)
    z = (
        ((((-0.4 * z - 3.3) * z - 24) * z - 85.5) / (0.8 * z * z + 100 + B) + z + 3) / B
        + 1
    ) * torch.sqrt(z)

    return z * torch.sign(x)


def m_threshold(theta, m_max) -> torch.Tensor:
    """Determines a threshold for m nearest neighbors."""
    rng = torch.arange(m_max + 1) + 1
    mask = scaling_fun(rng, theta) >= 0.01
    m = mask.sum()

    if m <= 0:
        raise RuntimeError(
            f"Size of conditioning set is less than or equal to zero; m = {m.item()}."
        )
    if m > m_max:
        logging.warning(
            f"Required size of the conditioning sets m = {m.item()} is greater than "
            f"the maximum number of neighbors {m_max=} in the pre-calculated "
            "conditioning sets."
        )
        m = torch.tensor(m_max)
    return m


def kernel_fun(X1, theta, sigma, smooth, nuggetMean=None, X2=None):
    N = X1.shape[-1]  # size of the conditioning set

    if X2 is None:
        X2 = X1
    if nuggetMean is None:
        nuggetMean = 1
    X1s = X1.mul(scaling_fun(torch.arange(1, N + 1).unsqueeze(0), theta))
    X2s = X2.mul(scaling_fun(torch.arange(1, N + 1).unsqueeze(0), theta))
    lin = X1s @ X2s.mT
    MaternObj = MaternKernel(smooth)
    MaternObj._set_lengthscale(torch.tensor(1.0))
    MaternObj.requires_grad_(False)
    lenScal = range_fun(theta) * math.sqrt(2 * smooth)
    nonlin = MaternObj.forward(X1s.div(lenScal), X2s.div(lenScal))
    nonlin = sigma.pow(2).reshape(-1, 1, 1) * nonlin
    return (lin + nonlin).div(nuggetMean)


class LazyAugmentedResponse:
    """Augmented response that is computed on demand.

    Stands in for the ``(n, N, m + 1)`` tensor ``Data.augmented_response``
    without storing it. Only the requested locations are ever held in
    memory.

    Created by ``Data.new(..., lazy=True)``.
    """

    def __init__(self, response: torch.Tensor, conditioning_set: torch.Tensor):
        nlocs = conditioning_set.shape[0]
        self.response = response
        self.ecs = torch.hstack([torch.arange(nlocs).reshape(-1, 1), conditioning_set])
        self.shape = torch.Size((response.shape[0], nlocs, self.ecs.shape[1]))
        self.dtype = response.dtype

    def __getitem__(self, key) -> torch.Tensor:
        if not (
            isinstance(key, tuple)
            and len(key) == 3
            and key[0] == slice(None)
            and key[2] == slice(None)
        ):
            raise TypeError(
                "LazyAugmentedResponse only supports indexing of the form "
                f"[:, idx, :], got {key!r}."
            )
        ecs = self.ecs[key[1]]
        return torch.where(ecs == -1, torch.nan, self.response[:, ecs])


@dataclass
class Data:
    """Data class

    Holds $n$ replicates of spatial field observed at $N$ locations. The data in
    this class has not been normalized.

    Note
    ----
    scales refers scaled distance to the nearest neighbor.

    Attributes
    ----------
    locs
        Locations of the data. shape (N, d)
    response
        Response of the data. Shape (n, N)

    augmented_response
        Augmented response of the data. Shape (n, N, m + 1). nan indicates no
        conditioning. A `LazyAugmentedResponse` if the object was created with
        `Data.new(..., lazy=True)`.

    conditioning_sets
        Conditioning sets of the data. Shape (N, m)
    """

    locs: torch.Tensor
    response: torch.Tensor
    augmented_response: torch.Tensor | LazyAugmentedResponse
    conditioning_sets: torch.Tensor

    @staticmethod
    def new(locs, response, conditioning_set, lazy: bool = False):
        """Creates a new data object.

        With ``lazy=True`` the augmented response (n, N, m + 1) is not stored
        but computed for the locations a model asks for. This saves memory
        for large data sets and gives the same results.
        """
        lazy_response = LazyAugmentedResponse(response, conditioning_set)
        augmented_response: torch.Tensor | LazyAugmentedResponse = (
            lazy_response if lazy else lazy_response[:, :, :]
        )

        return Data(locs, response, augmented_response, conditioning_set)


@dataclass
class AugmentedData:
    """Augmented data class

    Holds $n$ replicates of spatial field observed at $N$ locations. The data in
    this class has been normalized.


    Attributes
    ----------
    data_size
        Size of the original data set
    batch_size
        Size of the batch
    batch_idx
        Index of the batch in the original data set
    locs
        Locations of the data. shape (N, d)
    augmented_response
        Augmented response of the data. Shape (n, N, m + 1)$
    scales
        Scales of the data. Shape (N, )
    data
        Original data

    Notes
    -----

    m is the maximum size of the conditioning sets.

    scales is called $l_i$ in the paper.
    """

    data_size: int
    batch_size: int
    batch_idx: torch.Tensor
    locs: torch.Tensor
    augmented_response: torch.Tensor
    scales: torch.Tensor
    data: Data

    @property
    def response(self) -> torch.Tensor:
        return self.augmented_response[:, :, 0]

    @property
    def response_neighbor_values(self) -> torch.Tensor:
        return self.augmented_response[:, :, 1:]

    @property
    def max_m(self) -> int:
        return self.augmented_response.shape[-1] - 1


class AugmentData(torch.nn.Module):
    """Augments data

    Right now this just adds the scales to the data and creates a batch based on
    the provided index.

    Calculating the scales could be cached.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        data: Data,
        batch_idx: None | torch.Tensor = None,
        scales: None | torch.Tensor = None,
    ) -> AugmentedData:
        """``scales`` are the scales of all locations, computed from ``data``
        if not given. Giving them can cache the scales."""
        if batch_idx is None:
            batch_idx = torch.arange(data.response.shape[1])
        # batched_data = data[batch_idx]
        if scales is None:
            scales = compute_scale(data.locs, data.conditioning_sets)

        return AugmentedData(
            data_size=data.response.shape[1],
            batch_size=batch_idx.shape[0],
            batch_idx=batch_idx,
            locs=data.locs[batch_idx, :],
            augmented_response=data.augmented_response[:, batch_idx, :],
            scales=scales[batch_idx],
            data=data,
        )


@dataclass
class KernelResult:
    G: torch.Tensor
    GChol: torch.Tensor
    nug_mean: torch.Tensor


# TODO: Deprecate / remove
# The nugget and kernel refactors make this obsolete.
class ParameterBox(torch.nn.Module):
    def __init__(self, theta) -> None:
        super().__init__()
        self.theta = torch.nn.Parameter(theta)

    def forward(self) -> torch.Tensor:
        return self.theta


class Nugget(torch.nn.Module):
    def __init__(self, nugget_params: torch.Tensor) -> None:
        super().__init__()
        assert nugget_params.shape == (2,)
        self.nugget_params = torch.nn.Parameter(nugget_params)

    def forward(self, data: AugmentedData) -> torch.Tensor:
        theta = self.nugget_params
        nugget_mean = (theta[0] + theta[1] * data.scales.log()).exp()
        nugget_mean = torch.relu(nugget_mean.sub(1e-5)).add(1e-5)
        return nugget_mean


# TODO: Promote to TransportMapKernel
# This was put in to preserve the existing test suite. We can remove the old
# test suite once we are satisfied with this implementation. This integration
# does not eliminate the need for the helper functions at the start of the file
# but it is a step in that direction. (The helpers are still used in the
# `cond_samp` and `score` methods of `SimpleTM`.) This rewrite allows us to
# more easily extend the covariates case and simplifies how parameters are
# managed throughout the model.
class TransportMapKernel(torch.nn.Module):
    """A temporary class to refactor the `TransportMapKernel`.

    Once the refactor is complete, replace the `TransportMapKernel` with this
    class. To complete the refactor, we will need to modify the `SimpleTM`
    constructor slightly.
    """

    def __init__(
        self,
        kernel_params: torch.Tensor,
        smooth: float = 1.5,
        fix_m: int | None = None,
    ) -> None:
        super().__init__()

        assert kernel_params.numel() == 4
        self.theta_q = torch.nn.Parameter(kernel_params[0])
        self.sigma_params = torch.nn.Parameter(kernel_params[1:3])
        self.lengthscale = torch.nn.Parameter(kernel_params[-1])

        self.fix_m = fix_m
        self.smooth = smooth
        self._tracked_values: dict["str", torch.Tensor] = {}

        matern = MaternKernel(smooth)
        matern._set_lengthscale(torch.tensor(1.0))
        matern.requires_grad_(False)
        self._kernel = matern

    def _sigmas(self, scales: torch.Tensor) -> torch.Tensor:
        """Computes nonlinear scales for the kernel."""
        params = self.sigma_params
        return torch.exp(params[0] + params[1] * scales.log())

    def _scale(self, k: torch.Tensor) -> torch.Tensor:
        """Computes scales of nearest neighbors in the kernel."""
        theta_pos = torch.exp(self.theta_q)
        return torch.exp(-0.5 * k * theta_pos)

    def _range(self) -> torch.Tensor:
        """Computes the lengthscale of the kernel."""
        return self.lengthscale.exp()

    def _m_threshold(self, max_m: int) -> torch.Tensor:
        """Computes the size of the conditioning sets."""
        rng = torch.arange(max_m) + 1
        mask = self._scale(rng) >= 0.01
        m = mask.sum()

        if m <= 0:
            raise RuntimeError(
                f"Size of conditioning set not positive; m = {m.item()}."
            )
        if m > max_m:
            logging.warning(
                f"Required size of the conditioning sets m = {m.item()} is "
                f"greater than the maximum number of neighbors {max_m=} in "
                "the pre-calculated conditioning sets."
            )
            m = torch.tensor(max_m)
        return m

    def _determine_m(self, max_m: int) -> torch.Tensor:
        m: torch.Tensor
        if self.fix_m is None:
            m = self._m_threshold(max_m)
        else:
            m = torch.tensor(self.fix_m)

        return m

    def _kernel_fun(
        self,
        x1: torch.Tensor,
        sigmas: torch.Tensor,
        nug_mean: torch.Tensor,
        x2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Computes the transport map kernel."""
        k = torch.arange(x1.shape[-1]) + 1
        scaling = self._scale(k)

        _x1 = x1 * scaling
        _x2 = _x1 if x2 is None else x2 * scaling
        linear = _x1 @ _x2.mT

        ls = self._range() * math.sqrt(2 * self.smooth)
        nonlinear = self._kernel(_x1 / ls, _x2 / ls).to_dense()
        out = (linear + sigmas**2 * nonlinear) / nug_mean
        return out

    def forward(self, data: AugmentedData, nug_mean: torch.Tensor) -> KernelResult:
        """Computes with internalized kernel params instead of ParameterBox."""
        max_m = data.max_m
        m = self._determine_m(max_m)
        self._tracked_values["m"] = m
        assert m <= max_m

        x = data.augmented_response[..., 1 : (m + 1)]
        x = torch.where(torch.isnan(x), 0.0, x)
        # Want the spatial dim in the first position for kernel computations,
        # so data follow (..., N, n, fixed_m) instead of (..., n, N, m) as in
        # the original kernel implementation. Doing this with an eye towards
        # parallelism.
        x = x.permute(-2, -3, -1)

        nug_mean_reshaped = nug_mean.reshape(-1, 1, 1)
        sigmas = self._sigmas(data.scales).reshape(-1, 1, 1)
        k = self._kernel_fun(x, sigmas, nug_mean_reshaped)
        eyes = torch.eye(k.shape[-1]).expand_as(k)
        g = k + eyes

        g[data.batch_idx == 0] = torch.eye(k.shape[-1], dtype=g.dtype)
        try:
            g_chol = torch.linalg.cholesky(g)
        except RuntimeError as e:
            # One contrast between the errors we return here and the ones in the
            # other function is that here we don't know which Cholesky factor
            # failed based on this message. It would be good to inherit the
            # torch.linalg.LinAlgError and make a more informative error message
            # with it.
            raise RuntimeError("Failed to compute Cholesky decomposition of G.") from e

        # Here we have talked about changing the response to be only the g
        # matrices or simply the kernel. This requires further thought still.
        return KernelResult(g, g_chol, nug_mean)


# TODO: Deprecate / remove
# This class becomes obsolete once we accept `TransportMapKernelRefactor`.
class OldTransportMapKernel(torch.nn.Module):
    """Initial reimplementation of the transport map kernel. To be deprecated.

    Complete tests with `TransportMapKernelRefactor` and then remove from the
    package.
    """

    def __init__(
        self, theta: ParameterBox, smooth: float = 1.5, fix_m: int | None = None
    ) -> None:
        super().__init__()
        self.fix_m = fix_m
        self.theta = theta
        self.smooth = smooth
        self._tracked_values: dict["str", torch.Tensor] = {}

    def _determin_m(self, theta, max_m) -> torch.Tensor:
        m: torch.Tensor
        if self.fix_m is None:
            m = m_threshold(theta, max_m)
        else:
            m = torch.tensor(self.fix_m)

        return m

    def kernel_fun(self, X1, theta, sigma, smooth, nuggetMean=None, X2=None):
        """
        The kernel function should probably be part of the kernel. However, the
        kernel itself does more than just evaluating the kernel, e.g.,
        rescaling. To sample or calculate the (out of sample score), we need
        access to the plain kernel function.
        """

        return kernel_fun(X1, theta, sigma, smooth, nuggetMean, X2)

    def forward(
        self, data: AugmentedData, nug_mean: torch.Tensor, new_method: bool = True
    ) -> KernelResult:  # FIXME: Why is this linting with inconclusive types?
        if new_method:
            return self.new_forward(data, nug_mean)
        else:
            return self.old_forward(data, nug_mean)

    def new_forward(self, data: AugmentedData, nug_mean: torch.Tensor) -> KernelResult:
        """A drop-in, parallel replacement for the legacy kernel."""
        theta = self.theta()
        max_m = data.augmented_response.shape[-1] - 1
        m = self._determin_m(theta, max_m)
        self._tracked_values["m"] = m
        assert m <= max_m

        x = data.augmented_response[..., 1 : (m + 1)]
        x = torch.where(torch.isnan(x), 0.0, x)
        # Want the spatial dim in the first position for kernel computations,
        # so data follow (..., N, n, fixed_m) instead of (..., n, N, m) as in
        # the original kernel implementation. Doing this with an eye towards
        # parallelism.
        x = x.permute(-2, -3, -1)

        nug_mean_reshaped = nug_mean.reshape(-1, 1, 1)
        sigmas = sigma_fun(torch.arange(data.scales.numel()), theta, data.scales)
        k = kernel_fun(x, theta, sigmas, self.smooth, nug_mean_reshaped)
        eyes = torch.eye(k.shape[-1]).expand_as(k)
        g = k + eyes

        g[data.batch_idx == 0] = torch.eye(k.shape[-1])
        try:
            g_chol = torch.linalg.cholesky(g)
        except RuntimeError as e:
            # One contrast between the errors we return here and the ones in the
            # other function is that here we don't know which Cholesky factor
            # failed based on this message. It would be good to inherit the
            # torch.linalg.LinAlgError and make a more informative error message
            # with it.
            raise RuntimeError("Failed to compute Cholesky decomposition of G.") from e

        # Here we have talked about changing the response to be only the g
        # matrices or simply the kernel. This requires further thought still.
        return KernelResult(g, g_chol, nug_mean)

    def old_forward(self, data: AugmentedData, nug_mean: torch.Tensor) -> KernelResult:
        """Roughly equivalent to the legacy kernel ops."""
        theta = self.theta()
        n = data.augmented_response.shape[0]
        N = data.batch_size
        m = self._determin_m(theta, data.augmented_response.shape[-1] - 1)
        self._tracked_values["m"] = m

        K = torch.zeros(N, n, n)
        G = torch.zeros(N, n, n)
        # Prior vars
        nugMean = nug_mean.squeeze()

        # Compute G, GChol
        for i in range(N):
            if data.batch_idx[i] == 0:
                G[i, :, :] = torch.eye(n)
            else:
                ncol = torch.minimum(data.batch_idx[i], m) + 1
                X = data.augmented_response[:, i, 1:ncol]  # type: ignore[misc]

                K[i, :, :] = self.kernel_fun(
                    X,
                    theta,
                    sigma_fun(i, theta, data.scales),
                    self.smooth,
                    nugMean[i],
                )  # n X n
                G[i, :, :] = K[i, :, :] + torch.eye(n)  # n X n
        try:
            GChol = torch.linalg.cholesky(G)
        except RuntimeError as e:
            raise RuntimeError(
                "Failed to compute Cholesky decomposition for observation "
                f"{data.batch_idx[i]}."
            ) from e

        return KernelResult(G=G, GChol=GChol, nug_mean=nugMean)


class _PreCalcLogLik(NamedTuple):
    nug_sd: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    alpha_post: torch.Tensor
    beta_post: torch.Tensor
    y_tilde: torch.Tensor


class _LocationPreCalc(NamedTuple):
    sigma: torch.Tensor
    nug_mean: torch.Tensor
    chol: torch.Tensor
    y_tilde: torch.Tensor
    alpha_post: torch.Tensor
    beta_post: torch.Tensor


def default_block_size(n: int, max_entries: int = 2**22, min_size: int = 8) -> int:
    """Default number of locations per block in scoring, sampling and the
    full-data losses recorded by `SimpleTM.fit`.

    Chosen so that one block's ``(block_size, n, n)`` tensor has about
    ``max_entries`` entries (32 MB in float64), where ``n`` is the number of
    training replicates, and with at least ``min_size`` locations per block.
    """
    return max(min_size, max_entries // (n * n))


class IntLogLik(torch.nn.Module):
    def __init__(self, nug_mult: float = 4.0):
        super().__init__()
        self.nug_mult = torch.tensor(nug_mult)

    def precalc(self, kernel_result: KernelResult, response) -> _PreCalcLogLik:
        # reshape so that a batch of one location keeps its location dimension
        nug_mean = kernel_result.nug_mean.reshape(-1)  # shape (N, )
        nug_sd = nug_mean.mul(self.nug_mult)  # shape (N,)
        alpha = nug_mean.pow(2).div(nug_sd.pow(2)).add(2)  # shape (N,)
        beta = nug_mean.mul(alpha.sub(1))  # shape (N,)

        assert nug_sd.shape == (response.shape[1],)
        assert alpha.shape == (response.shape[1],)
        assert beta.shape == (response.shape[1],)

        n = response.shape[0]
        y_tilde = torch.linalg.solve_triangular(
            kernel_result.GChol, response.t().unsqueeze(-1), upper=False
        )
        y_tilde = y_tilde.squeeze(-1)  # (N, n)
        alpha_post = alpha.add(n / 2)  # (N),
        beta_post = beta + y_tilde.square().sum(dim=1).div(2)  # (N,)

        assert alpha_post.shape == (response.shape[1],)
        assert beta_post.shape == (response.shape[1],)
        return _PreCalcLogLik(
            nug_sd=nug_sd,
            alpha=alpha,
            beta=beta,
            alpha_post=alpha_post,
            beta_post=beta_post,
            y_tilde=y_tilde,
        )

    def forward(self, data: AugmentedData, kernel_result: KernelResult) -> torch.Tensor:
        tmp_res = self.precalc(kernel_result, data.augmented_response[:, :, 0])

        # integrated likelihood
        logdet = kernel_result.GChol.diagonal(dim1=-1, dim2=-2).log().sum(dim=1)  # (N,)
        loglik = (
            -logdet
            + tmp_res.alpha.mul(tmp_res.beta.log())
            - tmp_res.alpha_post.mul(tmp_res.beta_post.log())
            + tmp_res.alpha_post.lgamma()
            - tmp_res.alpha.lgamma()
        )  # (N,)

        assert (
            loglik.isfinite().all().item()
        ), "Log-likelihood contains non finite values."

        return loglik


class SimpleTM(torch.nn.Module):
    """"""

    def __init__(
        self,
        data: Data,
        theta_init: None | torch.Tensor = None,
        linear: bool = False,
        smooth: float = 1.5,
        nug_mult: float = 4.0,
    ) -> None:
        super().__init__()

        if linear:
            raise ValueError("Linear TM not implemented yet.")

        if theta_init is None:
            # This is essentially \log E[y^2] over the spatial dim
            # to initialize the nugget mean.
            log_2m = data.response[:, 0].square().mean().log()
            theta_init = torch.tensor([log_2m, 0.2, 0.0, 0.0, 0.0, -1.0])

        self.augment_data = AugmentData()
        self.nugget = Nugget(theta_init[:2])
        self.kernel = TransportMapKernel(theta_init[2:], smooth=smooth)
        self.intloglik = IntLogLik(nug_mult=nug_mult)
        self.data = data
        self._tracked_values: dict[str, torch.Tensor] = {}

    def named_tracked_values(
        self,
        prefix: str = "",
        recurse: bool = True,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        gen = self._named_members(
            lambda module: getattr(module, "_tracked_values", {}).items(),
            prefix=prefix,
            recurse=recurse,
        )
        yield from gen

    def forward(
        self, batch_idx: None | torch.Tensor = None, data: None | Data = None
    ) -> torch.Tensor:
        if data is None:
            data = self.data

        aug_data: AugmentedData = self.augment_data(data, batch_idx)
        nugget = self.nugget(aug_data)
        kernel_result = self.kernel(aug_data, nugget)
        intloglik = self.intloglik(aug_data, kernel_result)

        loss = -aug_data.data_size / aug_data.batch_size * intloglik.sum()
        return loss

    @torch.no_grad()
    def _full_loss(
        self, data: None | Data = None, block_size: int | None = None
    ) -> float:
        """The value of ``self(data=data)``, computed without gradients for one
        block of locations at a time, which bounds the memory use."""
        if data is None:
            data = self.data
        n, nlocs = data.response.shape
        if block_size is None:
            block_size = default_block_size(n)

        scales = compute_scale(data.locs, data.conditioning_sets)
        loglik = 0.0
        for lo in range(0, nlocs, block_size):
            batch_idx = torch.arange(lo, min(lo + block_size, nlocs))
            aug_data = self.augment_data(data, batch_idx, scales)
            nugget = self.nugget(aug_data)
            kernel_result = self.kernel(aug_data, nugget)
            loglik += float(self.intloglik(aug_data, kernel_result).sum())
        return -loglik

    # inference_mode removes additional overhead compared to no_grad
    @torch.inference_mode(mode=True)
    def cond_sample(
        self,
        x_fix=torch.tensor([]),
        last_ind=None,
        num_samples: int = 1,
        block_size: int | None = None,
    ):
        """
        Draws random samples from the transport map distribution, possibly
        conditioned on a number of fixed observations.
        """
        data = self.data.response
        N = data.shape[1]
        z = Normal(loc=0.0, scale=1.0).sample((num_samples, N))

        return self.inverse_map(
            z,
            x_fix=x_fix,
            last_ind=last_ind,
            sample_nugget=True,
            block_size=block_size,
        )

    def inverse_map(
        self,
        z,
        x_fix=torch.tensor([]),
        last_ind: int | None = None,
        sample_nugget: bool = False,
        block_size: int | None = None,
    ):
        """
        Inverse of the transport map.

        If ``sample_nugget=True``, the nugget will be drawn from an InverseGamma
        distribution with parameters ``alpha_post[i]`` and ``beta_post[i]`` for each
        location.

        If ``sample_nugget=False``, the nugget will be set to its posterior expectation
        ``beta_post[i] / alpha_post[i]``.

        The kernel matrices are computed for ``block_size`` locations at a time
        which bounds the memory use without changing the results.
        """

        if last_ind is not None and last_ind < x_fix.size(-1):
            raise ValueError("last_ind must be larger than conditioned field 'fixed'.")

        if not len(x_fix.size()) == 1:
            raise ValueError("'fixed' must be a 1d tensor.")

        num_samples = z.shape[0] if len(z.shape) > 1 else 1

        data = self.data.response
        NN = self.data.conditioning_sets
        n, N = data.shape
        m = int(self.kernel._determine_m(NN.shape[1]))
        # loop over variables/locations

        if last_ind is None:
            last_ind = N

        x_new = torch.empty((num_samples, N), dtype=z.dtype)
        x_new[:, : x_fix.shape[0]] = x_fix

        precalc = self._blocked_precalc(x_fix.size(0), last_ind, block_size)
        for i, pre in zip(range(x_fix.size(0), last_ind), precalc):
            # predictive distribution for current sample
            if i == 0:
                cStar = torch.zeros((num_samples, n))
                prVar = torch.zeros((num_samples,))
                cChol = torch.linalg.solve_triangular(
                    pre.chol, cStar.unsqueeze(-1), upper=False
                ).squeeze(-1)
                meanPred = torch.zeros(1)
                varPredNoNug = torch.zeros(1)

                initVar = pre.beta_post / pre.alpha_post * (1 + varPredNoNug)
                tval = stats.t.ppf(
                    stats.norm.cdf(z[..., i].numpy()), df=2 * pre.alpha_post.numpy()
                )
                x_new[:, i] = meanPred + initVar.sqrt() * torch.from_numpy(tval)

            else:
                ncol = min(i, m)
                X = data[:, NN[i, :ncol]]
                XPred = x_new[:, NN[i, :ncol]].unsqueeze(1)
                cStar = self.kernel._kernel_fun(
                    XPred, pre.sigma, pre.nug_mean, X
                ).squeeze(1)
                prVar = self.kernel._kernel_fun(XPred, pre.sigma, pre.nug_mean).squeeze(
                    (1, 2)
                )
                cChol = torch.linalg.solve_triangular(
                    pre.chol, cStar.unsqueeze(-1), upper=False
                ).squeeze(-1)

                meanPred = pre.y_tilde.unsqueeze(0).mul(cChol).sum(1)
                varPredNoNug = prVar - cChol.square().sum(1)

                if torch.any(varPredNoNug < 0.0):
                    warnings.warn("Negative v(y_1:i-1) clipped to zero.")
                    varPredNoNug = torch.clip(varPredNoNug, 0.0)

                if sample_nugget:
                    invGDist = InverseGamma(
                        concentration=pre.alpha_post, rate=pre.beta_post
                    )
                    nugget = invGDist.sample((num_samples,))
                    zt = z[..., i].numpy()
                else:
                    nugget = pre.beta_post / pre.alpha_post
                    pnorm = stats.norm.cdf(z[..., i].numpy())
                    zt = stats.t.ppf(pnorm, df=2 * pre.alpha_post.numpy())

                initVar = nugget.mul(1 + varPredNoNug)

                x_new[:, i] = meanPred + initVar.sqrt() * torch.from_numpy(zt)

        return x_new

    def fit(
        self,
        num_iter,
        init_lr: float,
        batch_size: None | int = None,
        test_data: Data | None = None,
        optimizer: None | torch.optim.Optimizer = None,
        scheduler: None | torch.optim.lr_scheduler.LRScheduler = None,
        eta_min: float = 0.0,
        stopper: None | PEarlyStopper = None,
        silent: bool = False,
    ):
        """
        Fit the model to the data.

        Parameters
        ----------
        num_iter
            Number of iterations to run the optimizer.
        init_lr
            Initial learning rate. Only used if optimizer is None.
        batch_size
            Batch size for training. If None, use all data.
        test_data
            Data to use for testing. If None, do not test.
        optimizer
            Optimizer to use. If None, use Adam.
        scheduler
            Learning rate scheduler to use. If None, CosineAnnealingLR
            is used with default optimizer.
        stopper
            An early stopper. If None, no early stopping is used. Requires test data.
        silent
            If True, do not print progress.
        """

        if optimizer is None:
            if scheduler is not None:
                raise ValueError(
                    "Cannot specify scheduler without speicifying an optimizer."
                )
            optimizer = torch.optim.Adam(self.parameters(), lr=init_lr)
            if scheduler is None:
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=num_iter, eta_min=eta_min
                )

        if stopper is not None and test_data is None:
            raise ValueError("Cannot use stopper without test data.")

        if batch_size is None:
            batch_size = self.data.response.shape[1]

        data_size = self.data.response.shape[1]
        if batch_size > data_size:
            raise ValueError(
                f"Batch size {batch_size} is larger than data size {data_size}."
            )

        # losses on all locations are only recorded, so they are computed
        # without gradients and block-wise
        losses: list[float] = [self._full_loss()]

        test_losses: list[float] = (
            [] if test_data is None else [self._full_loss(test_data)]
        )
        parameters = [
            {k: np.copy(v.detach().numpy()) for k, v in self.named_parameters()}
        ]
        values = [
            {k: np.copy(v.detach().numpy()) for k, v in self.named_tracked_values()}
        ]

        for _ in (tqdm_obj := tqdm(range(num_iter), disable=silent)):
            # create batches
            if batch_size == data_size:
                idxes = [torch.arange(data_size)]
            else:
                idxes = torch.randperm(data_size).split(batch_size)
                # skip non-full batch
                if idxes[-1].shape[0] < batch_size:
                    idxes = idxes[:-1]

            # update for each batch
            epoch_losses = np.zeros(len(idxes))
            for j, idx in enumerate(idxes):

                def closure():
                    optimizer.zero_grad()  # type: ignore # optimizer is not None
                    loss = self(batch_idx=idx)
                    loss.backward()
                    return loss

                # closure returns a tensor (which is needed for backprop).
                # pytorch's type signature is wrong
                loss: float = optimizer.step(closure).item()  # type: ignore
                epoch_losses[j] = loss

            if scheduler is not None:
                scheduler.step()
            losses.append(float(np.mean(epoch_losses)))

            desc = f"Train Loss: {losses[-1]:.3f}"
            # validate
            if test_data is not None:
                test_losses.append(self._full_loss(test_data))
                desc += f", Test Loss: {test_losses[-1]:.3f}"

            # store parameters and values
            parameters.append(
                {k: np.copy(v.detach().numpy()) for k, v in self.named_parameters()}
            )
            values.append(
                {k: np.copy(v.detach().numpy()) for k, v in self.named_tracked_values()}
            )

            tqdm_obj.set_description(desc)

            if stopper is not None:
                state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                stop = stopper.step(test_losses[-1], state)
                if stop:
                    # restore best state
                    self.load_state_dict(stopper.best_state())
                    # and break
                    break

        param_chain = {}
        for k in parameters[0].keys():
            param_chain[k] = np.stack([d[k] for d in parameters], axis=0)

        tracked_chain = {}
        for k in values[0].keys():
            tracked_chain[k] = np.stack([d[k] for d in values], axis=0)

        return FitResult(
            model=self,
            max_m=self.data.conditioning_sets.shape[-1],
            losses=np.array(losses),
            parameters=parameters[-1],
            test_losses=np.array(test_losses) if test_data is not None else None,
            param_chain=param_chain,
            tracked_chain=tracked_chain,
        )

    def _blocked_precalc(
        self, start: int, stop: int, block_size: int | None = None
    ) -> Iterator[_LocationPreCalc]:
        """Per-location kernel quantities for locations ``start, ..., stop - 1``.

        The quantities are computed for one block of ``block_size`` locations at
        a time, so only one block's ``(block_size, n, n)`` kernel matrices are
        held in memory. Each location's quantities depend only on that location,
        so the block size does not change the results.
        """
        if block_size is None:
            block_size = default_block_size(self.data.response.shape[0])
        if block_size < 1:
            raise ValueError(f"block_size must be positive, got {block_size}.")

        scales = compute_scale(self.data.locs, self.data.conditioning_sets)
        for lo in range(start, stop, block_size):
            batch_idx = torch.arange(lo, min(lo + block_size, stop))
            augmented_data: AugmentedData = self.augment_data(
                self.data, batch_idx, scales
            )
            sigmas = self.kernel._sigmas(augmented_data.scales)
            nug_mean = self.nugget(augmented_data)
            kernel_result = self.kernel.forward(augmented_data, nug_mean)
            tmp_res = self.intloglik.precalc(kernel_result, augmented_data.response)
            for j in range(batch_idx.shape[0]):
                yield _LocationPreCalc(
                    sigma=sigmas[j],
                    nug_mean=kernel_result.nug_mean[j],
                    chol=kernel_result.GChol[j],
                    y_tilde=tmp_res.y_tilde[j],
                    alpha_post=tmp_res.alpha_post[j],
                    beta_post=tmp_res.beta_post[j],
                )
            # release this block's matrices before the next block is computed
            del augmented_data, sigmas, nug_mean, kernel_result, tmp_res

    def map_and_logdet(self, obs, last_ind=None, block_size: int | None = None):
        """
        Evaluates the transport map and its log determinant.

        The kernel matrices are computed for ``block_size`` locations at a time
        (default: `default_block_size`), which bounds the memory use without
        changing the results.
        """
        data = self.data.response
        NN = self.data.conditioning_sets

        n, N = data.shape
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        torch.atleast_2d(obs)
        n_input = obs.size(0)

        m = int(self.kernel._determine_m(NN.shape[1]))

        if last_ind is None:
            last_ind = N

        # loop over variables/locations
        z = torch.full((n_input, N), fill_value=torch.nan)
        z_logdet = torch.full((n_input, N), fill_value=torch.nan)

        precalc = self._blocked_precalc(0, last_ind, block_size)
        for i, pre in enumerate(precalc):
            # predictive distribution for current sample
            if i == 0:
                cStar = torch.zeros((n_input, n))
                prVar = torch.zeros((n_input,))

            else:
                ncol = min(i, m)
                X = data[:, NN[i, :ncol]]
                XPred = obs[:, NN[i, :ncol]].unsqueeze(1)
                cStar = self.kernel._kernel_fun(
                    XPred, pre.sigma, pre.nug_mean, X
                ).squeeze(1)
                prVar = self.kernel._kernel_fun(XPred, pre.sigma, pre.nug_mean).squeeze(
                    (1, 2)
                )

            cChol = torch.linalg.solve_triangular(
                pre.chol, cStar.unsqueeze(-1), upper=False
            ).squeeze(-1)

            meanPred = pre.y_tilde.unsqueeze(0).mul(cChol).sum(1)

            varPredNoNug = prVar - cChol.square().sum(1)

            if torch.any(varPredNoNug < 0.0):
                warnings.warn("Negative v(y_1:i-1) clipped to zero.")
                varPredNoNug = torch.clip(varPredNoNug, 0.0)

            # score
            initVar = pre.beta_post / pre.alpha_post * (1 + varPredNoNug)

            z_tilde = (obs[:, i] - meanPred) / initVar.sqrt()

            # numerically stable approximation
            z[..., i] = t_score_to_z_score_hill(z_tilde, df=2 * pre.alpha_post)

            z_logdet[:, i] = (
                -0.5 * initVar.log()
                + torch.distributions.StudentT(df=2 * pre.alpha_post).log_prob(z_tilde)
                - torch.distributions.Normal(loc=0.0, scale=1.0).log_prob(z[:, i])
            )

        return z, z_logdet

    def log_prob_contributions(
        self,
        obs,
        x_fix=torch.tensor([]),
        last_ind=None,
        block_size: int | None = None,
    ):
        """
        Log density contributions for all locations.
        """
        if isinstance(last_ind, int) and last_ind < x_fix.size(-1):
            raise ValueError("last_ind must be larger than conditioned field x_fix.")
        z, z_logdet = self.map_and_logdet(obs, last_ind=last_ind, block_size=block_size)

        n_fixed = x_fix.size(0)
        norm = torch.distributions.Normal(loc=0.0, scale=1.0)
        return norm.log_prob(z[..., n_fixed:last_ind]) + z_logdet[..., n_fixed:last_ind]

    @torch.inference_mode(mode=True)
    def score(
        self,
        obs,
        x_fix=torch.tensor([]),
        last_ind=None,
        block_size: int | None = None,
    ):
        """
        Joint log density.
        """
        lp_contrib = self.log_prob_contributions(
            obs=obs, x_fix=x_fix, last_ind=last_ind, block_size=block_size
        )
        return lp_contrib.sum(axis=-1)


@dataclass
class FitResult:
    """
    Result of a fit.
    """

    model: SimpleTM
    max_m: int
    losses: np.ndarray
    test_losses: None | np.ndarray
    parameters: dict[str, np.ndarray]
    param_chain: dict[str, np.ndarray]
    tracked_chain: dict[str, np.ndarray]

    def plot_loss(
        self,
        ax: None | plt.Axes = None,
        use_inset: bool = True,
        **kwargs,
    ) -> plt.Axes:
        """
        Plot the loss curve.
        """
        if ax is None:
            _, ax = plt.subplots(1, 1)

        (p1,) = ax.plot(self.losses, "C0", label="Train Loss", **kwargs)
        legend_handle = [p1]

        if self.test_losses is not None:
            twin = cast(MPLAxes, ax.twinx())
            (p2,) = twin.plot(self.test_losses, "C1", label="Test Loss", **kwargs)
            legend_handle.append(p2)
            twin.set_ylabel("Test Loss")

        if use_inset:
            end_idx = len(self.losses)
            start_idx = int(0.8 * end_idx)
            inset_iterations = np.arange(start_idx, end_idx)

            inset = ax.inset_axes((0.5, 0.5, 0.45, 0.45))
            inset.plot(inset_iterations, self.losses[start_idx:], "C0", **kwargs)

            if self.test_losses is not None:
                insert_twim = cast(MPLAxes, inset.twinx())
                insert_twim.plot(
                    inset_iterations, self.test_losses[start_idx:], "C1", **kwargs
                )

        ax.set_xlabel("Iteration")
        ax.set_ylabel("Train Loss")
        ax.legend(handles=legend_handle, loc="lower right", bbox_to_anchor=(0.925, 0.2))

        return ax

    def plot_params(self, ax: plt.Axes | None = None, **kwargs) -> plt.Axes:
        if ax is None:
            fig, ax = plt.subplots(1, 1)

        ax.plot(
            self.param_chain["nugget.nugget_params"],
            label=[f"nugget {i}" for i in range(2)],
            **kwargs,
        )
        ax.plot(
            self.param_chain["kernel.theta_q"],
            label="neighbors scale",
            **kwargs,
        )
        ax.plot(
            self.param_chain["kernel.sigma_params"],
            label=[f"sigma {i}" for i in range(2)],
            **kwargs,
        )
        ax.plot(
            self.param_chain["kernel.lengthscale"],
            label="lengthscale",
            **kwargs,
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Raw Parameter Value")
        ax.legend()

        return ax

    def plot_neighbors(self, ax: plt.Axes | None = None, **kwargs) -> plt.Axes:
        if ax is None:
            _, ax = plt.subplots(1, 1)

        m = self.tracked_chain["kernel.m"]
        epochs = np.arange(m.size, **kwargs)
        ax.step(epochs, m)
        ax.set_title("Nearest neighbors through optimization")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Number of nearest neighbors (m)")
        ax.set_ylim(0, self.max_m)

        return ax
