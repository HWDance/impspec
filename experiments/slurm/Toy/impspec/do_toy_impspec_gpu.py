# imports
import os
import gc
import time
import psutil
import resource
import contextlib
import torch
import sys
from pathlib import Path
from torch.distributions import Normal

path = Path.cwd().parents[3]
if str(path) not in sys.path:
    sys.path.append(str(path))

from src.impspecfull_scalable import *
from src.kernels import *
from src.dgps import *


def _peak_rss_mb():
    x = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return x / 1024**2
    return x / 1024.0  # Linux: KB -> MB


@contextlib.contextmanager
def measure_resources(use_cuda=True, clear_cache=False):
    proc = psutil.Process(os.getpid())

    if clear_cache:
        gc.collect()
        if use_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()

    if use_cuda and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    rss_before_mb = proc.memory_info().rss / 1024**2
    t0 = time.perf_counter()
    out = {}

    try:
        yield out
    finally:
        t1 = time.perf_counter()
        rss_after_mb = proc.memory_info().rss / 1024**2

        out["elapsed_sec"] = t1 - t0
        out["rss_before_mb"] = rss_before_mb
        out["rss_after_mb"] = rss_after_mb
        out["peak_cpu_ram_mb"] = _peak_rss_mb()

        if use_cuda and torch.cuda.is_available():
            out["peak_gpu_alloc_mb"] = torch.cuda.max_memory_allocated() / 1024**2
            out["peak_gpu_reserved_mb"] = torch.cuda.max_memory_reserved() / 1024**2


def main(
    seed,
    n,
    ntest,
    d,
    noise,
    niter=500,
    learn_rate=0.1,
    calibrate=True,
    sample_split=False,
    marginal_loss=False,
    retrain_hypers=False,
    kernel="gaussian",
    noisedist="gaussian",
    bootreps=20,
    spectral_family="gaussian",
    device=None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    default_nu = 1.0
    cal_nulist = 2 ** torch.linspace(-4, 4, 5, device=device)
    quantiles = torch.linspace(0, 1, 101, device=device)[:, None]
    reg = 1e-3
    scale_var = False

    if kernel == "gaussian":
        Kernel = GaussianKernel
    else:
        Kernel = GammaExponentialKernel

    # --------------------------------------------------
    # Draw data on CPU, then move to device
    # --------------------------------------------------
    if noisedist == "gaussian":
        Z, V, Y, doZ, YdoZ, EYdoZ = Abelation(
            n,
            ntest,
            d,
            noise,
            doZlower=0,
            doZupper=1,
            mc_samples_EYdoZ=10**4,
            seed=seed,
        )
    elif noisedist == "ht":
        Z, V, Y, doZ, YdoZ, EYdoZ = Abelation_HT(
            n,
            ntest,
            d,
            noise,
            doZlower=0,
            doZupper=1,
            mc_samples_EYdoZ=10**4,
            seed=seed,
        )
    else:
        Z, V, Y, doZ, YdoZ, EYdoZ = Abelation_Skew(
            n,
            ntest,
            d,
            noise,
            doZlower=0,
            doZupper=1,
            mc_samples_EYdoZ=10**4,
            seed=seed,
        )

    Z = Z.to(device)
    V = V.to(device)
    Y = Y.to(device)
    doZ = doZ.to(device)
    YdoZ = YdoZ.to(device)
    EYdoZ = EYdoZ.to(device)

    model = impspec(
        Kernel_A=Kernel,
        Kernel_V=Kernel,
        dim_A=Z.size()[1],
        dim_V=V.size()[1],
        samples=10**5,
        spectral_family=spectral_family,
    )

    # only helps if impspec inherits from nn.Module and stores tensors/params properly
    if hasattr(model, "to"):
        model = model.to(device)

    timings = {}
    memory = {}

    if calibrate:
        with measure_resources(
            use_cuda=(device.type == "cuda"),
            clear_cache=True,
        ) as rep:
            Post_levels, Calibration_losses = model.frequentist_calibrate(
                Y,
                V,
                Z,
                doZ,
                niter=niter,
                learn_rate=learn_rate,
                reg=reg,
                bootstrap_replications=bootreps,
                nulist=cal_nulist,
                sample_split=sample_split,
                marginal_loss=marginal_loss,
                retrain_hypers=retrain_hypers,
                scale_var=scale_var,
            )

        best_ind = torch.where(Calibration_losses == Calibration_losses.min())[0][0]
        nu_best = cal_nulist[best_ind]

        timings["calibration_sec"] = rep["elapsed_sec"]
        memory["calibration"] = rep.copy()
    else:
        nu_best = default_nu

    if (not calibrate) or sample_split:
        with measure_resources(
            use_cuda=(device.type == "cuda"),
            clear_cache=True,
        ) as rep:
            model.train(Y, Z, V, niter=niter, learn_rate=learn_rate, reg=reg, train_subsamples = 512)

        timings["train_sec"] = rep["elapsed_sec"]
        memory["train"] = rep.copy()

    with measure_resources(
        use_cuda=(device.type == "cuda"),
        clear_cache=True,
    ) as rep:
        mean = model.post_mean(Y, Z, V, doA=doZ, reg=reg).detach()

    timings["post_mean_sec"] = rep["elapsed_sec"]
    memory["post_mean"] = rep.copy()

    with measure_resources(
        use_cuda=(device.type == "cuda"),
        clear_cache=True,
    ) as rep:
        var = model.post_var(
            Y,
            Z,
            V,
            doA=doZ,
            reg=reg,
            latent=True,
            nu=nu_best,
        ).detach()

    timings["post_var_sec"] = rep["elapsed_sec"]
    memory["post_var"] = rep.copy()

    normal01 = Normal(
        torch.tensor(0.0, device=device, dtype=quantiles.dtype),
        torch.tensor(1.0, device=device, dtype=quantiles.dtype),
    )
    z_quantiles = normal01.icdf(1 - (1 - quantiles) / 2)

    posterior_fraction = ((EYdoZ - mean).abs() <= var**0.5 @ z_quantiles.T).float()
    rmse = ((EYdoZ - mean) ** 2).mean() ** 0.5

    return {
        "name": "impspec_cal={0}_split={1}".format(calibrate, sample_split),
        "rmse": rmse.detach().cpu(),
        "cal_levels": quantiles.detach().cpu(),
        "post_levels": posterior_fraction.detach().cpu(),
        "post_moments": [mean.detach().cpu(), var.detach().cpu()],
        "obs_data": [Z.detach().cpu(), Y.detach().cpu()],
        "int_data": [doZ.detach().cpu(), EYdoZ.detach().cpu()],
        "timings": timings,
        "memory": memory,
    }