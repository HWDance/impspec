import torch

"""
Kernels and nuclear dominant kernels
"""

class Kernel:
    """
    Parameters
    ----------
    lengthscale: 
        torch.tensor, vector or matrix for scaling inputs X
    scale: 
        torch.tensor, scalar for kernel variance
    """

    def __init__(self, lengthscale=[], scale=[], hypers=[]):
        if lengthscale == []:
            self.lengthscale = torch.ones(1, requires_grad=True)
        else:
            self.lengthscale = lengthscale
        if scale == []:
            self.scale = torch.ones(1).requires_grad_(True)
        else:
            self.scale = scale
        if hypers == []:
            self.hypers = torch.ones(1).requires_grad_(True)
        else:
            self.hypers = hypers

    def get_gram(self, X: torch.tensor, Z: torch.tensor):
        # Computes K_XZ
        raise NotImplementedError

    def _match_ref(self, t, ref):
        """
        Return t on the same device as ref, and with ref's dtype if both are floating.
        Does not mutate internal state.
        """
        if not isinstance(t, torch.Tensor):
            return t
        dtype = ref.dtype if (ref.is_floating_point() and t.is_floating_point()) else t.dtype
        return t.to(device=ref.device, dtype=dtype)


class GaussianKernel(Kernel):

    def get_gram(self, X, Z):
        lengthscale = self._match_ref(self.lengthscale, X)
        scale = self._match_ref(self.scale, X)
        K_xz = torch.exp(-0.5 * torch.cdist(X / lengthscale, Z / lengthscale, p=2.0) ** 2)
        return K_xz * scale ** 2


class ExponentialKernel(Kernel):

    def get_gram(self, X, Z):
        lengthscale = self._match_ref(self.lengthscale, X)
        scale = self._match_ref(self.scale, X)
        K_xz = torch.exp(-0.5 * torch.cdist(X / lengthscale, Z / lengthscale, p=2.0) ** 1)
        return K_xz * scale ** 2


class GammaExponentialKernel(Kernel):
    def get_gram(self, X, Z):
        lengthscale = self._match_ref(self.lengthscale, X)
        scale = self._match_ref(self.scale, X)
        hypers = self._match_ref(self.hypers, X)
        K_xz = torch.exp(
            -0.5
            * torch.cdist(X / lengthscale, Z / lengthscale, p=2.0)
            ** (1 + (1 / (1 + hypers ** 2)))
        )
        return K_xz * scale ** 2


class MultivariateGaussianKernel(Kernel):

    def get_gram(self, X, Z):
        lengthscale = self._match_ref(self.lengthscale, X)
        scale = self._match_ref(self.scale, X)
        K_xz = torch.exp(-0.5 * torch.cdist(X @ lengthscale, Z @ lengthscale, p=2.0) ** 2)
        return K_xz * scale ** 2


class LinearKernel(Kernel):

    def get_gram(self, X, Z):
        lengthscale = self._match_ref(self.lengthscale, X)
        return X * lengthscale @ (Z * lengthscale).T


# Replaces get_nuclear_kernel (for Gaussian kernel wih N(0,sigma)) measure
class NuclearGaussianKernel(Kernel):

    def __init__(self, lengthscale, scale, sigma):
        super().__init__(lengthscale, scale)
        self.sigma = sigma

    def get_gram(self, X, Z):
        d = X.size()[1]

        lengthscale = self._match_ref(self.lengthscale, X)
        scale = self._match_ref(self.scale, X)
        sigma = self._match_ref(self.sigma, X)

        eye_d = torch.eye(d, device=X.device, dtype=X.dtype)

        M = torch.diag(1 / lengthscale ** 2)
        A = 2 * M + eye_d / sigma ** 2
        B_inv = 1 / (1 / (2 * M) + eye_d * sigma ** 2)
        normaliser = torch.diag(A).prod() ** -0.5
        exponent1 = -1 / 2 * torch.cdist(
            X / (lengthscale * 2 ** 0.5),
            Z / (lengthscale * 2 ** 0.5),
            p=2.0,
        ) ** 2
        exponent2 = -1 / 8 * torch.cdist(
            X * torch.diag(B_inv) ** 0.5,
            -Z * torch.diag(B_inv) ** 0.5,
            p=2.0,
        ) ** 2

        return scale ** 4 * normaliser * torch.exp(exponent1 + exponent2) * sigma ** (-d)

    def get_gram_base(self, X, Z):
        lengthscale = self._match_ref(self.lengthscale, X)
        scale = self._match_ref(self.scale, X)
        K_xz = torch.exp(-0.5 * torch.cdist(X / lengthscale, Z / lengthscale, p=2.0) ** 2)
        return K_xz * scale ** 2


class NuclearKernel:
    """
    Parameters
    ----------
    base_kernel:
        Class, an instantiated kernel
    dist:
        torch.distribution, integrating distribution
    """

    def __init__(self, base_kernel, dist, samples):
        self.base_kernel = base_kernel
        self.dist = dist
        self.samples = samples

    def get_gram_approx(self, X: torch.tensor, Z: torch.tensor, rsample=False):
        """Returns approximated gram matrix of nuclear dominant kernel"""
        if rsample:
            U = self.dist.rsample((self.samples,))
        else:
            U = self.dist.sample((self.samples,))

        # Ensure sampled points live on the same device/dtype as X
        U = U.to(device=X.device, dtype=X.dtype if U.is_floating_point() else U.dtype)

        K_xu = self.base_kernel.get_gram(X, U)
        K_uz = self.base_kernel.get_gram(U, Z)
        return K_xu @ K_uz / self.samples

    def get_gram_gaussian(self, X: torch.tensor, Z: torch.tensor):
        """Returns exact gram matrix of Gaussian nuclear dominant kernel kernel"""
        assert self.dist.loc.abs().max() == 0
        d = X.size()[1]

        lengthscale = self.base_kernel.lengthscale.to(
            device=X.device,
            dtype=X.dtype if self.base_kernel.lengthscale.is_floating_point() else self.base_kernel.lengthscale.dtype,
        )
        scale = self.base_kernel.scale.to(
            device=X.device,
            dtype=X.dtype if self.base_kernel.scale.is_floating_point() else self.base_kernel.scale.dtype,
        )
        dist_scale = self.dist.scale.to(
            device=X.device,
            dtype=X.dtype if self.dist.scale.is_floating_point() else self.dist.scale.dtype,
        )

        eye_d = torch.eye(d, device=X.device, dtype=X.dtype)

        M = torch.diag(1 / lengthscale ** 2)
        A = 2 * M + eye_d / dist_scale ** 2
        B_inv = 1 / (1 / (2 * M) + eye_d * dist_scale ** 2)
        normaliser = torch.diag(A).prod() ** -0.5
        exponent1 = -1 / 2 * torch.cdist(
            X / (lengthscale * 2 ** 0.5),
            Z / (lengthscale * 2 ** 0.5),
            p=2.0,
        ) ** 2
        exponent2 = -1 / 8 * torch.cdist(
            X * torch.diag(B_inv) ** 0.5,
            -Z * torch.diag(B_inv) ** 0.5,
            p=2.0,
        ) ** 2

        return scale ** 4 * normaliser * torch.exp(exponent1 + exponent2) * dist_scale ** (-d)

    def get_gram_base(self, X: torch.tensor, Z: torch.tensor):
        """Returns gram matrix of base kernel"""
        return self.base_kernel.get_gram(X, Z)


class ProductKernel:
    """
    Parameters
    ----------
    kernels:
        list of Kernel() objects
    """
    def __init__(self, kernels):
        self.kernels = kernels

    def get_gram(self, X, Z):
        """ X, Z as lists of length len(kernels), 
            each element as N x P_i """
        assert (len(X) == len(Z))

        K = self.kernels[0].get_gram(X[0], Z[0])

        for i in range(1, len(X)):
            K = K * self.kernels[i].get_gram(X[i], Z[i])

        return K            



