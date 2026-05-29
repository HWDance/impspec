import torch

"""
Eigendecomposition helpers
"""

def kernel_approximations(X_train, kernel_params, mc_approx=True, mc_samples=10**3, dist="normal"):
    
    if mc_approx:
        device = X_train.device
        dtype = X_train.dtype if X_train.is_floating_point() else torch.get_default_dtype()

        if dist == "unif":
            measure = torch.distributions.uniform.Uniform(X_train.min(), X_train.max())
        else:
            zero = torch.tensor(0.0, device=device, dtype=dtype)
            one = torch.tensor(1.0, device=device, dtype=dtype)
            measure = torch.distributions.normal.Normal(zero, one)

        X_sample = measure.sample((mc_samples, X_train.shape[1])).to(device=device, dtype=dtype)
        K_s = get_gram_gaussian(X_train, X_sample, kernel_params)
        K_ss = get_gram_gaussian(X_sample, X_sample, kernel_params)
        K_xx_tilde = K_s @ K_s.T / mc_samples

        # Get eigenvalues
        eigs = torch.linalg.eig(K_ss)[0].real / mc_samples
        
        return K_xx_tilde, K_ss, eigs


def get_Gaussian_kernel_eigs(X_train, kernel_params, mc_approx=True, mc_samples=10**3, nu=1):  # 1d case only for P(x) = N(0,1)
    
    device = X_train.device
    dtype = X_train.dtype if X_train.is_floating_point() else torch.get_default_dtype()

    if mc_approx:
        nu_t = torch.as_tensor(nu, device=device, dtype=dtype)
        zero = torch.tensor(0.0, device=device, dtype=dtype)
        measure = torch.distributions.normal.Normal(zero, nu_t)

        X_sample = measure.sample((mc_samples, X_train.shape[1])).to(device=device, dtype=dtype)
        K_sample = get_gram_gaussian(X_sample, X_sample, kernel_params)
        eigs = torch.linalg.eig(K_sample)[0].real / mc_samples
    
    else:
        kp0 = torch.as_tensor(kernel_params[0], device=device, dtype=dtype)
        kp1 = torch.as_tensor(kernel_params[1], device=device, dtype=dtype)

        a = torch.tensor(1.0 / 4.0, device=device, dtype=dtype)
        b = 1.0 / (2.0 * kp1**2)
        c = (a**2 + 2.0 * a * b).sqrt()
        A = a + b + c
        B = b / A
        idx = torch.linspace(0, mc_samples - 1, mc_samples, device=device, dtype=dtype)
        eigs = kp0**2 * (2.0 * a / A).sqrt() * B**idx

    return eigs


"""
Returns median heuristic lengthscale for Gaussian kernel
"""
def median_heuristic(X, per_dimension=False):
    if not per_dimension:
        # Median heuristic for inputs
        Dist = torch.cdist(X, X, p=2.0) ** 2
        Lower_tri = torch.tril(Dist, diagonal=-1).reshape(len(X) ** 2).sort(descending=True)[0]
        Lower_tri = Lower_tri[Lower_tri != 0]
        return (Lower_tri.median() / 2).sqrt()
        
    else:
        medheur = torch.zeros(X.shape[1], device=X.device, dtype=X.dtype)
        for i in range(X.shape[1]):
            Dist = torch.cdist(X[:, i:i+1], X[:, i:i+1], p=2.0) ** 2
            Lower_tri = torch.tril(Dist, diagonal=-1).reshape(len(X) ** 2).sort(descending=True)[0]
            Lower_tri = Lower_tri[Lower_tri != 0]
            medheur[i] = (Lower_tri.median() / 2).sqrt()
        return medheur        


