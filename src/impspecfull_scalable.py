import torch
from src.GP_utils import *
from src.kernel_utils import median_heuristic
from src.kernels import NuclearKernel, ProductKernel
from copy import deepcopy

class impspec:
    """
    impspec method for estimating posterior moments of average causal effects
    """

    def __init__(self,Kernel_A, Kernel_V, Kernel_W = None, dim_A = 1, dim_V = 1, dim_W = 1,  samples = 10**5, 
                 lengthscale_V_init = 1.0, scale_V_init = 1.0, noise_Y_init = -1.0,
                 lengthscale_A_init = 1.0, scale_A_init = 1.0, noise_feat_init = -2.0,
                 lengthscale_W_init = 1.0):

        d,p,k = dim_V, dim_A, dim_W
        
        # Initialising hypers        
        base_kernel_V = Kernel_V(lengthscale = torch.tensor([d**0.5*lengthscale_V_init]).repeat(d).requires_grad_(True), 
                                scale = torch.tensor([scale_V_init], requires_grad = True))
        self.kernel_V = NuclearKernel(base_kernel_V, 
                                                 Normal(torch.zeros(d),torch.ones(d)),
                                                 samples)
        if Kernel_W != None:
            self.kernel_W =  Kernel_W(lengthscale = torch.tensor([k**0.5*lengthscale_W_init]).repeat(k).requires_grad_(True), 
                                scale = torch.tensor([1.0], requires_grad = False))
            self.kernel_WV = ProductKernel([self.kernel_W, self.kernel_V.base_kernel])
        
        else:
            self.kernel_W = []
            self.kernel_WV = self.kernel_V.base_kernel
        self.noise_Y = torch.tensor(noise_Y_init, requires_grad = True).float()
        
        self.kernel_A = Kernel_A(lengthscale =torch.tensor([p**0.5*lengthscale_A_init]).repeat(p).requires_grad_(True),
                                  scale = torch.tensor([scale_A_init], requires_grad = True))
        self.noise_feat = torch.tensor(noise_feat_init, requires_grad = True)

    def print_kernel_params(self):
        """Print all kernel and noise hyperparameters in a readable form."""
    
        def _fmt_tensor(x):
            if isinstance(x, torch.Tensor):
                return x.detach().cpu()
            return x
    
        print("\n=== impspec parameters ===")
    
        # noise terms
        print("\n[Noise parameters]")
        print(f"noise_Y (log-scale):     {_fmt_tensor(self.noise_Y)}")
        print(f"noise_Y (exp):           {_fmt_tensor(torch.exp(self.noise_Y))}")
        print(f"noise_feat (log-scale):  {_fmt_tensor(self.noise_feat)}")
        print(f"noise_feat (exp):        {_fmt_tensor(torch.exp(self.noise_feat))}")
    
        # A-kernel
        print("\n[Kernel_A]")
        if hasattr(self.kernel_A, "lengthscale"):
            print(f"lengthscale:            {_fmt_tensor(self.kernel_A.lengthscale)}")
        if hasattr(self.kernel_A, "scale"):
            print(f"scale:                  {_fmt_tensor(self.kernel_A.scale)}")
        if hasattr(self.kernel_A, "hypers"):
            print(f"hypers:                 {_fmt_tensor(self.kernel_A.hypers)}")
    
        # V-kernel base
        print("\n[Kernel_V.base_kernel]")
        if hasattr(self.kernel_V, "base_kernel"):
            bk = self.kernel_V.base_kernel
            if hasattr(bk, "lengthscale"):
                print(f"lengthscale:            {_fmt_tensor(bk.lengthscale)}")
            if hasattr(bk, "scale"):
                print(f"scale:                  {_fmt_tensor(bk.scale)}")
            if hasattr(bk, "hypers"):
                print(f"hypers:                 {_fmt_tensor(bk.hypers)}")
    
        # Nuclear kernel distribution
        print("\n[Kernel_V.dist]")
        if hasattr(self.kernel_V, "dist"):
            if hasattr(self.kernel_V.dist, "loc"):
                print(f"loc:                    {_fmt_tensor(self.kernel_V.dist.loc)}")
            if hasattr(self.kernel_V.dist, "scale"):
                print(f"scale:                  {_fmt_tensor(self.kernel_V.dist.scale)}")
    
        # W-kernel
        if self.kernel_W != []:
            print("\n[Kernel_W]")
            if hasattr(self.kernel_W, "lengthscale"):
                print(f"lengthscale:            {_fmt_tensor(self.kernel_W.lengthscale)}")
            if hasattr(self.kernel_W, "scale"):
                print(f"scale:                  {_fmt_tensor(self.kernel_W.scale)}")
            if hasattr(self.kernel_W, "hypers"):
                print(f"hypers:                 {_fmt_tensor(self.kernel_W.hypers)}")
    
        print("\n========================\n")
    
    def expand_doA(self, doA, A, intervention_indices):
        """
        Expands doA to match the dimensions of A by repeating doA and interleaving the non-intervention columns from A.
    
        :param doA: Tensor of shape (N, P), where P is the number of intervention indices.
        :param A: Tensor of shape (n0, D), where D is the full dimensionality of the input space.
        :param intervention_indices: List or tensor of indices corresponding to the columns of A that are intervened on.
        :return: Expanded tensor of shape (N * n0, D).
        """
        N, P = doA.shape
        n0, D = A.shape
    
        if len(intervention_indices) != P:
            raise ValueError("The number of intervention_indices must match the second dimension of doA.")
    
        # Create an empty tensor to store the expanded doA
        expanded_doA = torch.empty((N * n0, D))
    
        # Fill in the intervention columns (these are repeated n0 times)
        for i, idx in enumerate(intervention_indices):
            expanded_doA[:, idx] = doA[:, i].repeat(n0)
    
        # Fill in the non-intervention columns (these are interleaved N times)
        average_indices = [j for j in range(D) if j not in intervention_indices]
        for idx in average_indices:
            expanded_doA[:, idx] = A[:, idx].repeat_interleave(N)
    
        return expanded_doA


    def train(
        self,
        Y,
        A,
        V,
        W=None,
        niter=1000,
        learn_rate=0.1,
        reg=1e-3,
        switch_grads_off=True,
        train_feature_lengthscale=True,
        force_PD=False,
        med_heuristic_subsamples=None,
        train_subsamples=None,
    ):
        """
        Lightweight IMPspec training with optional:
            - med_heuristic_subsamples: int or None
                 → subsample size when computing median heuristic
            - train_subsamples: int or None
                 → subsample size per iteration for stochastic training
        """
    
        # Ensure V = [V0, V1]
        if type(V) != list:
            V = [V, V]
    
        n, d = V[1].size()
        Y = Y.reshape(n,)
    
        # ---------------------------------------------------------
        # Helpers: subsample indices & tensors with shared indices
        # ---------------------------------------------------------
        def subsample_indices(N, B):
            if B is None or B >= N:
                return torch.arange(N)
            return torch.randperm(N)[:B]
    
        # ---------------------------------------------------------
        # 1. TRAINING P(Y | V, W)
        # ---------------------------------------------------------
    
        # ---- median heuristic with optional subsampling ----
        if med_heuristic_subsamples is not None:
            idx_mh = subsample_indices(n, med_heuristic_subsamples)
            V1_mh = V[1][idx_mh]
        else:
            V1_mh = V[1]
    
        self.kernel_V.base_kernel.lengthscale = (
            median_heuristic(V1_mh, per_dimension=True)
            .requires_grad_(True)
        )
    
        # ---- Optimiser setup ----
        params_list = [
            self.kernel_V.base_kernel.lengthscale,
            self.kernel_V.base_kernel.scale,
            self.kernel_V.base_kernel.hypers,
            self.noise_Y,
        ]
    
        if W is not None:
            params_list.extend([self.kernel_W.lengthscale, self.kernel_W.hypers])
            WV_full = [W, V[1]]
        else:
            WV_full = V[1]
    
        optimizer = torch.optim.Adam(params_list, lr=learn_rate)
        Losses = torch.zeros(niter)
    
        # ---- Training loop ----
        for i in range(niter):
            optimizer.zero_grad()
    
            if train_subsamples is not None:
                idx = subsample_indices(n, train_subsamples)
                Y_batch = Y[idx]
                V1_batch = V[1][idx]
                if W is not None:
                    W_batch = W[idx]
                    WV = [W_batch, V1_batch]
                else:
                    WV = V1_batch
            else:
                Y_batch = Y
                V1_batch = V[1]
                WV = WV_full
    
            loss = -GPML(
                Y_batch,
                WV,
                self.kernel_WV,
                torch.exp(self.noise_Y),
                force_PD=force_PD,
            )
            Losses[i] = loss.detach()
            loss.backward()
            optimizer.step()
    
            if not i % 1:
                print(f"iter {i} P(Y|V,W) loss:", Losses[i])
    
        # disable grad if desired
        if switch_grads_off:
            for param in params_list:
                param.requires_grad_(False)
    
        # ---------------------------------------------------------
        # 2. TRAINING P(V | A)
        # ---------------------------------------------------------
        nA, p = A.size()
    
        # ---- median heuristic for A ----
        if med_heuristic_subsamples is not None:
            idx_mh_A = subsample_indices(nA, med_heuristic_subsamples)
            A_mh = A[idx_mh_A]
        else:
            A_mh = A
    
        self.kernel_A.lengthscale = (
            median_heuristic(A_mh, per_dimension=True)
            .requires_grad_(True)
        )
    
        params_list = [
            self.kernel_A.hypers,
            self.kernel_A.scale,
            self.noise_feat,
        ]
        if train_feature_lengthscale:
            params_list.append(self.kernel_A.lengthscale)
    
        optimizer = torch.optim.Adam(params_list, lr=learn_rate)
        Losses = torch.zeros(niter)
    
        for i in range(niter):
            optimizer.zero_grad()
    
            if train_subsamples is not None:
                idx = subsample_indices(nA, train_subsamples)
                A_batch = A[idx]
                V0_batch = V[0][idx]
            else:
                A_batch = A
                V0_batch = V[0]
    
            loss = -GPmercerML(
                V0_batch,
                A_batch,
                self.kernel_V,
                self.kernel_A,
                torch.exp(self.noise_feat),
                force_PD=force_PD,
            )
    
            Losses[i] = loss.detach()
            loss.backward()
            optimizer.step()
    
            if not i % 1:
                print(f"iter {i} P(V|A) loss:", Losses[i])
    
        if switch_grads_off:
            for param in params_list:
                param.requires_grad_(False)

            
    """Compute mean of E[Y|do(A)] in A -> V -> Y """
    def post_mean(
        self,
        Y,
        A,
        V,
        doA,
        W=None,
        doW=None,
        reg=1e-3,
        average_doA=False,
        intervention_indices=None,
        mean_mode="product",   # "product" = old behavior, "paired" = aligned pairs only
    ):
        """
        Compute posterior mean E[Y | do(A), do(W)].
    
        Returns
        -------
        mean_mode="product":
            shape (N * N_w, 1)
    
        mean_mode="paired":
            shape (N, 1), requiring len(doA) == len(doW)
        """
    
        if mean_mode not in {"product", "paired"}:
            raise ValueError("mean_mode must be either 'product' or 'paired'.")
    
        # Ensuring V is a list for compatibility with data fusion
        if type(V) != list:
            V = [V, V]
    
        # Dimensions
        n1, n0 = Y.shape[0], A.shape[0]
        N, D = doA.shape[0], A.shape[1]
        Y = Y.reshape(n1, 1)
    
        has_W = (W is not None) and (doW is not None)
    
        if has_W:
            WV = [W, V[1]]
            N_w = len(doW)
            if mean_mode == "paired" and N != N_w:
                raise ValueError("mean_mode='paired' requires len(doA) == len(doW).")
        else:
            WV = V[1]
            N_w = 1
    
        # Getting intervention and average indices and constructing expanded doA
        if average_doA:
            average_indices = [j for j in range(D) if j not in intervention_indices]
            expanded_doA = self.expand_doA(doA, A, intervention_indices)  # (n0*N, D)
        else:
            assert doA.shape[1] == A.shape[1]
            expanded_doA = doA
    
        # Kernel matrices
        K_v0v1 = self.kernel_V.get_gram_base(V[0], V[1])                 # (n0, n1)
        K_wvwv = self.kernel_WV.get_gram(WV, WV)                         # (n1, n1)
        K_aa = self.kernel_A.get_gram(A, A)                              # (n0, n0)
        k_atest = self.kernel_A.get_gram(expanded_doA, A)                # (n0*N, n0) or (N, n0)
    
        K_wv = K_wvwv + (torch.exp(self.noise_Y) + reg) * torch.eye(
            n1, dtype=K_wvwv.dtype, device=K_wvwv.device
        )
        K_a = K_aa + (torch.exp(self.noise_feat) + reg) * torch.eye(
            n0, dtype=K_aa.dtype, device=K_aa.device
        )
    
        # Averaging out selected indices
        if average_doA:
            k_atest = k_atest.reshape(n0, N, n0).mean(0)                 # (N, n0)
    
        # Solves
        beta_a = torch.linalg.solve(K_a, k_atest.T)                      # (n0, N)
        alpha_y = torch.linalg.solve(K_wv, Y)                            # (n1, 1)
    
        # Shared A-side projection: (N, n1)
        A_proj = beta_a.T @ K_v0v1
    
        if not has_W:
            return (A_proj @ alpha_y).reshape(N, 1)
    
        # W-side kernel between training W and intervention doW
        W_proj = self.kernel_W.get_gram(W, doW)                          # (n1, N_w)
        WY_proj = alpha_y * W_proj                                       # (n1, N_w)
    
        if mean_mode == "product":
            return (A_proj @ WY_proj).reshape(N * N_w, 1)
    
        # paired mode: return only diag(A_proj @ WY_proj)
        paired_mean = (A_proj * WY_proj.T).sum(1)                        # (N,)
        return paired_mean.reshape(N, 1)
    
    """Compute var of E[Y|(do(A)] in A -> V -> Y """
    def post_var(
        self,
        Y,
        A,
        V,
        doA,
        doA2=None,
        W=None,
        doW=None,
        doW2=None,
        reg=1e-3,
        latent=True,
        nu=1,
        average_doA=False,
        intervention_indices=None,
        diag=True,
        diag_mode="product",  # "product" = old N*N_w diagonal output, "paired" = aligned N output
    ):
        """
        Compute var / covariance of E[Y | do(A)] in A -> V -> Y, optionally conditioned on W.
    
        Returns
        -------
        diag=False:
            - if N >= N_w: shape (N, M, N_w)
            - else:        shape (N_w, M_w, N)
    
        diag=True, diag_mode="product":
            - shape (N * N_w, 1)   [old behavior]
    
        diag=True, diag_mode="paired":
            - shape (N, 1)         [aligned pairs only; avoids N*N_w work]
        """
    
        # ---------------------------------------------------------
        # Input normalization
        # ---------------------------------------------------------
        if not isinstance(V, (list, tuple)):
            V = [V, V]
    
        if doA2 is None:
            doA2 = doA
    
        has_W = (W is not None) and (doW is not None)
        if has_W and doW2 is None:
            doW2 = doW
    
        if diag_mode not in {"product", "paired"}:
            raise ValueError("diag_mode must be either 'product' or 'paired'.")
    
        n1, n0 = Y.shape[0], A.shape[0]
        N, M, D = doA.shape[0], doA2.shape[0], A.shape[1]
        Y = Y.reshape(n1, 1)
    
        if has_W:
            WV = [W, V[1]]
            N_w = doW.shape[0]
            M_w = doW2.shape[0]
        else:
            WV = V[1]
            N_w = 1
            M_w = 1
    
        if diag:
            if N != M:
                raise ValueError("diag=True requires doA and doA2 to have the same number of rows.")
            if has_W and N_w != M_w:
                raise ValueError("diag=True requires doW and doW2 to have the same number of rows.")
            if diag_mode == "paired" and has_W and N != N_w:
                raise ValueError("diag_mode='paired' requires len(doA) == len(doW).")
    
        same_V = V[0] is V[1]
        same_doA = doA2 is doA
        same_doW = has_W and (doW2 is doW)
    
        # ---------------------------------------------------------
        # Update nuclear dominant kernel
        # ---------------------------------------------------------
        self.kernel_V.dist.scale = nu * V[1].var(0).sqrt()
        self.kernel_V.dist.loc = V[1].mean(0)
    
        noise_Y = torch.exp(self.noise_Y)
        noise_feat = torch.exp(self.noise_feat)
    
        # ---------------------------------------------------------
        # Expand doA if averaging
        # ---------------------------------------------------------
        if average_doA:
            average_indices = [j for j in range(D) if j not in intervention_indices]
            expanded_doA = self.expand_doA(doA, A, intervention_indices)
            expanded_doA2 = expanded_doA if same_doA else self.expand_doA(doA2, A, intervention_indices)
        else:
            assert doA.shape[1] == A.shape[1]
            assert doA2.shape[1] == A.shape[1]
            expanded_doA = doA
            expanded_doA2 = expanded_doA if same_doA else doA2
    
        # ---------------------------------------------------------
        # Compute kernel matrices
        # ---------------------------------------------------------
        R_vv = self.kernel_V.get_gram_approx(V[1], V[1])  # (n1, n1)
    
        if same_V:
            K_v_shared = self.kernel_V.get_gram_base(V[1], V[1])  # reuse when V[0] is V[1]
            K_v0v1 = K_v_shared
            K_v0v0 = K_v_shared
        else:
            K_v0v1 = self.kernel_V.get_gram_base(V[0], V[1])      # (n0, n1)
            K_v0v0 = self.kernel_V.get_gram_base(V[0], V[0])      # (n0, n0)
    
        K_wvwv = self.kernel_WV.get_gram(WV, WV)                  # (n1, n1)
        K_aa = self.kernel_A.get_gram(A, A)                       # (n0, n0)
    
        k_atest = self.kernel_A.get_gram(expanded_doA, A)
        if average_doA:
            k_atest = k_atest.reshape(n0, N, n0).mean(0)          # (N, n0)
    
        if same_doA:
            k_atest2 = k_atest
        else:
            k_atest2 = self.kernel_A.get_gram(expanded_doA2, A)
            if average_doA:
                k_atest2 = k_atest2.reshape(n0, M, n0).mean(0)    # (M, n0)
    
        K_wv = K_wvwv + (noise_Y + reg) * torch.eye(n1, dtype=K_wvwv.dtype, device=K_wvwv.device)
        K_a = K_aa + (noise_feat + reg) * torch.eye(n0, dtype=K_aa.dtype, device=K_aa.device)
    
        if has_W:
            K_wtestwtest = self.kernel_W.get_gram(doW, doW2)      # (N_w, M_w)
            k_wtest = self.kernel_W.get_gram(doW, W)              # (N_w, n1)
            k_wtest2 = k_wtest if same_doW else self.kernel_W.get_gram(doW2, W)  # (M_w, n1)
        else:
            K_wtestwtest = torch.ones((1, 1), dtype=Y.dtype, device=Y.device)
            k_wtest = torch.ones((1, n1), dtype=Y.dtype, device=Y.device)
            k_wtest2 = k_wtest
    
        # ---------------------------------------------------------
        # Solve systems via Cholesky (instead of repeated solve / inv)
        # ---------------------------------------------------------
        L_a = torch.linalg.cholesky(K_a)
        L_wv = torch.linalg.cholesky(K_wv)
    
        beta_a = torch.cholesky_solve(k_atest.T, L_a)             # (n0, N)
        beta_a2 = beta_a if same_doA else torch.cholesky_solve(k_atest2.T, L_a)  # (n0, M)
        alpha_y = torch.cholesky_solve(Y, L_wv)                   # (n1, 1)
    
        # Reused A-side projections
        A_proj = beta_a.T @ K_v0v1                                # (N, n1)
        A_proj2 = A_proj if same_doA else beta_a2.T @ K_v0v1      # (M, n1)
        A_quad = beta_a.T @ K_v0v0 @ beta_a2                      # (N, M)
    
        # ---------------------------------------------------------
        # Get gram matrix on doA,doA2
        # ---------------------------------------------------------
        if average_doA:
            kernel_Aavg = deepcopy(self.kernel_A)
            kernel_Aavg.lengthscale = self.kernel_A.lengthscale[average_indices]
            kernel_Aavg.scale = 1.0
    
            kernel_doA = deepcopy(self.kernel_A)
            kernel_doA.lengthscale = self.kernel_A.lengthscale[intervention_indices]
    
            Aavg = A[:, average_indices].reshape(n0, len(average_indices))
            K_Aavg = kernel_Aavg.get_gram(Aavg, Aavg).mean()
            K_doA = kernel_doA.get_gram(doA, doA2)
            K_atestatest = K_Aavg * K_doA
        else:
            K_atestatest = self.kernel_A.get_gram(doA, doA2)
    
        # ---------------------------------------------------------
        # Hadamard term from original formula, but without naive inverse
        # H = K_wv^{-1} * R_vv   (elementwise product)
        # ---------------------------------------------------------
        K_wv_inv = torch.cholesky_inverse(L_wv)
        H = K_wv_inv * R_vv
    
        # ---------------------------------------------------------
        # Full covariance branch
        # ---------------------------------------------------------
        if not diag:
            kpost_atest = K_atestatest - (k_atest @ beta_a2)      # (N, M)
    
            # Return N_w slices of (N x M)
            if N >= N_w:
                posterior_variance = torch.zeros((N, M, N_w), dtype=Y.dtype, device=Y.device)
    
                for w in range(N_w):
                    kw1 = k_wtest[w].reshape(n1, 1)               # (n1, 1)
                    kw2 = k_wtest2[w].reshape(n1, 1)              # (n1, 1)
    
                    # do NOT mutate alpha_y across iterations
                    alpha_y_w1 = alpha_y * kw1
                    alpha_y_w2 = alpha_y * kw2
    
                    V1 = kpost_atest * (alpha_y_w1.T @ R_vv @ alpha_y_w2).view(-1)
    
                    B_scalar = (kw1.T @ H @ kw2).view(-1)
                    V2 = kpost_atest * (K_v0v0[0, 0] * K_wtestwtest[w, w] - B_scalar)
    
                    rhs = kw2 * K_v0v1.T                          # (n1, n0)
                    solved = torch.cholesky_solve(rhs, L_wv)      # (n1, n0)
                    DDKvv = kw1 * solved                          # (n1, n0)
    
                    V3 = A_quad * K_wtestwtest[w, w] - (A_proj @ (DDKvv @ beta_a2))
    
                    if not latent:
                        V3 = V3 + noise_Y * (torch.cdist(doA, doA2) == 0).to(V3.dtype)
    
                    posterior_variance[..., w] = V1 + V2 + V3
    
            # Return N slices of (N_w x M_w)
            else:
                posterior_variance = torch.zeros((N_w, M_w, N), dtype=Y.dtype, device=Y.device)
    
                alpha_y_w1 = alpha_y * k_wtest.T                  # (n1, N_w)
                alpha_y_w2 = alpha_y * k_wtest2.T                 # (n1, M_w)
    
                W_quad = alpha_y_w1.T @ R_vv @ alpha_y_w2         # (N_w, M_w)
                B_mat = k_wtest @ H @ k_wtest2.T                  # (N_w, M_w)
    
                for a in range(N):
                    gamma_a = k_wtest * A_proj[a].unsqueeze(0)    # (N_w, n1)
                    gamma_a2 = k_wtest2 * A_proj2[a].unsqueeze(0) # (M_w, n1)
    
                    solved = torch.cholesky_solve(gamma_a2.T, L_wv)   # (n1, M_w)
                    cross = gamma_a @ solved                           # (N_w, M_w)
    
                    V1 = kpost_atest[a, a] * W_quad
                    V2 = kpost_atest[a, a] * (K_v0v0[0, 0] * K_wtestwtest - B_mat)
                    V3 = A_quad[a, a] * K_wtestwtest - cross
    
                    if not latent:
                        V3 = V3 + noise_Y * (torch.cdist(doW, doW2) == 0).to(V3.dtype)
    
                    posterior_variance[..., a] = V1 + V2 + V3
    
            if N == 1 or N_w == 1:
                posterior_variance = posterior_variance[..., 0]
    
            return posterior_variance
    
        # ---------------------------------------------------------
        # Diagonal-only branch
        # ---------------------------------------------------------
        kpost_atest = K_atestatest.diag() - (beta_a2 * k_atest.T).sum(0)  # reuses beta_a2; no extra solve
    
        alpha_y_w1 = alpha_y * k_wtest.T                          # (n1, N_w)
        alpha_y_w2 = alpha_y * k_wtest2.T                         # (n1, M_w)
    
        W_quad_diag = (alpha_y_w1 * (R_vv @ alpha_y_w2)).sum(0)  # diag(alpha_y_w1^T R alpha_y_w2)
        B_diag = (k_wtest * (H @ k_wtest2.T).T).sum(1)           # diag(k_wtest H k_wtest2^T)
    
        W_kernel_diag = K_wtestwtest.diag()
        A_kernel_diag = ((K_v0v0 @ beta_a2) * beta_a).sum(0)
    
        # Efficient paired mode: returns N outputs instead of N*N_w
        if diag_mode == "paired":
            if has_W:
                gamma1 = A_proj * k_wtest                         # (N, n1)
                gamma2 = A_proj2 * k_wtest2                       # (N, n1)
                solved = torch.cholesky_solve(gamma2.T, L_wv).T   # (N, n1)
                cross_diag = (gamma1 * solved).sum(1)             # (N,)
            else:
                solved = torch.cholesky_solve(A_proj2.T, L_wv).T
                cross_diag = (A_proj * solved).sum(1)
    
            V1 = kpost_atest * W_quad_diag
            V2 = kpost_atest * (K_v0v0[0, 0] * W_kernel_diag - B_diag)
            V3 = A_kernel_diag * W_kernel_diag - cross_diag
    
            if not latent:
                V3 = V3 + noise_Y
    
            posterior_variance = (V1 + V2 + V3).reshape(N, 1)
            return posterior_variance
    
        # Old-style product diagonal, but without giant repeated tensors
        cross_aw = torch.empty((N, N_w), dtype=Y.dtype, device=Y.device)
    
        if N <= N_w:
            for a in range(N):
                gamma1 = k_wtest * A_proj[a].unsqueeze(0)         # (N_w, n1)
                gamma2 = k_wtest2 * A_proj2[a].unsqueeze(0)       # (N_w, n1)
                solved = torch.cholesky_solve(gamma2.T, L_wv).T   # (N_w, n1)
                cross_aw[a] = (gamma1 * solved).sum(1)
        else:
            for w in range(N_w):
                gamma1 = A_proj * k_wtest[w].unsqueeze(0)         # (N, n1)
                gamma2 = A_proj2 * k_wtest2[w].unsqueeze(0)       # (N, n1)
                solved = torch.cholesky_solve(gamma2.T, L_wv).T   # (N, n1)
                cross_aw[:, w] = (gamma1 * solved).sum(1)
    
        V1 = torch.kron(kpost_atest, W_quad_diag)
        V2 = torch.kron(kpost_atest, K_v0v0[0, 0] * W_kernel_diag - B_diag)
        V3 = torch.kron(A_kernel_diag, W_kernel_diag) - cross_aw.reshape(-1)
    
        if not latent:
            V3 = V3 + noise_Y
    
        posterior_variance = (V1 + V2 + V3).reshape(N * N_w, 1)
        return posterior_variance
    
        def nystrom_sample(self,Y,V,A,doA, reg = 1e-4, features = 100, samples = 10**3, nu = 1):
    
            ### NOT COMPATIBLE WITH TWO DATASETS, AVERAGING, OR W
                
            # Set up
            n = len(Y)
            Y = Y.reshape(n,1)
            ntest = len(doA)
            
            # Updating nuclear dominant kernel
            self.kernel_V.dist.scale = nu*V.var(0)**0.5
            self.kernel_V.dist.loc = V.mean(0)
            
            # Getting gram matrices
            U = self.kernel_V.dist.sample((features,)).detach()
            K_uu = self.kernel_V.get_gram_base(U,U).detach()
            K_vu = self.kernel_V.get_gram_base(V,U).detach()
            K_vv = self.kernel_V.get_gram_base(V,V).detach()
            K_aa = self.kernel_A.get_gram(A,A).detach()
            
            # Getting eignefunctions and eigenvalues
            eigs,vecs = torch.linalg.eig(K_uu/samples)
            eigs,vecs = eigs.real.abs(), vecs.real
            
            # Extending to datapoints
            Phi_v = samples**-0.5*K_vu @ (vecs / eigs)
            Phi_v_tilde = Phi_v @ eigs.diag()**0.5
            Phi_v_tilde2 = Phi_v @ eigs.diag()
            
            # Getting moments of f
            K_v = K_vv + (torch.exp(self.noise_Y)+reg)*torch.eye(n)
            alpha_y = torch.linalg.solve(K_v,Y)
            alpha_v = torch.linalg.solve(K_v, Phi_v_tilde2)
            mu_f = (Phi_v_tilde2.T @ alpha_y).detach()  # nfeateres x 1
            C_f = (eigs.diag() - Phi_v_tilde2.T @ alpha_v).detach() # nfeatures x nfeatures
            C_f = 0.5*(C_f + C_f.T)
            eigs_f,vecs_f = torch.linalg.eig(C_f)
            eigs_f,vecs_f = eigs_f.real.abs(),vecs_f.real
            C_fhalf = vecs_f @ eigs_f.diag()**0.5
            
            # Getting moments of tilde phi_v
            k_atesta = self.kernel_A.get_gram(doA,A).detach()
            K_a = K_aa + (torch.exp(self.noise_feat)+reg)*torch.eye(n)
            kpost_atest = GPpostvar(A, doA, self.kernel_A, torch.exp(self.noise_feat), latent = True).detach()
            kpost_atest_noise = GPpostvar(A, doA, self.kernel_A, torch.exp(self.noise_feat), latent = False).detach()
            mu_l = (Phi_v.T @ torch.linalg.solve(K_a,k_atesta.T)).detach()  # nfeatures x ntest 
            C_l = kpost_atest.diag().detach() # ntest x 1 (dont need off-diagonals)
            C_l_noise = kpost_atest_noise.diag().detach() # ntest x 1 (dont need off-diagonals)
            
            # Getting samples of f
            #F_s = MultivariateNormal(mu_f,C_f).sample((samples,)) # nsamples x ntest
            epsilon = Normal(torch.zeros(features),torch.ones(features)).sample((samples,))
            F_s = mu_f.T+epsilon @ C_fhalf.T
            Phi_vs = Normal(mu_l,C_l).sample((samples,)) # nsamples x nfeat # ntest
            Phi_vs_noise = Normal(mu_l,C_l_noise).sample((samples,)) # nsamples x nfeat # ntest
            EYdoA_sample = (F_s[...,None]*Phi_vs).sum(1) # nsamples x ntest
            YdoA_sample = (F_s[...,None]*Phi_vs_noise).sum(1) + Normal(0,torch.exp(self.noise_Y)**0.5).sample((samples,ntest)) # nsamples x ntest
    
            return EYdoA_sample, YdoA_sample
        
    def frequentist_calibrate(self, Y, V, A, doA, W = None, doW = None, nulist = [], 
                              niter = 500, learn_rate = 0.1, reg = 1e-4, force_PD = False, levels = [],
                              bootstrap_replications = 20, retrain_hypers = False, 
                              retrain_iters = 500, retrain_lr = 0.1, sample_split = False, train_cal_split = 0.5,
                              marginal_loss = False, seed=0, average_doA = False, intervention_indices = None, scale_var = False): 
        
            
        
            # Set up
            if type(V) == list:
                two_datasets = True
            else:
                V = [V,V]
                two_datasets = False
            if W!= None:
                N_w = len(doW)
            else:
                N_w = 1
                
            if levels == []:
                levels = torch.linspace(0,1,101)        
            levels = levels.reshape(len(levels),)
            z_quantiles = Normal(0, 1).icdf(1-(1-levels)/2).reshape(len(levels),1)
            n1,n0 = len(Y),len(A)

            # Specifying base datasets (either by sample splitting or not)
            if sample_split:
                torch.manual_seed(seed)
                shuffle1 = torch.randperm(n1)
                if two_datasets:
                    shuffle0 = torch.randperm(n0)
                else:
                    shuffle0 = shuffle1
                ntr0 = int(n0*train_cal_split)
                ntr1 = int(n1*train_cal_split)
                ncal0 = n0-ntr0
                ncal1 = n1-ntr1
                Ytr,Vtr,Atr = Y[shuffle1][:ntr1],[V[0][shuffle0][:ntr0],V[1][shuffle1][:ntr1]],A[shuffle0][:ntr0]
                Ycal,Vcal,Acal = Y[shuffle1][ntr1:],[V[0][shuffle0][ntr0:],V[1][shuffle1][ntr1:]],A[shuffle0][ntr0:]
                if W!= None:
                    Wtr,Wcal =  W[shuffle1][:ntr1], W[shuffle1][ntr1:]
                else:
                    Wtr,Wcal = None, None
            else:
                Ytr,Vtr,Wtr,Atr  = Y,V,W,A
                Ycal,Vcal,Wcal,Acal = Y,V,W,A
                ncal1,ncal0 = n1,n0
   
            # Training model (for theta(Pn))
            self.train(Ytr, Atr, Vtr, Wtr,
                       reg = reg, niter = niter, learn_rate = learn_rate, switch_grads_off = False,
                      force_PD = force_PD)
            
            # Estimating posterior mean \theta(P_n)
            mean = self.post_mean(Ytr, Atr, Vtr, doA, W = Wtr, doW = doW, reg = reg, 
                                  average_doA = average_doA, intervention_indices = intervention_indices).detach()

            # Retraining hypers for calibration
            if retrain_hypers:
                self.train(Ycal, Acal, Vcal, Wcal,
                   reg = reg, niter = retrain_iters, learn_rate = retrain_lr, switch_grads_off = False,
                          force_PD = force_PD)
            
            # Getting bootstrap indices
            bootstrap_inds1 = [torch.randint(0, ncal1, (ncal1,)) for _ in range(bootstrap_replications)]
            if two_datasets:
                bootstrap_inds0 = [torch.randint(0, ncal0, (ncal0,)) for _ in range(bootstrap_replications)]
            else:
                bootstrap_inds0 = bootstrap_inds1
                

            # Looping over calibration parameter values and bootstrap datasets
            Post_levels = torch.zeros((len(nulist),len(doA)*N_w, len(levels)))
            for b in range(len(bootstrap_inds1)):
                    
                # Getting dataset
                Yb, Vb, Ab = Ycal[bootstrap_inds1[b]], [Vcal[0][bootstrap_inds0[b]],Vcal[1][bootstrap_inds1[b]]], A[bootstrap_inds0[b]]
                if W != None:
                    Wb = W[bootstrap_inds1[b]]
                else:
                    Wb = None
                                    
                # Get posterior mean
                meanb = self.post_mean(Yb, Ab, Vb, doA, W = Wb, doW = doW, reg = reg,
                                       average_doA = average_doA, intervention_indices = intervention_indices).detach()

                # iterating over nulist, get post-var and indicator for is_inside_CI per level and do(Z)xdo(W)
                for k in range(len(nulist)):
                    if scale_var:
                        varb = nulist[k]*self.post_var(Yb, Ab, Vb, doA, W=Wb, doW = doW, reg = reg, latent = True, 
                                         average_doA = average_doA, intervention_indices = intervention_indices).detach()

                    else:
                        varb = self.post_var(Yb, Ab, Vb, doA, W=Wb, doW = doW, reg = reg, latent = True, nu = nulist[k], 
                                         average_doA = average_doA, intervention_indices = intervention_indices).detach()
                    
                    # Get posterior coverage
                    is_inside_region = ((mean - meanb).abs() <= varb**0.5 @ z_quantiles.T).float() # len(doZ) x len(levels)
                    Post_levels[k] += is_inside_region/bootstrap_replications

            # Scoring best model
            Calibration_losses = torch.zeros(len(nulist))
        
            for k in range(len(nulist)):
                if marginal_loss:
                    Calibration_losses[k] = (Post_levels[k].mean(0) - levels).abs().mean()
                else:
                    Calibration_losses[k] = (Post_levels[k] - levels).abs().mean()                  

            return Post_levels, Calibration_losses



    
