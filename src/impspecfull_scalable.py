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
                 lengthscale_W_init = 1.0, spectral_family = "gaussian"):

        d,p,k = dim_V, dim_A, dim_W
        
        # Initialising hypers        
        base_kernel_V = Kernel_V(lengthscale = torch.tensor([d**0.5*lengthscale_V_init]).repeat(d).requires_grad_(True), 
                                scale = torch.tensor([scale_V_init], requires_grad = True))
        if spectral_family == "gaussian":
            dist = Normal(torch.zeros(d),torch.ones(d))
        else:
            dist = Laplace(torch.zeros(d),torch.ones(d))
        self.kernel_V = NuclearKernel(base_kernel_V, 
                                                 dist,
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

    def to(self, device):
        """Move all internal tensors/parameters to the requested device."""
    
        def _move_tensor(x):
            if isinstance(x, torch.Tensor):
                req = x.requires_grad
                return x.detach().to(device).requires_grad_(req)
            return x
    
        # noises
        self.noise_Y = _move_tensor(self.noise_Y)
        self.noise_feat = _move_tensor(self.noise_feat)
    
        # kernel_A
        if hasattr(self.kernel_A, "lengthscale"):
            self.kernel_A.lengthscale = _move_tensor(self.kernel_A.lengthscale)
        if hasattr(self.kernel_A, "scale"):
            self.kernel_A.scale = _move_tensor(self.kernel_A.scale)
        if hasattr(self.kernel_A, "hypers"):
            self.kernel_A.hypers = _move_tensor(self.kernel_A.hypers)
    
        # kernel_V base kernel
        if hasattr(self.kernel_V, "base_kernel"):
            bk = self.kernel_V.base_kernel
            if hasattr(bk, "lengthscale"):
                bk.lengthscale = _move_tensor(bk.lengthscale)
            if hasattr(bk, "scale"):
                bk.scale = _move_tensor(bk.scale)
            if hasattr(bk, "hypers"):
                bk.hypers = _move_tensor(bk.hypers)
    
        # kernel_V distribution
        if hasattr(self.kernel_V, "dist"):
            if hasattr(self.kernel_V.dist, "loc"):
                self.kernel_V.dist.loc = self.kernel_V.dist.loc.to(device)
            if hasattr(self.kernel_V.dist, "scale"):
                self.kernel_V.dist.scale = self.kernel_V.dist.scale.to(device)
    
        # kernel_W
        if self.kernel_W != []:
            if hasattr(self.kernel_W, "lengthscale"):
                self.kernel_W.lengthscale = _move_tensor(self.kernel_W.lengthscale)
            if hasattr(self.kernel_W, "scale"):
                self.kernel_W.scale = _move_tensor(self.kernel_W.scale)
            if hasattr(self.kernel_W, "hypers"):
                self.kernel_W.hypers = _move_tensor(self.kernel_W.hypers)
    
        return self 
        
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
    
            if not i % 10:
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
    
            if not i % 10:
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
    
    # ---------------------------------------------------------------------
    # Helper methods to add inside `impspec`
    # ---------------------------------------------------------------------
    
    def _nrows(self, X):
        return X[0].shape[0] if isinstance(X, (list, tuple)) else X.shape[0]
    
    
    def _take_rows(self, X, idx):
        if isinstance(X, (list, tuple)):
            return [x[idx] for x in X]
        return X[idx]
    
    
    def _choose_landmark_idx(self, n, m, device, seed=None):
        if m is None or m >= n:
            return torch.arange(n, device=device)
        if seed is None:
            return torch.randperm(n, device=device)[:m]
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))
        return torch.randperm(n, generator=g, device=device)[:m]
    
    
    def _psd_inv_sqrt(self, M, jitter=1e-6):
        """
        Compute (M + jitter I)^(-1/2) for a small PSD matrix M.
        """
        M = 0.5 * (M + M.T)
        eye = torch.eye(M.shape[0], dtype=M.dtype, device=M.device)
        evals, evecs = torch.linalg.eigh(M + jitter * eye)
        evals = evals.clamp_min(jitter)
        inv_sqrt = evecs @ torch.diag(evals.rsqrt()) @ evecs.T
        return inv_sqrt
    
    
    def _nystrom_features(self, gram_fn, X_train, m, landmark_idx=None, jitter=1e-6, seed=None):
        """
        Build Nyström features Phi_train = K(X,Z) K(Z,Z)^(-1/2).
    
        Returns
        -------
        Phi_train : (n, m_eff)
        Z         : landmark inputs
        W_inv_sqrt: (m_eff, m_eff)
        landmark_idx
        """
        n = self._nrows(X_train)
        device = X_train[0].device if isinstance(X_train, (list, tuple)) else X_train.device
    
        if landmark_idx is None:
            landmark_idx = self._choose_landmark_idx(n, m, device=device, seed=seed)
    
        Z = self._take_rows(X_train, landmark_idx)
        C = gram_fn(X_train, Z)         # (n, m)
        W = gram_fn(Z, Z)               # (m, m)
        W_inv_sqrt = self._psd_inv_sqrt(W, jitter=jitter)
        Phi_train = C @ W_inv_sqrt      # (n, m)
        return Phi_train, Z, W_inv_sqrt, landmark_idx
    
    
    def _nystrom_cross_features(self, gram_fn, X, Z, W_inv_sqrt):
        """
        Cross features Phi_X = K(X,Z) K(Z,Z)^(-1/2).
        """
        return gram_fn(X, Z) @ W_inv_sqrt
    
    
    def _low_rank_solve(self, Phi, sigma2, rhs, jitter=1e-6):
        """
        Solve (sigma2 I + Phi Phi^T) x = rhs using Woodbury.
    
        Phi : (n, m)
        rhs : (n, r)
        returns x : (n, r)
    
        Complexity:
          O(n m^2 + m^3 + n m r + m^2 r)
        """
        if rhs.ndim == 1:
            rhs = rhs.reshape(-1, 1)
    
        sigma2 = torch.as_tensor(sigma2, dtype=Phi.dtype, device=Phi.device).reshape(())
        if sigma2 <= 0:
            raise ValueError("sigma2 must be positive in _low_rank_solve.")
    
        n, m = Phi.shape
        eye_m = torch.eye(m, dtype=Phi.dtype, device=Phi.device)
        inv_sigma2 = 1.0 / sigma2
    
        S = eye_m + inv_sigma2 * (Phi.T @ Phi)              # (m, m)
        L = torch.linalg.cholesky(S + jitter * eye_m)
    
        tmp = Phi.T @ rhs                                   # (m, r)
        tmp = torch.cholesky_solve(tmp, L)                  # (m, r)
    
        out = inv_sigma2 * rhs - (inv_sigma2 ** 2) * (Phi @ tmp)
        return out
    
    
    def _get_R_nystrom_features(
        self,
        V1,
        m_R,
        landmark_idx_R=None,
        jitter=1e-6,
        seed=None,
        fallback_to_base=True,
    ):
        """
        Build low-rank factor Psi_R such that R_vv ≈ Psi_R Psi_R^T.
    
        Preferred route:
          use self.kernel_V.get_gram_approx(X, Z) if available pairwise.
    
        Fallback:
          use self.kernel_V.get_gram_base(X, Z), which is cheaper/scalable but
          changes the R_vv term approximation.
        """
        n = V1.shape[0]
        device = V1.device
    
        if landmark_idx_R is None:
            landmark_idx_R = self._choose_landmark_idx(n, m_R, device=device, seed=seed)
    
        Z_R = V1[landmark_idx_R]
    
        used_base_fallback = False
        try:
            C_R = self.kernel_V.get_gram_approx(V1, Z_R)
            W_R = self.kernel_V.get_gram_approx(Z_R, Z_R)
        except Exception:
            if not fallback_to_base:
                raise RuntimeError(
                    "kernel_V.get_gram_approx(X, Z) is not available pairwise. "
                    "Either implement it or set fallback_to_base=True."
                )
            used_base_fallback = True
            C_R = self.kernel_V.get_gram_base(V1, Z_R)
            W_R = self.kernel_V.get_gram_base(Z_R, Z_R)
    
        W_R_inv_sqrt = self._psd_inv_sqrt(W_R, jitter=jitter)
        Psi_R = C_R @ W_R_inv_sqrt
        return Psi_R, Z_R, W_R_inv_sqrt, landmark_idx_R, used_base_fallback
    
    
    def _diag_hadamard_solve_term_nystrom(
        self,
        Phi_wv,
        sigma2_wv,
        Psi_R,
        k_left,
        k_right,
        jitter=1e-6,
        feature_chunk_size=8,
    ):
        """
        Compute diag( k_left (K_wv^{-1} ⊙ R_vv) k_right^T ) without forming K_wv^{-1} or H.
    
        If R_vv ≈ sum_{ell=1}^r psi_ell psi_ell^T, then
          K_wv^{-1} ⊙ R_vv ≈ sum_ell diag(psi_ell) K_wv^{-1} diag(psi_ell)
    
        Inputs
        ------
        Phi_wv   : (n1, m_wv), low-rank features for K_wv base part
        sigma2_wv: scalar > 0
        Psi_R    : (n1, r), low-rank factor for R_vv
        k_left   : (N_w, n1)
        k_right  : (M_w, n1), expected aligned with k_left in diag use
        """
        n1, r = Psi_R.shape
        Nw = k_left.shape[0]
        Mw = k_right.shape[0]
        if Nw != Mw:
            raise ValueError("_diag_hadamard_solve_term_nystrom expects aligned k_left/k_right.")
    
        out = torch.zeros(Nw, dtype=Psi_R.dtype, device=Psi_R.device)
    
        for s in range(0, r, feature_chunk_size):
            e = min(s + feature_chunk_size, r)
            psi = Psi_R[:, s:e]  # (n1, c)
            c = psi.shape[1]
    
            lhs = k_left.T.unsqueeze(2) * psi.unsqueeze(1)    # (n1, Nw, c)
            rhs = k_right.T.unsqueeze(2) * psi.unsqueeze(1)   # (n1, Nw, c)
    
            rhs_flat = rhs.reshape(n1, Nw * c)
            solved = self._low_rank_solve(Phi_wv, sigma2_wv, rhs_flat, jitter=jitter)
            solved = solved.reshape(n1, Nw, c)
    
            out = out + (lhs * solved).sum(dim=0).sum(dim=1)
    
        return out
    
    
    # ---------------------------------------------------------------------
    # Nyström posterior mean
    # ---------------------------------------------------------------------
    def post_mean_nystrom(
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
        mean_mode="product",    # "product" or "paired"
        m_A=256,
        m_V=256,
        m_WV=256,
        landmark_idx_A=None,
        landmark_idx_V=None,
        landmark_idx_WV=None,
        jitter=1e-6,
        seed=None,
    ):
        """
        Nyström approximation to post_mean.
    
        Approximated objects
        --------------------
        K_aa     ≈ Phi_A Phi_A^T
        K_wvwv   ≈ Phi_WV Phi_WV^T
        K_v0v1   ≈ Phi_V0 Phi_V1^T
    
        Exact small objects kept exact
        ------------------------------
        K_A(doA, A), K_W(W, doW), K_A(doA, doA)
    
        Complexity (excluding raw kernel evaluation cost)
        -------------------------------------------------
        Build factors:
          O(n0 m_A^2 + m_A^3 + n1 m_WV^2 + m_WV^3 + (n0+n1) m_V^2 + m_V^3)
    
        Solves / projections:
          O(n0 N m_A + n1 m_WV + N n0 m_V + n1 N_w m_V + N N_w m_V)
    
        Memory:
          O(n0 m_A + n1 m_WV + (n0+n1) m_V)
        """
        if mean_mode not in {"product", "paired"}:
            raise ValueError("mean_mode must be either 'product' or 'paired'.")
    
        if not isinstance(V, (list, tuple)):
            V = [V, V]
    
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
    
        # Expand doA if averaging
        if average_doA:
            average_indices = [j for j in range(D) if j not in intervention_indices]
            expanded_doA = self.expand_doA(doA, A, intervention_indices)
        else:
            if doA.shape[1] != A.shape[1]:
                raise ValueError("doA must have the same number of columns as A.")
            expanded_doA = doA
    
        # --- A-side Nyström ---
        Phi_A, Z_A, W_A_inv_sqrt, _ = self._nystrom_features(
            self.kernel_A.get_gram,
            A,
            m=m_A,
            landmark_idx=landmark_idx_A,
            jitter=jitter,
            seed=seed,
        )
    
        # --- WV-side Nyström ---
        Phi_WV, Z_WV, W_WV_inv_sqrt, _ = self._nystrom_features(
            self.kernel_WV.get_gram,
            WV,
            m=m_WV,
            landmark_idx=landmark_idx_WV,
            jitter=jitter,
            seed=seed,
        )
    
        # --- V-side Nyström (use landmarks from V[1]) ---
        Phi_V1, Z_V, W_V_inv_sqrt, _ = self._nystrom_features(
            self.kernel_V.get_gram_base,
            V[1],
            m=m_V,
            landmark_idx=landmark_idx_V,
            jitter=jitter,
            seed=seed,
        )
        Phi_V0 = self._nystrom_cross_features(
            self.kernel_V.get_gram_base,
            V[0],
            Z_V,
            W_V_inv_sqrt,
        )
    
        # Exact small cross-kernel on A-side
        k_atest = self.kernel_A.get_gram(expanded_doA, A)
        if average_doA:
            k_atest = k_atest.reshape(n0, N, n0).mean(0)  # (N, n0)
    
        sigma2_A = (torch.exp(self.noise_feat) + reg).reshape(())
        sigma2_WV = (torch.exp(self.noise_Y) + reg).reshape(())
    
        beta_a = self._low_rank_solve(Phi_A, sigma2_A, k_atest.T, jitter=jitter)   # (n0, N)
        alpha_y = self._low_rank_solve(Phi_WV, sigma2_WV, Y, jitter=jitter)         # (n1, 1)
    
        # Small A-side representation: beta_a^T K_v0v1 ≈ (beta_a^T Phi_V0) Phi_V1^T
        A_small = beta_a.T @ Phi_V0                # (N, m_V)
    
        if not has_W:
            V_small_y = Phi_V1.T @ alpha_y         # (m_V, 1)
            return (A_small @ V_small_y).reshape(N, 1)
    
        W_proj = self.kernel_W.get_gram(W, doW)    # (n1, N_w)
        weighted_y = alpha_y * W_proj              # (n1, N_w)
        V_small_weighted = Phi_V1.T @ weighted_y   # (m_V, N_w)
    
        if mean_mode == "product":
            return (A_small @ V_small_weighted).reshape(N * N_w, 1)
    
        paired_mean = (A_small * V_small_weighted.T).sum(dim=1)
        return paired_mean.reshape(N, 1)
    
    
    # ---------------------------------------------------------------------
    # Nyström posterior variance (diagonal-focused / scalable)
    # ---------------------------------------------------------------------
    def post_var_nystrom(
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
        nu=1.0,
        average_doA=False,
        intervention_indices=None,
        diag=True,
        diag_mode="product",    # "product" or "paired"
        m_A=256,
        m_V=256,
        m_WV=256,
        m_R=None,
        landmark_idx_A=None,
        landmark_idx_V=None,
        landmark_idx_WV=None,
        landmark_idx_R=None,
        jitter=1e-6,
        seed=None,
        fallback_to_base_for_R=True,
        feature_chunk_size=8,
    ):
        """
        Nyström approximation to post_var.
    
        Approximated objects
        --------------------
        K_aa      ≈ Phi_A Phi_A^T
        K_wvwv    ≈ Phi_WV Phi_WV^T
        K_v0v1    ≈ Phi_V0 Phi_V1^T
        K_v0v0    ≈ Phi_V0 Phi_V0^T
        R_vv      ≈ Psi_R Psi_R^T
    
        Exact small objects kept exact
        ------------------------------
        K_A(doA, A), K_A(doA2, A), K_A(doA, doA2),
        K_W(doW, W), K_W(doW2, W), K_W(doW, doW2)
    
        Important note
        --------------
        This implementation is deployment-safe for the scalable regime actually used
        in practice: diagonal variances / paired diagonals. For diag=False the method
        raises NotImplementedError rather than silently shipping an unvetted approximation.
    
        Complexity (diag=True)
        ----------------------
        Precompute low-rank factors:
          O(n0 m_A^2 + m_A^3
            + n1 m_WV^2 + m_WV^3
            + (n0+n1) m_V^2 + m_V^3
            + n1 m_R^2 + m_R^3)
    
        Main solves/projections:
          O(n0 N m_A + n0 M m_A
            + n1 m_WV
            + N n0 m_V + M n0 m_V
            + n1 N_w m_R
            + m_R * [n1 m_WV N_w + m_WV^2 N_w]  )   for B_diag
          plus cross term:
            paired mode:  O(n1 m_WV N + m_WV^2 N + N n1)
            product mode: O(min(N, N_w) * (n1 m_WV max(N, N_w) + m_WV^2 max(N, N_w)))
    
        Memory:
          O(n0 m_A + n1 (m_WV + m_R) + (n0+n1) m_V + N n1)
        """
        if not diag:
            raise NotImplementedError(
                "post_var_nystrom currently supports diag=True only. "
                "This is intentional to avoid shipping an unvalidated full-covariance approximation."
            )
    
        if diag_mode not in {"product", "paired"}:
            raise ValueError("diag_mode must be either 'product' or 'paired'.")
    
        if not isinstance(V, (list, tuple)):
            V = [V, V]
    
        if doA2 is None:
            doA2 = doA
    
        has_W = (W is not None) and (doW is not None)
        if has_W and doW2 is None:
            doW2 = doW
    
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
    
        if N != M:
            raise ValueError("diag=True requires doA and doA2 to have the same number of rows.")
        if has_W and N_w != M_w:
            raise ValueError("diag=True requires doW and doW2 to have the same number of rows.")
        if diag_mode == "paired" and has_W and N != N_w:
            raise ValueError("diag_mode='paired' requires len(doA) == len(doW).")
    
        same_doA = doA2 is doA
        same_doW = has_W and (doW2 is doW)
    
        # Keep your nuclear-kernel state update, but do not build dense matrices from it.
        self.kernel_V.dist.scale = nu * V[1].var(0).sqrt()
        self.kernel_V.dist.loc = V[1].mean(0)
    
        sigma2_WV = (torch.exp(self.noise_Y) + reg).reshape(())
        sigma2_A = (torch.exp(self.noise_feat) + reg).reshape(())
        noise_Y = torch.exp(self.noise_Y).reshape(())
    
        if m_R is None:
            m_R = m_V
    
        # Expand doA if averaging
        if average_doA:
            average_indices = [j for j in range(D) if j not in intervention_indices]
            expanded_doA = self.expand_doA(doA, A, intervention_indices)
            expanded_doA2 = expanded_doA if same_doA else self.expand_doA(doA2, A, intervention_indices)
        else:
            if doA.shape[1] != A.shape[1] or doA2.shape[1] != A.shape[1]:
                raise ValueError("doA and doA2 must have the same number of columns as A.")
            expanded_doA = doA
            expanded_doA2 = expanded_doA if same_doA else doA2
    
        # ---------------------------------------------------------
        # Nyström factors
        # ---------------------------------------------------------
        Phi_A, Z_A, W_A_inv_sqrt, _ = self._nystrom_features(
            self.kernel_A.get_gram,
            A,
            m=m_A,
            landmark_idx=landmark_idx_A,
            jitter=jitter,
            seed=seed,
        )
    
        Phi_WV, Z_WV, W_WV_inv_sqrt, _ = self._nystrom_features(
            self.kernel_WV.get_gram,
            WV,
            m=m_WV,
            landmark_idx=landmark_idx_WV,
            jitter=jitter,
            seed=seed,
        )
    
        Phi_V1, Z_V, W_V_inv_sqrt, _ = self._nystrom_features(
            self.kernel_V.get_gram_base,
            V[1],
            m=m_V,
            landmark_idx=landmark_idx_V,
            jitter=jitter,
            seed=seed,
        )
        Phi_V0 = self._nystrom_cross_features(
            self.kernel_V.get_gram_base,
            V[0],
            Z_V,
            W_V_inv_sqrt,
        )
    
        Psi_R, _, _, _, used_base_fallback_for_R = self._get_R_nystrom_features(
            V[1],
            m_R=m_R,
            landmark_idx_R=landmark_idx_R,
            jitter=jitter,
            seed=seed,
            fallback_to_base=fallback_to_base_for_R,
        )
    
        # ---------------------------------------------------------
        # Exact small kernels
        # ---------------------------------------------------------
        k_atest = self.kernel_A.get_gram(expanded_doA, A)
        if average_doA:
            k_atest = k_atest.reshape(n0, N, n0).mean(0)          # (N, n0)
    
        if same_doA:
            k_atest2 = k_atest
        else:
            k_atest2 = self.kernel_A.get_gram(expanded_doA2, A)
            if average_doA:
                k_atest2 = k_atest2.reshape(n0, M, n0).mean(0)
    
        if has_W:
            K_wtestwtest = self.kernel_W.get_gram(doW, doW2)      # (N_w, M_w)
            k_wtest = self.kernel_W.get_gram(doW, W)              # (N_w, n1)
            k_wtest2 = k_wtest if same_doW else self.kernel_W.get_gram(doW2, W)
        else:
            K_wtestwtest = torch.ones((1, 1), dtype=Y.dtype, device=Y.device)
            k_wtest = torch.ones((1, n1), dtype=Y.dtype, device=Y.device)
            k_wtest2 = k_wtest
    
        # ---------------------------------------------------------
        # Low-rank solves
        # ---------------------------------------------------------
        beta_a = self._low_rank_solve(Phi_A, sigma2_A, k_atest.T, jitter=jitter)   # (n0, N)
        beta_a2 = beta_a if same_doA else self._low_rank_solve(Phi_A, sigma2_A, k_atest2.T, jitter=jitter)
        alpha_y = self._low_rank_solve(Phi_WV, sigma2_WV, Y, jitter=jitter)         # (n1, 1)
    
        # ---------------------------------------------------------
        # Low-rank V-side contractions
        # ---------------------------------------------------------
        A_small = beta_a.T @ Phi_V0                      # (N, m_V)
        A_small2 = A_small if same_doA else beta_a2.T @ Phi_V0   # (M, m_V)
    
        # Approximate:
        #   beta_a^T K_v0v1  ≈ A_small Phi_V1^T
        #   beta_a^T K_v0v0 beta_a2 ≈ A_small A_small2^T
        A_proj = A_small @ Phi_V1.T                     # (N, n1)
        A_proj2 = A_proj if same_doA else A_small2 @ Phi_V1.T    # (M, n1)
        A_kernel_diag = (A_small * A_small2).sum(dim=1)           # diag(beta_a^T K_v0v0 beta_a2)
    
        # ---------------------------------------------------------
        # Exact small A-test/A-test kernel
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
    
        kpost_atest = K_atestatest.diag() - (beta_a2 * k_atest.T).sum(0)
    
        # ---------------------------------------------------------
        # W-side diagonal terms using low-rank R_vv ≈ Psi_R Psi_R^T
        # ---------------------------------------------------------
        alpha_y_w1 = alpha_y * k_wtest.T                      # (n1, N_w)
        alpha_y_w2 = alpha_y * k_wtest2.T                     # (n1, M_w)
    
        # diag(alpha_y_w1^T R alpha_y_w2) ≈ diag((Psi^T alpha_y_w1)^T (Psi^T alpha_y_w2))
        U1 = Psi_R.T @ alpha_y_w1                             # (m_R, N_w)
        U2 = Psi_R.T @ alpha_y_w2                             # (m_R, M_w)
        W_quad_diag = (U1 * U2).sum(dim=0)                    # (N_w,)
    
        # diag(k_wtest (K_wv^{-1} ⊙ R) k_wtest2^T) without forming either K_wv^{-1} or H
        B_diag = self._diag_hadamard_solve_term_nystrom(
            Phi_wv=Phi_WV,
            sigma2_wv=sigma2_WV,
            Psi_R=Psi_R,
            k_left=k_wtest,
            k_right=k_wtest2,
            jitter=jitter,
            feature_chunk_size=feature_chunk_size,
        )
    
        W_kernel_diag = K_wtestwtest.diag()
    
        # ---------------------------------------------------------
        # Paired diagonal mode: returns N outputs
        # ---------------------------------------------------------
        if diag_mode == "paired":
            if has_W:
                gamma1 = A_proj * k_wtest                   # (N, n1)
                gamma2 = A_proj2 * k_wtest2                # (N, n1)
                solved = self._low_rank_solve(Phi_WV, sigma2_WV, gamma2.T, jitter=jitter).T
                cross_diag = (gamma1 * solved).sum(dim=1)
            else:
                solved = self._low_rank_solve(Phi_WV, sigma2_WV, A_proj2.T, jitter=jitter).T
                cross_diag = (A_proj * solved).sum(dim=1)
    
            V1 = kpost_atest * W_quad_diag
            V2 = kpost_atest * (A_small.new_tensor(1.0) * W_kernel_diag * 0 + 0)  # placeholder to keep pattern
            # Replace K_v0v0[0,0] by an approximate scalar from the low-rank K_v0v0 diagonal.
            # When V[0] is the training V set, the original code uses the first diagonal entry only.
            # Under Nyström:
            k_v00_scalar = (Phi_V0[0] * Phi_V0[0]).sum()
    
            V2 = kpost_atest * (k_v00_scalar * W_kernel_diag - B_diag)
            V3 = A_kernel_diag * W_kernel_diag - cross_diag
    
            if not latent:
                V3 = V3 + noise_Y
    
            return (V1 + V2 + V3).reshape(N, 1)
    
        # ---------------------------------------------------------
        # Product diagonal mode: returns N * N_w outputs
        # ---------------------------------------------------------
        cross_aw = torch.empty((N, N_w), dtype=Y.dtype, device=Y.device)
    
        if N <= N_w:
            for a in range(N):
                gamma1 = k_wtest * A_proj[a].unsqueeze(0)      # (N_w, n1)
                gamma2 = k_wtest2 * A_proj2[a].unsqueeze(0)    # (N_w, n1)
                solved = self._low_rank_solve(Phi_WV, sigma2_WV, gamma2.T, jitter=jitter).T
                cross_aw[a] = (gamma1 * solved).sum(dim=1)
        else:
            for w in range(N_w):
                gamma1 = A_proj * k_wtest[w].unsqueeze(0)      # (N, n1)
                gamma2 = A_proj2 * k_wtest2[w].unsqueeze(0)    # (N, n1)
                solved = self._low_rank_solve(Phi_WV, sigma2_WV, gamma2.T, jitter=jitter).T
                cross_aw[:, w] = (gamma1 * solved).sum(dim=1)
    
        k_v00_scalar = (Phi_V0[0] * Phi_V0[0]).sum()
        V1 = torch.kron(kpost_atest, W_quad_diag)
        V2 = torch.kron(kpost_atest, k_v00_scalar * W_kernel_diag - B_diag)
        V3 = torch.kron(A_kernel_diag, W_kernel_diag) - cross_aw.reshape(-1)
    
        if not latent:
            V3 = V3 + noise_Y
    
        return (V1 + V2 + V3).reshape(N * N_w, 1)
    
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
        
    def frequentist_calibrate(
        self, Y, V, A, doA, W=None, doW=None, nulist=None,
        niter=500, learn_rate=0.1, reg=1e-4, force_PD=False, levels=None,
        bootstrap_replications=20, retrain_hypers=False,
        retrain_iters=500, retrain_lr=0.1, sample_split=False, train_cal_split=0.5,
        marginal_loss=False, seed=0, average_doA=False, intervention_indices=None, scale_var=False
    ):
        device = Y.device
        dtype = Y.dtype
    
        if nulist is None:
            nulist = []
        if levels is None or len(levels) == 0:
            levels = torch.linspace(0, 1, 101, device=device, dtype=dtype)
        else:
            levels = torch.as_tensor(levels, device=device, dtype=dtype)
    
        if isinstance(V, list):
            two_datasets = True
        else:
            V = [V, V]
            two_datasets = False
    
        if W is not None:
            N_w = len(doW)
        else:
            N_w = 1
    
        levels = levels.reshape(-1)
        normal = Normal(
            torch.tensor(0.0, device=device, dtype=dtype),
            torch.tensor(1.0, device=device, dtype=dtype),
        )
        z_quantiles = normal.icdf(1 - (1 - levels) / 2).reshape(-1, 1)
    
        n1, n0 = len(Y), len(A)
    
        if sample_split:
            torch.manual_seed(seed)
            shuffle1 = torch.randperm(n1, device=device)
            if two_datasets:
                shuffle0 = torch.randperm(n0, device=device)
            else:
                shuffle0 = shuffle1
    
            ntr0 = int(n0 * train_cal_split)
            ntr1 = int(n1 * train_cal_split)
            ncal0 = n0 - ntr0
            ncal1 = n1 - ntr1
    
            Ytr, Vtr, Atr = (
                Y[shuffle1][:ntr1],
                [V[0][shuffle0][:ntr0], V[1][shuffle1][:ntr1]],
                A[shuffle0][:ntr0],
            )
            Ycal, Vcal, Acal = (
                Y[shuffle1][ntr1:],
                [V[0][shuffle0][ntr0:], V[1][shuffle1][ntr1:]],
                A[shuffle0][ntr0:],
            )
    
            if W is not None:
                Wtr, Wcal = W[shuffle1][:ntr1], W[shuffle1][ntr1:]
            else:
                Wtr, Wcal = None, None
        else:
            Ytr, Vtr, Wtr, Atr = Y, V, W, A
            Ycal, Vcal, Wcal, Acal = Y, V, W, A
            ncal1, ncal0 = n1, n0
    
        self.train(
            Ytr, Atr, Vtr, Wtr,
            reg=reg, niter=niter, learn_rate=learn_rate, switch_grads_off=False,
            force_PD = force_PD, train_subsamples=512,
        )
    
        mean = self.post_mean(
            Ytr, Atr, Vtr, doA, W=Wtr, doW=doW, reg=reg,
            average_doA=average_doA, intervention_indices=intervention_indices
        ).detach()
    
        if retrain_hypers:
            self.train(
                Ycal, Acal, Vcal, Wcal,
                reg=reg, niter=retrain_iters, learn_rate=retrain_lr, switch_grads_off=False,
                force_PD = force_PD, train_subsamples=512,
            )
    
        bootstrap_inds1 = [
            torch.randint(0, ncal1, (ncal1,), device=device)
            for _ in range(bootstrap_replications)
        ]
        if two_datasets:
            bootstrap_inds0 = [
                torch.randint(0, ncal0, (ncal0,), device=device)
                for _ in range(bootstrap_replications)
            ]
        else:
            bootstrap_inds0 = bootstrap_inds1
    
        Post_levels = torch.zeros(
            (len(nulist), len(doA) * N_w, len(levels)),
            device=device, dtype=dtype
        )
    
        for b in range(len(bootstrap_inds1)):
            Yb = Ycal[bootstrap_inds1[b]]
            Vb = [Vcal[0][bootstrap_inds0[b]], Vcal[1][bootstrap_inds1[b]]]
            Ab = Acal[bootstrap_inds0[b]]
    
            if W is not None:
                Wb = Wcal[bootstrap_inds1[b]]
            else:
                Wb = None
    
            meanb = self.post_mean(
                Yb, Ab, Vb, doA, W=Wb, doW=doW, reg=reg,
                average_doA=average_doA, intervention_indices=intervention_indices
            ).detach()
    
            for k in range(len(nulist)):
                if scale_var:
                    varb = nulist[k] * self.post_var(
                        Yb, Ab, Vb, doA, W=Wb, doW=doW, reg=reg, latent=True,
                        average_doA=average_doA, intervention_indices=intervention_indices
                    ).detach()
                else:
                    varb = self.post_var(
                        Yb, Ab, Vb, doA, W=Wb, doW=doW, reg=reg, latent=True, nu=nulist[k],
                        average_doA=average_doA, intervention_indices=intervention_indices
                    ).detach()
    
                is_inside_region = (
                    (mean - meanb).abs() <= varb.sqrt() @ z_quantiles.T
                ).float()
    
                Post_levels[k] += is_inside_region / bootstrap_replications
    
        Calibration_losses = torch.zeros(len(nulist), device=device, dtype=dtype)
    
        for k in range(len(nulist)):
            if marginal_loss:
                Calibration_losses[k] = (Post_levels[k].mean(0) - levels).abs().mean()
            else:
                Calibration_losses[k] = (Post_levels[k] - levels).abs().mean()
    
        return Post_levels, Calibration_losses
    
    
    
        
