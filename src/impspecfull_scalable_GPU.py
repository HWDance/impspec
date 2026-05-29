import torch
from torch.distributions import Normal
from copy import deepcopy

from src.GP_utils import *
from src.kernel_utils import median_heuristic
from src.kernels import NuclearKernel, ProductKernel


class impspec:
    """
    impspec method for estimating posterior moments of average causal effects.

    This implementation is device-safe:
      - all internal state can be moved with `.to(device[, dtype])`
      - public methods automatically align internal state to the input tensors
      - all newly created tensors are allocated on the correct device/dtype
      - indexing tensors are created on the same device as the indexed tensors
    """

    def __init__(
        self,
        Kernel_A,
        Kernel_V,
        Kernel_W=None,
        dim_A=1,
        dim_V=1,
        dim_W=1,
        samples=10**5,
        lengthscale_V_init=1.0,
        scale_V_init=1.0,
        noise_Y_init=-1.0,
        lengthscale_A_init=1.0,
        scale_A_init=1.0,
        noise_feat_init=-2.0,
        lengthscale_W_init=1.0,
        dtype=None,
        device=None,
    ):
        self.dtype = dtype if dtype is not None else torch.get_default_dtype()
        self.device = torch.device(device) if device is not None else torch.device("cpu")

        d, p, k = dim_V, dim_A, dim_W

        def _make_tensor(value, *, requires_grad=False):
            return torch.tensor(
                value,
                dtype=self.dtype,
                device=self.device,
                requires_grad=requires_grad,
            )

        def _make_vector(value, dim, *, requires_grad=False):
            return torch.full(
                (dim,),
                fill_value=value,
                dtype=self.dtype,
                device=self.device,
                requires_grad=requires_grad,
            )

        base_kernel_V = Kernel_V(
            lengthscale=_make_vector((d ** 0.5) * lengthscale_V_init, d, requires_grad=True),
            scale=_make_tensor([scale_V_init], requires_grad=True),
        )

        self.kernel_V = NuclearKernel(
            base_kernel_V,
            Normal(
                loc=torch.zeros(d, dtype=self.dtype, device=self.device),
                scale=torch.ones(d, dtype=self.dtype, device=self.device),
            ),
            samples,
        )

        if Kernel_W is not None:
            self.kernel_W = Kernel_W(
                lengthscale=_make_vector((k ** 0.5) * lengthscale_W_init, k, requires_grad=True),
                scale=_make_tensor([1.0], requires_grad=False),
            )
            self.kernel_WV = ProductKernel([self.kernel_W, self.kernel_V.base_kernel])
        else:
            self.kernel_W = None
            self.kernel_WV = self.kernel_V.base_kernel

        self.noise_Y = _make_tensor(noise_Y_init, requires_grad=True).reshape(())
        self.kernel_A = Kernel_A(
            lengthscale=_make_vector((p ** 0.5) * lengthscale_A_init, p, requires_grad=True),
            scale=_make_tensor([scale_A_init], requires_grad=True),
        )
        self.noise_feat = _make_tensor(noise_feat_init, requires_grad=True).reshape(())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _parameter_like(self, x, device=None, dtype=None):
        if not isinstance(x, torch.Tensor):
            return x
        req = x.requires_grad
        out = x.detach().to(
            device=self.device if device is None else device,
            dtype=self.dtype if (dtype is None and x.is_floating_point()) else dtype,
        )
        return out.requires_grad_(req)

    def _move_kernel(self, kernel, device=None, dtype=None):
        if kernel is None:
            return None

        for attr in ("lengthscale", "scale", "hypers"):
            if hasattr(kernel, attr):
                val = getattr(kernel, attr)
                if isinstance(val, torch.Tensor):
                    setattr(kernel, attr, self._parameter_like(val, device=device, dtype=dtype))

        return kernel

    def _move_distribution(self, dist, device=None, dtype=None):
        if dist is None:
            return None

        if hasattr(dist, "loc") and isinstance(dist.loc, torch.Tensor):
            dist.loc = dist.loc.to(
                device=self.device if device is None else device,
                dtype=self.dtype if (dtype is None and dist.loc.is_floating_point()) else dtype,
            )

        if hasattr(dist, "scale") and isinstance(dist.scale, torch.Tensor):
            dist.scale = dist.scale.to(
                device=self.device if device is None else device,
                dtype=self.dtype if (dtype is None and dist.scale.is_floating_point()) else dtype,
            )

        return dist

    def _get_reference_tensor(self, *objs):
        for obj in objs:
            if obj is None:
                continue
            if isinstance(obj, torch.Tensor):
                return obj
            if isinstance(obj, (list, tuple)):
                ref = self._get_reference_tensor(*obj)
                if ref is not None:
                    return ref
        return None

    def _coerce_tensor(self, x, *, device, dtype, name):
        if x is None:
            return None
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(x)}")
        target_dtype = dtype if x.is_floating_point() else x.dtype
        return x.to(device=device, dtype=target_dtype)

    def _coerce_tensor_structure(self, x, *, device, dtype, name):
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            return self._coerce_tensor(x, device=device, dtype=dtype, name=name)
        if isinstance(x, list):
            return [
                self._coerce_tensor_structure(v, device=device, dtype=dtype, name=f"{name}[{i}]")
                for i, v in enumerate(x)
            ]
        if isinstance(x, tuple):
            return tuple(
                self._coerce_tensor_structure(v, device=device, dtype=dtype, name=f"{name}[{i}]")
                for i, v in enumerate(x)
            )
        raise TypeError(f"{name} must be a tensor, list of tensors, or tuple of tensors.")

    def _align_state_to_inputs(self, *objs):
        ref = self._get_reference_tensor(*objs)
        if ref is None:
            return

        device = ref.device
        dtype = ref.dtype if ref.is_floating_point() else self.dtype
        self.to(device=device, dtype=dtype)

    def _validate_same_device(self, *objs):
        devices = set()

        def _collect(obj):
            if obj is None:
                return
            if isinstance(obj, torch.Tensor):
                devices.add(obj.device)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    _collect(v)

        for obj in objs:
            _collect(obj)

        if len(devices) > 1:
            raise ValueError(
                f"All tensors must be on the same device. Found devices: {sorted(map(str, devices))}"
            )

    def _validate_same_dtype(self, *objs):
        dtypes = set()

        def _collect(obj):
            if obj is None:
                return
            if isinstance(obj, torch.Tensor) and obj.is_floating_point():
                dtypes.add(obj.dtype)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    _collect(v)

        for obj in objs:
            _collect(obj)

        if len(dtypes) > 1:
            raise ValueError(
                f"All floating tensors must share the same dtype. Found dtypes: {sorted(map(str, dtypes))}"
            )

    # ------------------------------------------------------------------
    # Public device API
    # ------------------------------------------------------------------
    def to(self, device=None, dtype=None):
        """Move all internal tensors/parameters to the requested device/dtype."""
        if device is not None:
            self.device = torch.device(device)
        if dtype is not None:
            self.dtype = dtype

        self.noise_Y = self._parameter_like(self.noise_Y, device=self.device, dtype=self.dtype)
        self.noise_feat = self._parameter_like(self.noise_feat, device=self.device, dtype=self.dtype)

        self.kernel_A = self._move_kernel(self.kernel_A, device=self.device, dtype=self.dtype)

        if hasattr(self.kernel_V, "base_kernel"):
            self.kernel_V.base_kernel = self._move_kernel(
                self.kernel_V.base_kernel,
                device=self.device,
                dtype=self.dtype,
            )

        if hasattr(self.kernel_V, "dist"):
            self.kernel_V.dist = self._move_distribution(
                self.kernel_V.dist,
                device=self.device,
                dtype=self.dtype,
            )

        if self.kernel_W is not None:
            self.kernel_W = self._move_kernel(self.kernel_W, device=self.device, dtype=self.dtype)

        # Rebuild composite kernel after moves so internal references stay consistent
        if self.kernel_W is not None:
            self.kernel_WV = ProductKernel([self.kernel_W, self.kernel_V.base_kernel])
        else:
            self.kernel_WV = self.kernel_V.base_kernel

        return self

    def print_kernel_params(self):
        """Print all kernel and noise hyperparameters in a readable form."""

        def _fmt_tensor(x):
            if isinstance(x, torch.Tensor):
                return x.detach().cpu()
            return x

        print("\n=== impspec parameters ===")
        print(f"device:                  {self.device}")
        print(f"dtype:                   {self.dtype}")

        print("\n[Noise parameters]")
        print(f"noise_Y (log-scale):     {_fmt_tensor(self.noise_Y)}")
        print(f"noise_Y (exp):           {_fmt_tensor(torch.exp(self.noise_Y))}")
        print(f"noise_feat (log-scale):  {_fmt_tensor(self.noise_feat)}")
        print(f"noise_feat (exp):        {_fmt_tensor(torch.exp(self.noise_feat))}")

        print("\n[Kernel_A]")
        if hasattr(self.kernel_A, "lengthscale"):
            print(f"lengthscale:             {_fmt_tensor(self.kernel_A.lengthscale)}")
        if hasattr(self.kernel_A, "scale"):
            print(f"scale:                   {_fmt_tensor(self.kernel_A.scale)}")
        if hasattr(self.kernel_A, "hypers"):
            print(f"hypers:                  {_fmt_tensor(self.kernel_A.hypers)}")

        print("\n[Kernel_V.base_kernel]")
        if hasattr(self.kernel_V, "base_kernel"):
            bk = self.kernel_V.base_kernel
            if hasattr(bk, "lengthscale"):
                print(f"lengthscale:             {_fmt_tensor(bk.lengthscale)}")
            if hasattr(bk, "scale"):
                print(f"scale:                   {_fmt_tensor(bk.scale)}")
            if hasattr(bk, "hypers"):
                print(f"hypers:                  {_fmt_tensor(bk.hypers)}")

        print("\n[Kernel_V.dist]")
        if hasattr(self.kernel_V, "dist"):
            if hasattr(self.kernel_V.dist, "loc"):
                print(f"loc:                     {_fmt_tensor(self.kernel_V.dist.loc)}")
            if hasattr(self.kernel_V.dist, "scale"):
                print(f"scale:                   {_fmt_tensor(self.kernel_V.dist.scale)}")

        if self.kernel_W is not None:
            print("\n[Kernel_W]")
            if hasattr(self.kernel_W, "lengthscale"):
                print(f"lengthscale:             {_fmt_tensor(self.kernel_W.lengthscale)}")
            if hasattr(self.kernel_W, "scale"):
                print(f"scale:                   {_fmt_tensor(self.kernel_W.scale)}")
            if hasattr(self.kernel_W, "hypers"):
                print(f"hypers:                  {_fmt_tensor(self.kernel_W.hypers)}")

        print("\n========================\n")

    def expand_doA(self, doA, A, intervention_indices):
        """
        Expand doA to match the dimensions of A by repeating doA and interleaving the
        non-intervention columns from A.

        Parameters
        ----------
        doA : torch.Tensor, shape (N, P)
        A : torch.Tensor, shape (n0, D)
        intervention_indices : list[int] or 1D tensor of length P

        Returns
        -------
        expanded_doA : torch.Tensor, shape (N * n0, D)
        """
        self._align_state_to_inputs(doA, A)
        doA = self._coerce_tensor(doA, device=self.device, dtype=self.dtype, name="doA")
        A = self._coerce_tensor(A, device=self.device, dtype=self.dtype, name="A")
        self._validate_same_device(doA, A)
        self._validate_same_dtype(doA, A)

        if intervention_indices is None:
            raise ValueError("intervention_indices must be provided when average_doA=True.")

        if isinstance(intervention_indices, torch.Tensor):
            intervention_indices = intervention_indices.detach().cpu().tolist()
        intervention_indices = list(intervention_indices)

        N, P = doA.shape
        n0, D = A.shape

        if len(intervention_indices) != P:
            raise ValueError(
                "The number of intervention_indices must match the second dimension of doA."
            )

        expanded_doA = torch.empty(
            (N * n0, D),
            dtype=A.dtype,
            device=A.device,
        )

        # Intervention columns: repeat each do-value across all rows of A
        for i, idx in enumerate(intervention_indices):
            expanded_doA[:, idx] = doA[:, i].repeat(n0)

        # Non-intervention columns: interleave original A values across interventions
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
        Lightweight IMPspec training with optional subsampling for:
            - median heuristic estimation
            - stochastic training iterations
        """
        if not isinstance(V, (list, tuple)):
            V = [V, V]

        self._align_state_to_inputs(Y, A, V, W)
        Y = self._coerce_tensor(Y, device=self.device, dtype=self.dtype, name="Y")
        A = self._coerce_tensor(A, device=self.device, dtype=self.dtype, name="A")
        V = self._coerce_tensor_structure(V, device=self.device, dtype=self.dtype, name="V")
        W = self._coerce_tensor(W, device=self.device, dtype=self.dtype, name="W") if W is not None else None

        self._validate_same_device(Y, A, V, W)
        self._validate_same_dtype(Y, A, V, W)

        n, d = V[1].shape
        Y = Y.reshape(n)

        def subsample_indices(N, B, device):
            if B is None or B >= N:
                return torch.arange(N, device=device)
            return torch.randperm(N, device=device)[:B]

        # ---------------------------------------------------------
        # 1. TRAINING P(Y | V, W)
        # ---------------------------------------------------------
        if med_heuristic_subsamples is not None:
            idx_mh = subsample_indices(n, med_heuristic_subsamples, device=V[1].device)
            V1_mh = V[1][idx_mh]
        else:
            V1_mh = V[1]

        self.kernel_V.base_kernel.lengthscale = self._parameter_like(
            median_heuristic(V1_mh, per_dimension=True),
            device=self.device,
            dtype=self.dtype,
        ).requires_grad_(True)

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
        Losses_Y = []

        for i in range(niter):
            optimizer.zero_grad()

            if train_subsamples is not None:
                idx = subsample_indices(n, train_subsamples, device=Y.device)
                Y_batch = Y[idx]
                V1_batch = V[1][idx]
                if W is not None:
                    W_batch = W[idx]
                    WV = [W_batch, V1_batch]
                else:
                    WV = V1_batch
            else:
                Y_batch = Y
                WV = WV_full

            loss = -GPML(
                Y_batch,
                WV,
                self.kernel_WV,
                torch.exp(self.noise_Y),
                force_PD=force_PD,
            )

            Losses_Y.append(loss.detach().item())
            loss.backward()
            optimizer.step()

            if not i % 10:
                print(f"iter {i} P(Y|V,W) loss: {Losses_Y[-1]}")

        if switch_grads_off:
            for param in params_list:
                param.requires_grad_(False)

        # ---------------------------------------------------------
        # 2. TRAINING P(V | A)
        # ---------------------------------------------------------
        nA, p = A.shape

        if med_heuristic_subsamples is not None:
            idx_mh_A = subsample_indices(nA, med_heuristic_subsamples, device=A.device)
            A_mh = A[idx_mh_A]
        else:
            A_mh = A

        self.kernel_A.lengthscale = self._parameter_like(
            median_heuristic(A_mh, per_dimension=True),
            device=self.device,
            dtype=self.dtype,
        ).requires_grad_(True)

        params_list = [
            self.kernel_A.hypers,
            self.kernel_A.scale,
            self.noise_feat,
        ]
        if train_feature_lengthscale:
            params_list.append(self.kernel_A.lengthscale)

        optimizer = torch.optim.Adam(params_list, lr=learn_rate)
        Losses_V = []

        for i in range(niter):
            optimizer.zero_grad()

            if train_subsamples is not None:
                idx = subsample_indices(nA, train_subsamples, device=A.device)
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

            Losses_V.append(loss.detach().item())
            loss.backward()
            optimizer.step()
            
            if not i % 10:
                print(f"iter {i} P(Y|V,W) loss: {Losses_Y[-1]}")


        if switch_grads_off:
            for param in params_list:
                param.requires_grad_(False)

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
        mean_mode="product",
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

        if not isinstance(V, (list, tuple)):
            V = [V, V]

        self._align_state_to_inputs(Y, A, V, doA, W, doW)
        Y = self._coerce_tensor(Y, device=self.device, dtype=self.dtype, name="Y")
        A = self._coerce_tensor(A, device=self.device, dtype=self.dtype, name="A")
        V = self._coerce_tensor_structure(V, device=self.device, dtype=self.dtype, name="V")
        doA = self._coerce_tensor(doA, device=self.device, dtype=self.dtype, name="doA")
        W = self._coerce_tensor(W, device=self.device, dtype=self.dtype, name="W") if W is not None else None
        doW = self._coerce_tensor(doW, device=self.device, dtype=self.dtype, name="doW") if doW is not None else None

        self._validate_same_device(Y, A, V, doA, W, doW)
        self._validate_same_dtype(Y, A, V, doA, W, doW)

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

        if average_doA:
            expanded_doA = self.expand_doA(doA, A, intervention_indices)
        else:
            if doA.shape[1] != A.shape[1]:
                raise ValueError("doA and A must have the same number of columns when average_doA=False.")
            expanded_doA = doA

        K_v0v1 = self.kernel_V.get_gram_base(V[0], V[1])
        K_wvwv = self.kernel_WV.get_gram(WV, WV)
        K_aa = self.kernel_A.get_gram(A, A)
        k_atest = self.kernel_A.get_gram(expanded_doA, A)

        eye_n1 = torch.eye(n1, dtype=K_wvwv.dtype, device=K_wvwv.device)
        eye_n0 = torch.eye(n0, dtype=K_aa.dtype, device=K_aa.device)

        K_wv = K_wvwv + (torch.exp(self.noise_Y) + reg) * eye_n1
        K_a = K_aa + (torch.exp(self.noise_feat) + reg) * eye_n0

        if average_doA:
            k_atest = k_atest.reshape(n0, N, n0).mean(0)

        beta_a = torch.linalg.solve(K_a, k_atest.T)
        alpha_y = torch.linalg.solve(K_wv, Y)

        A_proj = beta_a.T @ K_v0v1

        if not has_W:
            return (A_proj @ alpha_y).reshape(N, 1)

        W_proj = self.kernel_W.get_gram(W, doW)
        WY_proj = alpha_y * W_proj

        if mean_mode == "product":
            return (A_proj @ WY_proj).reshape(N * N_w, 1)

        paired_mean = (A_proj * WY_proj.T).sum(1)
        return paired_mean.reshape(N, 1)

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
        diag_mode="product",
    ):
        """
        Compute variance/covariance of E[Y | do(A)] in A -> V -> Y, optionally conditioned on W.

        Returns
        -------
        diag=False:
            - if N >= N_w: shape (N, M, N_w)
            - else:        shape (N_w, M_w, N)

        diag=True, diag_mode="product":
            - shape (N * N_w, 1)

        diag=True, diag_mode="paired":
            - shape (N, 1)
        """
        if not isinstance(V, (list, tuple)):
            V = [V, V]

        if doA2 is None:
            doA2 = doA

        has_W = (W is not None) and (doW is not None)
        if has_W and doW2 is None:
            doW2 = doW

        if diag_mode not in {"product", "paired"}:
            raise ValueError("diag_mode must be either 'product' or 'paired'.")

        self._align_state_to_inputs(Y, A, V, doA, doA2, W, doW, doW2)
        Y = self._coerce_tensor(Y, device=self.device, dtype=self.dtype, name="Y")
        A = self._coerce_tensor(A, device=self.device, dtype=self.dtype, name="A")
        V = self._coerce_tensor_structure(V, device=self.device, dtype=self.dtype, name="V")
        doA = self._coerce_tensor(doA, device=self.device, dtype=self.dtype, name="doA")
        doA2 = self._coerce_tensor(doA2, device=self.device, dtype=self.dtype, name="doA2")
        W = self._coerce_tensor(W, device=self.device, dtype=self.dtype, name="W") if W is not None else None
        doW = self._coerce_tensor(doW, device=self.device, dtype=self.dtype, name="doW") if doW is not None else None
        doW2 = self._coerce_tensor(doW2, device=self.device, dtype=self.dtype, name="doW2") if doW2 is not None else None

        self._validate_same_device(Y, A, V, doA, doA2, W, doW, doW2)
        self._validate_same_dtype(Y, A, V, doA, doA2, W, doW, doW2)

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

        # Update nuclear dominant kernel on correct device/dtype
        if hasattr(self.kernel_V, "dist"):
            self.kernel_V.dist.scale = (nu * V[1].var(0).sqrt()).to(device=self.device, dtype=self.dtype)
            self.kernel_V.dist.loc = V[1].mean(0).to(device=self.device, dtype=self.dtype)

        noise_Y = torch.exp(self.noise_Y)
        noise_feat = torch.exp(self.noise_feat)

        if average_doA:
            if intervention_indices is None:
                raise ValueError("intervention_indices must be provided when average_doA=True.")
            if isinstance(intervention_indices, torch.Tensor):
                intervention_indices = intervention_indices.detach().cpu().tolist()
            intervention_indices = list(intervention_indices)
            average_indices = [j for j in range(D) if j not in intervention_indices]
            expanded_doA = self.expand_doA(doA, A, intervention_indices)
            expanded_doA2 = expanded_doA if same_doA else self.expand_doA(doA2, A, intervention_indices)
        else:
            if doA.shape[1] != A.shape[1]:
                raise ValueError("doA and A must have the same number of columns when average_doA=False.")
            if doA2.shape[1] != A.shape[1]:
                raise ValueError("doA2 and A must have the same number of columns when average_doA=False.")
            expanded_doA = doA
            expanded_doA2 = expanded_doA if same_doA else doA2

        R_vv = self.kernel_V.get_gram_approx(V[1], V[1])

        if same_V:
            K_v_shared = self.kernel_V.get_gram_base(V[1], V[1])
            K_v0v1 = K_v_shared
            K_v0v0 = K_v_shared
        else:
            K_v0v1 = self.kernel_V.get_gram_base(V[0], V[1])
            K_v0v0 = self.kernel_V.get_gram_base(V[0], V[0])

        K_wvwv = self.kernel_WV.get_gram(WV, WV)
        K_aa = self.kernel_A.get_gram(A, A)

        k_atest = self.kernel_A.get_gram(expanded_doA, A)
        if average_doA:
            k_atest = k_atest.reshape(n0, N, n0).mean(0)

        if same_doA:
            k_atest2 = k_atest
        else:
            k_atest2 = self.kernel_A.get_gram(expanded_doA2, A)
            if average_doA:
                k_atest2 = k_atest2.reshape(n0, M, n0).mean(0)

        eye_n1 = torch.eye(n1, dtype=K_wvwv.dtype, device=K_wvwv.device)
        eye_n0 = torch.eye(n0, dtype=K_aa.dtype, device=K_aa.device)

        K_wv = K_wvwv + (noise_Y + reg) * eye_n1
        K_a = K_aa + (noise_feat + reg) * eye_n0

        if has_W:
            K_wtestwtest = self.kernel_W.get_gram(doW, doW2)
            k_wtest = self.kernel_W.get_gram(doW, W)
            k_wtest2 = k_wtest if same_doW else self.kernel_W.get_gram(doW2, W)
        else:
            K_wtestwtest = torch.ones((1, 1), dtype=Y.dtype, device=Y.device)
            k_wtest = torch.ones((1, n1), dtype=Y.dtype, device=Y.device)
            k_wtest2 = k_wtest

        L_a = torch.linalg.cholesky(K_a)
        L_wv = torch.linalg.cholesky(K_wv)

        beta_a = torch.cholesky_solve(k_atest.T, L_a)
        beta_a2 = beta_a if same_doA else torch.cholesky_solve(k_atest2.T, L_a)
        alpha_y = torch.cholesky_solve(Y, L_wv)

        A_proj = beta_a.T @ K_v0v1
        A_proj2 = A_proj if same_doA else beta_a2.T @ K_v0v1
        A_quad = beta_a.T @ K_v0v0 @ beta_a2

        if average_doA:
            kernel_Aavg = deepcopy(self.kernel_A)
            kernel_Aavg.lengthscale = self.kernel_A.lengthscale[average_indices]
            if isinstance(self.kernel_A.scale, torch.Tensor):
                kernel_Aavg.scale = torch.ones_like(self.kernel_A.scale)
            else:
                kernel_Aavg.scale = 1.0

            kernel_doA = deepcopy(self.kernel_A)
            kernel_doA.lengthscale = self.kernel_A.lengthscale[intervention_indices]

            Aavg = A[:, average_indices].reshape(n0, len(average_indices))
            K_Aavg = kernel_Aavg.get_gram(Aavg, Aavg).mean()
            K_doA = kernel_doA.get_gram(doA, doA2)
            K_atestatest = K_Aavg * K_doA
        else:
            K_atestatest = self.kernel_A.get_gram(doA, doA2)

        K_wv_inv = torch.cholesky_inverse(L_wv)
        H = K_wv_inv * R_vv

        if not diag:
            kpost_atest = K_atestatest - (k_atest @ beta_a2)

            if N >= N_w:
                posterior_variance = torch.zeros((N, M, N_w), dtype=Y.dtype, device=Y.device)

                for w in range(N_w):
                    kw1 = k_wtest[w].reshape(n1, 1)
                    kw2 = k_wtest2[w].reshape(n1, 1)

                    alpha_y_w1 = alpha_y * kw1
                    alpha_y_w2 = alpha_y * kw2

                    V1 = kpost_atest * (alpha_y_w1.T @ R_vv @ alpha_y_w2).view(())
                    B_scalar = (kw1.T @ H @ kw2).view(())
                    V2 = kpost_atest * (K_v0v0[0, 0] * K_wtestwtest[w, w] - B_scalar)

                    rhs = kw2 * K_v0v1.T
                    solved = torch.cholesky_solve(rhs, L_wv)
                    DDKvv = kw1 * solved

                    V3 = A_quad * K_wtestwtest[w, w] - (A_proj @ (DDKvv @ beta_a2))

                    if not latent:
                        V3 = V3 + noise_Y * (torch.cdist(doA, doA2) == 0).to(V3.dtype)

                    posterior_variance[..., w] = V1 + V2 + V3
            else:
                posterior_variance = torch.zeros((N_w, M_w, N), dtype=Y.dtype, device=Y.device)

                alpha_y_w1 = alpha_y * k_wtest.T
                alpha_y_w2 = alpha_y * k_wtest2.T

                W_quad = alpha_y_w1.T @ R_vv @ alpha_y_w2
                B_mat = k_wtest @ H @ k_wtest2.T

                for a in range(N):
                    gamma_a = k_wtest * A_proj[a].unsqueeze(0)
                    gamma_a2 = k_wtest2 * A_proj2[a].unsqueeze(0)

                    solved = torch.cholesky_solve(gamma_a2.T, L_wv)
                    cross = gamma_a @ solved

                    V1 = kpost_atest[a, a] * W_quad
                    V2 = kpost_atest[a, a] * (K_v0v0[0, 0] * K_wtestwtest - B_mat)
                    V3 = A_quad[a, a] * K_wtestwtest - cross

                    if not latent:
                        V3 = V3 + noise_Y * (torch.cdist(doW, doW2) == 0).to(V3.dtype)

                    posterior_variance[..., a] = V1 + V2 + V3

            if N == 1 or N_w == 1:
                posterior_variance = posterior_variance[..., 0]

            return posterior_variance

        # Diagonal-only branch
        kpost_atest = K_atestatest.diag() - (beta_a2 * k_atest.T).sum(0)

        alpha_y_w1 = alpha_y * k_wtest.T
        alpha_y_w2 = alpha_y * k_wtest2.T

        W_quad_diag = (alpha_y_w1 * (R_vv @ alpha_y_w2)).sum(0)
        B_diag = (k_wtest * (H @ k_wtest2.T).T).sum(1)

        W_kernel_diag = K_wtestwtest.diag()
        A_kernel_diag = ((K_v0v0 @ beta_a2) * beta_a).sum(0)

        if diag_mode == "paired":
            if has_W:
                gamma1 = A_proj * k_wtest
                gamma2 = A_proj2 * k_wtest2
                solved = torch.cholesky_solve(gamma2.T, L_wv).T
                cross_diag = (gamma1 * solved).sum(1)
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

        # Old-style product diagonal, but device-safe
        cross_aw = torch.empty((N, N_w), dtype=Y.dtype, device=Y.device)

        if N <= N_w:
            for a in range(N):
                gamma1 = k_wtest * A_proj[a].unsqueeze(0)
                gamma2 = k_wtest2 * A_proj2[a].unsqueeze(0)
                solved = torch.cholesky_solve(gamma2.T, L_wv).T
                cross_aw[a] = (gamma1 * solved).sum(1)
        else:
            for w in range(N_w):
                gamma1 = A_proj * k_wtest[w].unsqueeze(0)
                gamma2 = A_proj2 * k_wtest2[w].unsqueeze(0)
                solved = torch.cholesky_solve(gamma2.T, L_wv).T
                cross_aw[:, w] = (gamma1 * solved).sum(1)

        V1 = torch.kron(kpost_atest, W_quad_diag)
        V2 = torch.kron(kpost_atest, K_v0v0[0, 0] * W_kernel_diag - B_diag)
        V3 = torch.kron(A_kernel_diag, W_kernel_diag) - cross_aw.reshape(-1)

        if not latent:
            V3 = V3 + noise_Y

        posterior_variance = (V1 + V2 + V3).reshape(N * N_w, 1)
        return posterior_variance
            
    def _require_gaussian_rff_support(self, has_W):
        """
        RFF path currently assumes Gaussian kernels for:
          - kernel_A
          - kernel_V.base_kernel
          - kernel_W (if present)
        """
        if self.kernel_A.__class__.__name__ != "GaussianKernel":
            raise NotImplementedError(
                "post_var_rff_paired currently requires kernel_A to be GaussianKernel."
            )
    
        if self.kernel_V.base_kernel.__class__.__name__ != "GaussianKernel":
            raise NotImplementedError(
                "post_var_rff_paired currently requires kernel_V.base_kernel to be GaussianKernel."
            )
    
        if has_W and self.kernel_W.__class__.__name__ != "GaussianKernel":
            raise NotImplementedError(
                "post_var_rff_paired currently requires kernel_W to be GaussianKernel."
            )
    
    def _get_or_create_rff_params(self, name, out_dim, in_dim, seed=0):
        """
        Lazily create and cache RFF frequencies/phases.
        Frequencies are sampled once and then reused across calls.
        """
        if not hasattr(self, "_rff_state"):
            self._rff_state = {}
    
        key = (str(name), int(out_dim), int(in_dim), int(seed))
        if key not in self._rff_state:
            g = torch.Generator(device="cpu")
            g.manual_seed(int(seed))
    
            eps = torch.randn(
                int(out_dim),
                int(in_dim),
                generator=g,
                dtype=self.dtype,
                device="cpu",
            ).to(device=self.device, dtype=self.dtype)
    
            phase = (2.0 * torch.pi) * torch.rand(
                int(out_dim),
                generator=g,
                dtype=self.dtype,
                device="cpu",
            ).to(device=self.device, dtype=self.dtype)
    
            self._rff_state[key] = {
                "eps": eps,
                "phase": phase,
            }
    
        # keep cached tensors aligned with current device/dtype
        self._rff_state[key]["eps"] = self._rff_state[key]["eps"].to(
            device=self.device, dtype=self.dtype
        )
        self._rff_state[key]["phase"] = self._rff_state[key]["phase"].to(
            device=self.device, dtype=self.dtype
        )
    
        return self._rff_state[key]["eps"], self._rff_state[key]["phase"]
        
    
    def _rff_gaussian_features(self, X, eps, phase, lengthscale, scale):
        """
        Random Fourier features for Gaussian kernel
    
            k(x,z) = scale^2 * exp( -0.5 * ||x/ell - z/ell||^2 )
    
        so that
            k(x,z) approx phi(x)^T phi(z).
        """
        lengthscale = lengthscale.to(device=X.device, dtype=X.dtype)
        scale = scale.to(device=X.device, dtype=X.dtype)
    
        X_scaled = X / lengthscale
        proj = X_scaled @ eps.T + phase
        return ((2.0 / eps.shape[0]) ** 0.5) * scale * torch.cos(proj)
    
    
    def _pairwise_gaussian_diag(self, X, Z, lengthscale, scale):
        """
        Return the paired diagonal:
            [k(X_i, Z_i)]_{i=1}^N
        for Gaussian kernel.
        """
        lengthscale = lengthscale.to(device=X.device, dtype=X.dtype)
        scale = scale.to(device=X.device, dtype=X.dtype)
    
        diff = X / lengthscale - Z / lengthscale
        return torch.exp(-0.5 * (diff * diff).sum(dim=1)) * scale**2
    
    
    def _rff_A_features(self, A_in, rff_dim_A, rff_seed):
        eps_A, phase_A = self._get_or_create_rff_params(
            name="A",
            out_dim=rff_dim_A,
            in_dim=A_in.shape[1],
            seed=rff_seed + 11,
        )
        return self._rff_gaussian_features(
            A_in,
            eps_A,
            phase_A,
            self.kernel_A.lengthscale,
            self.kernel_A.scale,
        )
    
    
    def _rff_A_features_do(self, doA, A_train, rff_dim_A, rff_seed, average_doA=False, intervention_indices=None):
        """
        Feature-space analogue of the average_doA logic.
        If average_doA=True, we expand doA, compute features on the expanded rows,
        then average the features over the replicated training rows.
        """
        if not average_doA:
            return self._rff_A_features(doA, rff_dim_A, rff_seed)
    
        if intervention_indices is None:
            raise ValueError("intervention_indices must be provided when average_doA=True.")
    
        expanded = self.expand_doA(doA, A_train, intervention_indices)   # (n0 * N, D)
        Phi_expanded = self._rff_A_features(expanded, rff_dim_A, rff_seed)
    
        n0 = A_train.shape[0]
        N = doA.shape[0]
        q = Phi_expanded.shape[1]
    
        return Phi_expanded.reshape(n0, N, q).mean(0)  # (N, q)
    
    
    def _rff_V_features(self, V_in, rff_dim_V, rff_seed):
        eps_V, phase_V = self._get_or_create_rff_params(
            name="V",
            out_dim=rff_dim_V,
            in_dim=V_in.shape[1],
            seed=rff_seed + 23,
        )
        return self._rff_gaussian_features(
            V_in,
            eps_V,
            phase_V,
            self.kernel_V.base_kernel.lengthscale,
            self.kernel_V.base_kernel.scale,
        )
    
    
    def _rff_WV_features(self, V_in, W_in, rff_dim_WV, rff_seed):
        """
        RFF for the product Gaussian kernel over [W, V].
    
        If W is None, this reduces to the base V-kernel feature map.
        """
        if W_in is None:
            X_cat = V_in
            ls_cat = self.kernel_V.base_kernel.lengthscale
            scale_cat = self.kernel_V.base_kernel.scale
        else:
            X_cat = torch.cat([W_in, V_in], dim=1)
            ls_cat = torch.cat(
                [
                    self.kernel_W.lengthscale.to(device=X_cat.device, dtype=X_cat.dtype),
                    self.kernel_V.base_kernel.lengthscale.to(device=X_cat.device, dtype=X_cat.dtype),
                ],
                dim=0,
            )
            scale_cat = (
                self.kernel_W.scale.to(device=X_cat.device, dtype=X_cat.dtype)
                * self.kernel_V.base_kernel.scale.to(device=X_cat.device, dtype=X_cat.dtype)
            )
    
        eps_WV, phase_WV = self._get_or_create_rff_params(
            name="WV",
            out_dim=rff_dim_WV,
            in_dim=X_cat.shape[1],
            seed=rff_seed + 37,
        )
    
        return self._rff_gaussian_features(
            X_cat,
            eps_WV,
            phase_WV,
            ls_cat,
            scale_cat,
        )
    
    
    def _nuclear_factor_mc(self, V_in, samples):
        """
        Returns Psi such that
            R_vv approx Psi Psi^T
        using the same Monte Carlo construction as get_gram_approx, but keeping
        the factor explicitly instead of forming the full n x n matrix.
        """
        samples = int(samples)
        if samples <= 0:
            raise ValueError("samples must be a positive integer.")
    
        U = self.kernel_V.dist.sample((samples,))
        U = U.to(device=V_in.device, dtype=V_in.dtype)
    
        K_vu = self.kernel_V.get_gram_base(V_in, U)  # (n, samples)
        return K_vu / (float(samples) ** 0.5)
        
    def post_var_rff_paired(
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
        rff_dim_A=256,
        rff_dim_WV=256,
        rff_dim_V=256,
        nuclear_rank=256,
        chunk_size=128,
        rff_seed=0,
    ):
        """
        Accelerated low-rank approximation to the paired diagonal branch of post_var.
    
        This method is intended as a replacement for:
            post_var(..., diag=True, diag_mode="paired")
    
        It uses:
          - RFF for K_aa
          - RFF for K_wvwv
          - RFF for the base V-kernel used in K_v0v1 and K_v0v0
          - a low-rank Monte Carlo factor Psi for R_vv
    
        Assumptions
        -----------
        Currently this method assumes:
          - kernel_A is GaussianKernel
          - kernel_V.base_kernel is GaussianKernel
          - kernel_W is GaussianKernel if W is provided
    
        Returns
        -------
        posterior_variance : torch.Tensor of shape (N, 1)
            Paired diagonal approximation.
        """
        if not isinstance(V, (list, tuple)):
            V = [V, V]
    
        if doA2 is None:
            doA2 = doA
    
        has_W = (W is not None) and (doW is not None)
        if has_W and doW2 is None:
            doW2 = doW
    
        self._require_gaussian_rff_support(has_W)
    
        self._align_state_to_inputs(Y, A, V, doA, doA2, W, doW, doW2)
        Y = self._coerce_tensor(Y, device=self.device, dtype=self.dtype, name="Y")
        A = self._coerce_tensor(A, device=self.device, dtype=self.dtype, name="A")
        V = self._coerce_tensor_structure(V, device=self.device, dtype=self.dtype, name="V")
        doA = self._coerce_tensor(doA, device=self.device, dtype=self.dtype, name="doA")
        doA2 = self._coerce_tensor(doA2, device=self.device, dtype=self.dtype, name="doA2")
    
        W = self._coerce_tensor(W, device=self.device, dtype=self.dtype, name="W") if W is not None else None
        doW = self._coerce_tensor(doW, device=self.device, dtype=self.dtype, name="doW") if doW is not None else None
        doW2 = self._coerce_tensor(doW2, device=self.device, dtype=self.dtype, name="doW2") if doW2 is not None else None
    
        self._validate_same_device(Y, A, V, doA, doA2, W, doW, doW2)
        self._validate_same_dtype(Y, A, V, doA, doA2, W, doW, doW2)
    
        if doA.shape[0] != doA2.shape[0]:
            raise ValueError("post_var_rff_paired requires doA and doA2 to have the same number of rows.")
    
        if has_W:
            if doW.shape[0] != doW2.shape[0]:
                raise ValueError("post_var_rff_paired requires doW and doW2 to have the same number of rows.")
            if doA.shape[0] != doW.shape[0]:
                raise ValueError("post_var_rff_paired requires len(doA) == len(doW).")
    
        if average_doA and intervention_indices is None:
            raise ValueError("intervention_indices must be provided when average_doA=True.")
    
        n1, n0 = Y.shape[0], A.shape[0]
        J = doA.shape[0]
        Y = Y.reshape(n1, 1)
    
        # ------------------------------------------------------------------
        # Update nuclear measure parameters exactly as in the original code
        # ------------------------------------------------------------------
        if hasattr(self.kernel_V, "dist"):
            self.kernel_V.dist.scale = (nu * V[1].var(0).sqrt()).to(device=self.device, dtype=self.dtype)
            self.kernel_V.dist.loc = V[1].mean(0).to(device=self.device, dtype=self.dtype)
    
        noise_Y = torch.exp(self.noise_Y)
        noise_feat = torch.exp(self.noise_feat)
    
        lam_Y = noise_Y + reg
        lam_A = noise_feat + reg
    
        # ------------------------------------------------------------------
        # 1) Low-rank feature maps / factors
        # ------------------------------------------------------------------
        # A-side RFF
        Q_A = self._rff_A_features(A, rff_dim_A=rff_dim_A, rff_seed=rff_seed)  # (n0, q)
        Q_doA = self._rff_A_features_do(
            doA,
            A,
            rff_dim_A=rff_dim_A,
            rff_seed=rff_seed,
            average_doA=average_doA,
            intervention_indices=intervention_indices,
        )  # (J, q)
    
        Q_doA2 = self._rff_A_features_do(
            doA2,
            A,
            rff_dim_A=rff_dim_A,
            rff_seed=rff_seed,
            average_doA=average_doA,
            intervention_indices=intervention_indices,
        )  # (J, q)
    
        # Base V-kernel RFF
        Z0 = self._rff_V_features(V[0], rff_dim_V=rff_dim_V, rff_seed=rff_seed)  # (n0, p)
        Z1 = self._rff_V_features(V[1], rff_dim_V=rff_dim_V, rff_seed=rff_seed)  # (n1, p)
    
        # WV-kernel RFF
        Phi_WV = self._rff_WV_features(V[1], W, rff_dim_WV=rff_dim_WV, rff_seed=rff_seed)  # (n1, r)
    
        # Nuclear factor Psi so that R_vv approx Psi Psi^T
        Psi = self._nuclear_factor_mc(V[1], samples=nuclear_rank)  # (n1, s)
        diag_R = (Psi * Psi).sum(dim=1)  # (n1,)
    
        # ------------------------------------------------------------------
        # 2) A-side low-rank setup
        # ------------------------------------------------------------------
        q = Q_A.shape[1]
        eye_q = torch.eye(q, device=Q_A.device, dtype=Q_A.dtype)
    
        S_A = Q_A.T @ Q_A + lam_A * eye_q                      # (q, q)
        L_A = torch.linalg.cholesky(S_A)
    
        # U_A = Q_A^T Z0, and C_A = S_A^{-1} U_A
        U_A = Q_A.T @ Z0                                       # (q, p)
        C_A = torch.cholesky_solve(U_A, L_A)                  # (q, p)
    
        # ------------------------------------------------------------------
        # 3) Y-side low-rank setup
        # ------------------------------------------------------------------
        r = Phi_WV.shape[1]
        eye_r = torch.eye(r, device=Phi_WV.device, dtype=Phi_WV.dtype)
    
        S_Y = Phi_WV.T @ Phi_WV + lam_Y * eye_r               # (r, r)
        L_Y = torch.linalg.cholesky(S_Y)
    
        # alpha_y = (K_wv)^{-1} Y via Woodbury
        tmp_alpha = torch.cholesky_solve(Phi_WV.T @ Y, L_Y)   # (r, 1)
        alpha_y = (Y - Phi_WV @ tmp_alpha) / lam_Y            # (n1, 1)
    
        # B_Y = Phi_WV S_Y^{-1/2} so that K^{-1} = lam^{-1}(I - B_Y B_Y^T)
        B_Y = torch.linalg.solve_triangular(L_Y, Phi_WV.T, upper=False).T  # (n1, r)
    
        # self-kernel value for the base V-kernel, k_V(v,v) = scale^2 for Gaussian kernel
        kv_self = (self.kernel_V.base_kernel.scale.to(device=self.device, dtype=self.dtype) ** 2).reshape(())
    
        # ------------------------------------------------------------------
        # 4) Chunked paired-diagonal evaluation
        # ------------------------------------------------------------------
        out = []
    
        for start in range(0, J, chunk_size):
            end = min(start + chunk_size, J)
            b = end - start
    
            # --------------------------------------------------------------
            # A-side paired quantities
            # --------------------------------------------------------------
            Q1 = Q_doA[start:end]
            Q2 = Q_doA2[start:end]
            
            S_A_inv_Q2T = torch.cholesky_solve(Q2.T, L_A)   # (q, b)
            
            # Approximate fitted term:
            # q1^T Q_A^T (Q_A Q_A^T + lam_A I)^{-1} Q_A q2
            # = q1^T (Q_A^T Q_A) (Q_A^T Q_A + lam_A I)^{-1} q2
            # = q1^T (I - lam_A S_A^{-1}) q2
            fit_A = (Q1 * (Q2 - lam_A * S_A_inv_Q2T.T)).sum(dim=1)   # (b,)
            
            # Use exact paired diagonal/cross-kernel term for K_atestatest
            if not average_doA:
                K_atestatest_diag_exact = self._pairwise_gaussian_diag(
                    doA[start:end],
                    doA2[start:end],
                    self.kernel_A.lengthscale,
                    self.kernel_A.scale,
                )  # (b,)
            else:
                # keep the old approximation in the average_doA case unless you want
                # me to derive the exact averaged Gaussian expression too
                K_atestatest_diag_exact = (Q1 * Q2).sum(dim=1)
            
            kpost_atest = K_atestatest_diag_exact - fit_A
    
            # P1_j = q1^T S_A^{-1} Q_A^T Z0 ;  P2_j similarly
            P1 = Q1 @ C_A                                      # (b, p)
            P2 = Q2 @ C_A                                      # (b, p)
    
            # A_kernel_diag_j = beta1_j^T K_v0v0 beta2_j = <P1_j, P2_j>
            A_kernel_diag = (P1 * P2).sum(dim=1)               # (b,)
    
            # A_proj_j = beta_j^T K_v0v1 ; work with transpose form to avoid extra transpose later
            Aproj1_T = Z1 @ P1.T                               # (n1, b)
            Aproj2_T = Z1 @ P2.T                               # (n1, b)
    
            # --------------------------------------------------------------
            # W-side paired quantities
            # --------------------------------------------------------------
            if has_W:
                doW_chunk = doW[start:end]
                doW2_chunk = doW2[start:end]
    
                # q1, q2 are n1 x b
                q1 = self.kernel_W.get_gram(doW_chunk, W).T
                q2 = self.kernel_W.get_gram(doW2_chunk, W).T
    
                # paired diagonal of K_wtestwtest
                W_kernel_diag = self._pairwise_gaussian_diag(
                    doW_chunk,
                    doW2_chunk,
                    self.kernel_W.lengthscale,
                    self.kernel_W.scale,
                )  # (b,)
            else:
                q1 = torch.ones((n1, b), dtype=Y.dtype, device=Y.device)
                q2 = torch.ones((n1, b), dtype=Y.dtype, device=Y.device)
                W_kernel_diag = torch.ones(b, dtype=Y.dtype, device=Y.device)
    
            # --------------------------------------------------------------
            # V1 term:
            #   W_quad_diag_j = (alpha_y ⊙ q1_j)^T R_vv (alpha_y ⊙ q2_j)
            # using R_vv approx Psi Psi^T
            # --------------------------------------------------------------
            g1 = alpha_y * q1                                   # (n1, b)
            g2 = alpha_y * q2                                   # (n1, b)
    
            T1 = Psi.T @ g1                                     # (s, b)
            T2 = Psi.T @ g2                                     # (s, b)
            W_quad_diag = (T1 * T2).sum(dim=0)                  # (b,)
    
            # --------------------------------------------------------------
            # V2 term:
            #   B_diag_j = q1_j^T H q2_j
            # where
            #   H = K^{-1} ⊙ R
            #     = lam_Y^{-1}[ Diag(diag(R)) - (B_Y B_Y^T ⊙ Psi Psi^T) ]
            #
            # We evaluate the second term without materializing the
            # Khatri-Rao factor explicitly:
            #   <vec(B^T diag(q1_j) Psi), vec(B^T diag(q2_j) Psi)>
            # --------------------------------------------------------------
            first_B = (diag_R[:, None] * q1 * q2).sum(dim=0)    # (b,)
    
            Tq1 = torch.einsum("nr,ns,nb->brs", B_Y, Psi, q1)   # (b, r, s)
            Tq2 = torch.einsum("nr,ns,nb->brs", B_Y, Psi, q2)   # (b, r, s)
            second_B = (Tq1 * Tq2).sum(dim=(1, 2))              # (b,)
    
            B_diag = (first_B - second_B) / lam_Y               # (b,)
    
            # --------------------------------------------------------------
            # V3 term:
            #   cross_diag_j = gamma1_j^T K^{-1} gamma2_j
            # with gamma_j = A_proj_j ⊙ q_j
            # and K^{-1} = lam_Y^{-1}(I - B_Y B_Y^T)
            # --------------------------------------------------------------
            gamma1 = Aproj1_T * q1                              # (n1, b)
            gamma2 = Aproj2_T * q2                              # (n1, b)
    
            first_cross = (gamma1 * gamma2).sum(dim=0)          # (b,)
            U1 = B_Y.T @ gamma1                                 # (r, b)
            U2 = B_Y.T @ gamma2                                 # (r, b)
            second_cross = (U1 * U2).sum(dim=0)                 # (b,)
    
            cross_diag = (first_cross - second_cross) / lam_Y   # (b,)
    
            # --------------------------------------------------------------
            # Assemble posterior variance
            # --------------------------------------------------------------
            V1_term = kpost_atest * W_quad_diag
            V2_term = kpost_atest * (kv_self * W_kernel_diag - B_diag)
            V3_term = A_kernel_diag * W_kernel_diag - cross_diag
    
            if not latent:
                V3_term = V3_term + noise_Y
    
            out.append((V1_term + V2_term + V3_term).reshape(b, 1))
    
        return torch.cat(out, dim=0)
            
    def frequentist_calibrate(
        self,
        Y,
        V,
        A,
        doA,
        W=None,
        doW=None,
        nulist=None,
        niter=500,
        learn_rate=0.1,
        reg=1e-4,
        force_PD=False,
        levels=None,
        bootstrap_replications=20,
        retrain_hypers=False,
        retrain_iters=500,
        retrain_lr=0.1,
        sample_split=False,
        train_cal_split=0.5,
        marginal_loss=False,
        seed=0,
        average_doA=False,
        intervention_indices=None,
        scale_var=False,
    ):
        # ---------------------------------------------------------
        # Device / dtype
        # ---------------------------------------------------------
        device = Y.device
        dtype = Y.dtype
    
        # ---------------------------------------------------------
        # Defaults / coercions
        # ---------------------------------------------------------
        if nulist is None:
            nulist = []
        nulist = torch.as_tensor(nulist, device=device, dtype=dtype).reshape(-1)
    
        if levels is None or len(levels) == 0:
            levels = torch.linspace(0, 1, 101, device=device, dtype=dtype)
        else:
            levels = torch.as_tensor(levels, device=device, dtype=dtype).reshape(-1)
    
        doA = doA.to(device=device, dtype=dtype)
        if doW is not None:
            doW = doW.to(device=device, dtype=dtype)
    
        # ---------------------------------------------------------
        # Ensure V = [V0, V1]
        # ---------------------------------------------------------
        if isinstance(V, list):
            V = [V[0].to(device=device, dtype=dtype), V[1].to(device=device, dtype=dtype)]
            two_datasets = True
        else:
            V = [V.to(device=device, dtype=dtype), V.to(device=device, dtype=dtype)]
            two_datasets = False
    
        A = A.to(device=device, dtype=dtype)
        Y = Y.to(device=device, dtype=dtype)
        if W is not None:
            W = W.to(device=device, dtype=dtype)
    
        if W is not None:
            N_w = len(doW)
        else:
            N_w = 1
    
        normal = Normal(
            torch.tensor(0.0, device=device, dtype=dtype),
            torch.tensor(1.0, device=device, dtype=dtype),
        )
        z_quantiles = normal.icdf(1 - (1 - levels) / 2).reshape(len(levels), 1)
    
        n1, n0 = len(Y), len(A)
    
        # ---------------------------------------------------------
        # Split train / calibration data if requested
        # ---------------------------------------------------------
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
    
            Ytr = Y[shuffle1][:ntr1]
            Vtr = [V[0][shuffle0][:ntr0], V[1][shuffle1][:ntr1]]
            Atr = A[shuffle0][:ntr0]
    
            Ycal = Y[shuffle1][ntr1:]
            Vcal = [V[0][shuffle0][ntr0:], V[1][shuffle1][ntr1:]]
            Acal = A[shuffle0][ntr0:]
    
            if W is not None:
                Wtr = W[shuffle1][:ntr1]
                Wcal = W[shuffle1][ntr1:]
            else:
                Wtr, Wcal = None, None
        else:
            Ytr, Vtr, Wtr, Atr = Y, V, W, A
            Ycal, Vcal, Wcal, Acal = Y, V, W, A
            ncal1, ncal0 = n1, n0
    
        # ---------------------------------------------------------
        # Train model on training split
        # ---------------------------------------------------------
        self.train(
            Ytr,
            Atr,
            Vtr,
            Wtr,
            reg=reg,
            niter=niter,
            learn_rate=learn_rate,
            switch_grads_off=False,
            force_PD=force_PD,
            train_subsamples=512,
        )
    
        # ---------------------------------------------------------
        # Posterior mean on training split
        # ---------------------------------------------------------
        mean = self.post_mean(
            Ytr,
            Atr,
            Vtr,
            doA,
            W=Wtr,
            doW=doW,
            reg=reg,
            average_doA=average_doA,
            intervention_indices=intervention_indices,
        ).detach().to(device=device, dtype=dtype)
    
        # ---------------------------------------------------------
        # Optionally retrain on calibration split
        # ---------------------------------------------------------
        if retrain_hypers:
            self.train(
                Ycal,
                Acal,
                Vcal,
                Wcal,
                reg=reg,
                niter=retrain_iters,
                learn_rate=retrain_lr,
                switch_grads_off=False,
                force_PD=force_PD,
                train_subsamples=512,
            )
    
        # ---------------------------------------------------------
        # Bootstrap indices
        # ---------------------------------------------------------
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
    
        # ---------------------------------------------------------
        # Calibration loop
        # ---------------------------------------------------------
        Post_levels = torch.zeros(
            (len(nulist), len(doA) * N_w, len(levels)),
            device=device,
            dtype=dtype,
        )
    
        for b in range(len(bootstrap_inds1)):
            # bootstrap dataset from CALIBRATION split
            Yb = Ycal[bootstrap_inds1[b]]
            Vb = [Vcal[0][bootstrap_inds0[b]], Vcal[1][bootstrap_inds1[b]]]
            Ab = Acal[bootstrap_inds0[b]]
    
            if Wcal is not None:
                Wb = Wcal[bootstrap_inds1[b]]
            else:
                Wb = None
    
            meanb = self.post_mean(
                Yb,
                Ab,
                Vb,
                doA,
                W=Wb,
                doW=doW,
                reg=reg,
                average_doA=average_doA,
                intervention_indices=intervention_indices,
            ).detach().to(device=device, dtype=dtype)
    
            for k in range(len(nulist)):
                if scale_var:
                    varb = (
                        nulist[k]
                        * self.post_var(
                            Yb,
                            Ab,
                            Vb,
                            doA,
                            W=Wb,
                            doW=doW,
                            reg=reg,
                            latent=True,
                            average_doA=average_doA,
                            intervention_indices=intervention_indices,
                        ).detach()
                    )
                else:
                    varb = self.post_var(
                        Yb,
                        Ab,
                        Vb,
                        doA,
                        W=Wb,
                        doW=doW,
                        reg=reg,
                        latent=True,
                        nu=nulist[k],
                        average_doA=average_doA,
                        intervention_indices=intervention_indices,
                    ).detach()
    
                varb = varb.to(device=device, dtype=dtype)
    
                is_inside_region = (
                    (mean - meanb).abs() <= (varb.sqrt() @ z_quantiles.T)
                ).float()
    
                Post_levels[k] += is_inside_region / bootstrap_replications
    
        # ---------------------------------------------------------
        # Score calibration loss
        # ---------------------------------------------------------
        Calibration_losses = torch.zeros(len(nulist), device=device, dtype=dtype)
    
        for k in range(len(nulist)):
            if marginal_loss:
                Calibration_losses[k] = (Post_levels[k].mean(0) - levels).abs().mean()
            else:
                Calibration_losses[k] = (Post_levels[k] - levels).abs().mean()
    
        return Post_levels, Calibration_losses

    
