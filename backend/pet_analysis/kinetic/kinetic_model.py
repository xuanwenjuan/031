import logging
import numpy as np
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None

try:
    from scipy.optimize import least_squares
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    least_squares = None

logger = logging.getLogger(__name__)


@dataclass
class KineticFittingResult:
    k1: float
    k2: float
    k3: float
    k4: float
    bpnd: float
    r_squared: float
    k1_stderr: Optional[float] = None
    k2_stderr: Optional[float] = None
    k3_stderr: Optional[float] = None
    k4_stderr: Optional[float] = None
    bpnd_stderr: Optional[float] = None
    fitted_tac: np.ndarray = field(default_factory=lambda: np.array([]))
    input_function: np.ndarray = field(default_factory=lambda: np.array([]))
    n_iterations: int = 0
    converged: bool = False
    residual_norm: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'k1': self.k1,
            'k2': self.k2,
            'k3': self.k3,
            'k4': self.k4,
            'bpnd': self.bpnd,
            'r_squared': self.r_squared,
            'k1_stderr': self.k1_stderr,
            'k2_stderr': self.k2_stderr,
            'k3_stderr': self.k3_stderr,
            'k4_stderr': self.k4_stderr,
            'bpnd_stderr': self.bpnd_stderr,
            'fitted_tac': self.fitted_tac.tolist(),
            'input_function': self.input_function.tolist(),
            'n_iterations': self.n_iterations,
            'converged': self.converged,
            'residual_norm': self.residual_norm,
        }


class TwoCompartmentModel:
    """
    两组织房室模型 (2-Tissue Compartment Model, 2TCM)

    模型方程:
        dC1/dt = K1*Cp - (k2+k3)*C1 + k4*C2
        dC2/dt = k3*C1 - k4*C2
        Ct(t) = (1-Vb)*(C1(t)+C2(t)) + Vb*Cp(t)

    使用:
        - scipy.optimize.least_squares (Levenberg-Marquardt)
        - PyTorch autograd 加速雅可比矩阵计算
    """

    DEFAULT_PARAM_BOUNDS_NP = {
        'K1': (1e-3, 1.0),
        'k2': (1e-3, 1.0),
        'k3': (1e-5, 0.5),
        'k4': (1e-6, 0.1),
        'Vb': (0.0, 0.1),
    }

    DEFAULT_INITIAL_PARAMS = {
        'K1': 0.10,
        'k2': 0.08,
        'k3': 0.04,
        'k4': 0.008,
        'Vb': 0.05,
    }

    PARAM_NAMES = ['K1', 'k2', 'k3', 'k4', 'Vb']

    def __init__(self,
                 time_points: np.ndarray,
                 tac_target: np.ndarray,
                 reference_tac: np.ndarray,
                 frame_durations: Optional[np.ndarray] = None,
                 device: Optional[str] = None):
        if not HAS_TORCH:
            raise ImportError("PyTorch未安装，无法使用动力学建模模块")
        if not HAS_SCIPY:
            raise ImportError("SciPy未安装，无法使用动力学建模模块")

        self.time_points = np.asarray(time_points, dtype=np.float64)
        self.tac_target = np.asarray(tac_target, dtype=np.float64)
        self.reference_tac = np.asarray(reference_tac, dtype=np.float64)
        self.n_frames = len(self.time_points)

        if frame_durations is None:
            td = np.diff(np.concatenate([[0], self.time_points * 60.0]))
            self.frame_durations = td if len(td) == self.n_frames else \
                np.concatenate([td, [td[-1]]])[:self.n_frames]
        else:
            self.frame_durations = np.asarray(frame_durations, dtype=np.float64)
            if len(self.frame_durations) < self.n_frames:
                self.frame_durations = np.pad(self.frame_durations,
                                              (0, self.n_frames - len(self.frame_durations)),
                                              mode='edge')

        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        logger.info(f"使用计算设备: {self.device}")

        self._cp_np = self._estimate_input_function()
        self._cp_torch = torch.tensor(self._cp_np, dtype=torch.float64,
                                       device=self.device, requires_grad=False)
        self._t_torch = torch.tensor(self.time_points, dtype=torch.float64,
                                      device=self.device, requires_grad=False)
        self._target_torch = torch.tensor(self.tac_target, dtype=torch.float64,
                                           device=self.device, requires_grad=False)
        self._dt_torch = torch.tensor(self.frame_durations / 60.0, dtype=torch.float64,
                                       device=self.device, requires_grad=False)
        self._weight_torch = 1.0 / (torch.abs(self._target_torch) + 1e-5)

        self._cached_convolution_matrix = None
        self._precompute_convolution_exp()

    def _precompute_convolution_exp(self):
        n = self.n_frames
        t = self.time_points
        dt = self.frame_durations / 60.0
        self._weights_np = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1):
                dt_ij = t[i] - t[j]
                if j == 0 and i == 0:
                    w = dt[0]
                elif j == 0:
                    w = dt[0] / 2.0
                elif j == i:
                    w = dt[i] / 2.0
                else:
                    w = (dt[j - 1] + dt[j]) / 2.0
                self._weights_np[i, j] = w
        self._t_diff_np = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1):
                self._t_diff_np[i, j] = self.time_points[i] - self.time_points[j]

    def _estimate_input_function(self) -> np.ndarray:
        ref_tac = self.reference_tac.copy()
        t = self.time_points.copy()
        n = len(t)
        idx_max = int(np.argmax(ref_tac))
        if idx_max < 1:
            idx_max = min(2, n - 1)

        Cp = np.zeros_like(ref_tac)
        if idx_max > 0:
            t_peak = t[idx_max]
            Cp_peak = ref_tac[idx_max] * 1.25
            alpha_rise = 3.0
            for i in range(idx_max + 1):
                Cp[i] = Cp_peak * (1.0 - np.exp(-alpha_rise * t[i] / max(t_peak, 0.01)))
        else:
            Cp[0] = ref_tac[0] * 1.5

        if idx_max < n - 1:
            decay_tail = ref_tac[idx_max:]
            if len(decay_tail) >= 3:
                try:
                    t_tail = t[idx_max:] - t[idx_max]
                    log_y = np.log(np.maximum(decay_tail, 1e-10))
                    coef = np.polyfit(t_tail, log_y, 1)
                    lam = -coef[0] if coef[0] < 0 else 0.02
                    for i in range(idx_max, n):
                        dt = t[i] - t[idx_max]
                        Cp[i] = Cp[idx_max] * np.exp(-lam * dt)
                except Exception as e:
                    logger.warning(f"衰减尾部拟合失败: {e}")
                    Cp[idx_max:] = ref_tac[idx_max:] * 1.15
            else:
                Cp[idx_max:] = ref_tac[idx_max:] * 1.15

        Cp = np.maximum(Cp, ref_tac * 0.4)
        Cp = np.maximum(Cp, 1e-5)
        return Cp

    def simulate_2tcm_np(self, params_np: np.ndarray) -> np.ndarray:
        K1, k2, k3, k4, Vb = params_np
        Cp = self._cp_np
        t = self.time_points
        n = self.n_frames
        W = self._weights_np
        TD = self._t_diff_np

        k_sum = k2 + k3
        sqrt_term = np.sqrt(max((k_sum - k4) ** 2 + 4.0 * k3 * k2, 1e-20))
        alpha1 = 0.5 * (k_sum + k4 + sqrt_term)
        alpha2 = 0.5 * (k_sum + k4 - sqrt_term)

        denom = alpha1 - alpha2 + 1e-20
        A1 = K1 * (alpha1 - k4) / denom
        A2 = K1 * (k4 - alpha2) / denom
        B1 = K1 * k3 / denom
        B2 = -K1 * k3 / denom

        C1 = np.zeros(n, dtype=np.float64)
        C2 = np.zeros(n, dtype=np.float64)
        for i in range(n):
            exp1 = np.exp(-alpha1 * TD[i, :i + 1])
            exp2 = np.exp(-alpha2 * TD[i, :i + 1])
            w = W[i, :i + 1]
            cp_w = Cp[:i + 1] * w
            C1[i] = A1 * np.sum(cp_w * exp1) + A2 * np.sum(cp_w * exp2)
            C2[i] = B1 * np.sum(cp_w * exp1) + B2 * np.sum(cp_w * exp2)

        Ct = (1.0 - Vb) * (C1 + C2) + Vb * Cp
        return Ct

    def simulate_2tcm_torch(self, params_tensor: torch.Tensor) -> torch.Tensor:
        K1 = params_tensor[0]
        k2 = params_tensor[1]
        k3 = params_tensor[2]
        k4 = params_tensor[3]
        Vb = params_tensor[4]

        cp = self._cp_torch
        n = self.n_frames
        td = self._t_torch

        k_sum = k2 + k3
        sq = torch.sqrt(torch.clamp((k_sum - k4) ** 2 + 4.0 * k3 * k2, min=1e-20))
        alpha1 = 0.5 * (k_sum + k4 + sq)
        alpha2 = 0.5 * (k_sum + k4 - sq)
        denom = alpha1 - alpha2 + 1e-20
        A1 = K1 * (alpha1 - k4) / denom
        A2 = K1 * (k4 - alpha2) / denom
        B1 = K1 * k3 / denom
        B2 = -K1 * k3 / denom

        Ct_list = []
        for i in range(n):
            td_ij = td[:i + 1] * (-1.0) + td[i]
            weights = torch.zeros(i + 1, dtype=torch.float64, device=self.device)
            if i == 0:
                weights[0] = self._dt_torch[0]
            else:
                weights[0] = self._dt_torch[0] / 2.0
                weights[-1] = self._dt_torch[i] / 2.0
                if i > 1:
                    mid_weights = (self._dt_torch[:i - 1] + self._dt_torch[1:i]) / 2.0
                    weights[1:i] = mid_weights
            cp_w = cp[:i + 1] * weights
            e1 = torch.exp(-alpha1 * td_ij)
            e2 = torch.exp(-alpha2 * td_ij)
            c1i = A1 * torch.sum(cp_w * e1) + A2 * torch.sum(cp_w * e2)
            c2i = B1 * torch.sum(cp_w * e1) + B2 * torch.sum(cp_w * e2)
            cti = (1.0 - Vb) * (c1i + c2i) + Vb * cp[i]
            Ct_list.append(cti)

        return torch.stack(Ct_list)

    def compute_residual_torch(self, params_tensor: torch.Tensor) -> torch.Tensor:
        y_pred = self.simulate_2tcm_torch(params_tensor)
        residual = (y_pred - self._target_torch) * self._weight_torch
        return residual

    def compute_jacobian_autograd(self, params_np: np.ndarray) -> np.ndarray:
        params = torch.tensor(params_np, dtype=torch.float64, device=self.device,
                               requires_grad=True)
        residual = self.compute_residual_torch(params)

        J = torch.zeros((self.n_frames, 5), dtype=torch.float64, device=self.device)
        for i in range(self.n_frames):
            params.grad = None
            residual[i].backward(retain_graph=True)
            if params.grad is not None:
                J[i, :] = params.grad.clone()

        return J.detach().cpu().numpy()

    def _residual_func(self, params_np: np.ndarray) -> np.ndarray:
        try:
            y_pred = self.simulate_2tcm_np(params_np)
            residual = (y_pred - self.tac_target) / (np.abs(self.tac_target) + 1e-5)
            return residual.astype(np.float64)
        except Exception as e:
            logger.warning(f"数值残差计算异常: {e}, 返回大残差")
            return np.full(self.n_frames, 1e6, dtype=np.float64)

    def _jacobian_func(self, params_np: np.ndarray) -> np.ndarray:
        try:
            return self.compute_jacobian_autograd(params_np)
        except Exception as e:
            logger.warning(f"PyTorch雅可比计算异常: {e}, 使用数值近似")
            return self._jacobian_numerical(params_np)

    def _jacobian_numerical(self, params_np: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        n_p = len(params_np)
        J = np.zeros((self.n_frames, n_p), dtype=np.float64)
        r0 = self._residual_func(params_np)
        for j in range(n_p):
            p_plus = params_np.copy()
            step = max(abs(params_np[j]) * eps, eps)
            p_plus[j] += step
            r_plus = self._residual_func(p_plus)
            J[:, j] = (r_plus - r0) / step
        return J

    def compute_r_squared(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot < 1e-20:
            return 1.0 if ss_res < 1e-20 else 0.0
        return float(1.0 - ss_res / ss_tot)

    def levenberg_marquardt_fit(self,
                                initial_params: Optional[Dict[str, float]] = None,
                                bounds: Optional[Dict[str, Tuple[float, float]]] = None,
                                max_iter: int = 300,
                                tol: float = 1e-10,
                                use_autograd_jac: bool = True) -> KineticFittingResult:
        if initial_params is None:
            initial_params = self.DEFAULT_INITIAL_PARAMS.copy()
        if bounds is None:
            bounds = self.DEFAULT_PARAM_BOUNDS_NP.copy()

        p0 = np.array([initial_params[name] for name in self.PARAM_NAMES], dtype=np.float64)
        lb = np.array([bounds[name][0] for name in self.PARAM_NAMES], dtype=np.float64)
        ub = np.array([bounds[name][1] for name in self.PARAM_NAMES], dtype=np.float64)
        p0 = np.clip(p0, lb, ub)

        jac_func = self._jacobian_func if use_autograd_jac else '2-point'

        try:
            ls_result = least_squares(
                fun=self._residual_func,
                x0=p0,
                jac=jac_func,
                bounds=(lb, ub),
                method='trf',
                ftol=tol,
                xtol=tol,
                gtol=1e-8,
                max_nfev=max_iter * 5,
                x_scale='jac',
                loss='linear',
            )

            opt_params = ls_result.x
            y_pred = self.simulate_2tcm_np(opt_params)
            r_squared = self.compute_r_squared(self.tac_target, y_pred)
            K1, k2, k3, k4, Vb = opt_params
            bpnd = k3 / (k4 + 1e-20)

            dof = max(self.n_frames - 5, 1)
            residual = ls_result.fun
            mse = np.sum(residual ** 2) / dof
            J_final = ls_result.jac if ls_result.jac is not None else self._jacobian_numerical(opt_params)
            try:
                cov = mse * np.linalg.pinv(J_final.T @ J_final + 1e-12 * np.eye(5))
                param_std = np.sqrt(np.maximum(np.diag(cov), 0.0))
                k1_se, k2_se, k3_se, k4_se, vb_se = param_std
                d_bpnd_dk3 = 1.0 / (k4 + 1e-20)
                d_bpnd_dk4 = -k3 / (k4 ** 2 + 1e-20)
                var_bpnd = (d_bpnd_dk3 ** 2) * k3_se ** 2 + \
                           (d_bpnd_dk4 ** 2) * k4_se ** 2 + \
                           2 * d_bpnd_dk3 * d_bpnd_dk4 * cov[2, 3]
                bpnd_se = float(np.sqrt(max(var_bpnd, 0.0)))
            except Exception as e:
                logger.warning(f"标准误计算失败: {e}")
                k1_se = k2_se = k3_se = k4_se = bpnd_se = None

            return KineticFittingResult(
                k1=float(K1),
                k2=float(k2),
                k3=float(k3),
                k4=float(k4),
                bpnd=float(bpnd),
                r_squared=float(r_squared),
                k1_stderr=float(k1_se) if k1_se is not None else None,
                k2_stderr=float(k2_se) if k2_se is not None else None,
                k3_stderr=float(k3_se) if k3_se is not None else None,
                k4_stderr=float(k4_se) if k4_se is not None else None,
                bpnd_stderr=bpnd_se,
                fitted_tac=y_pred.astype(np.float64),
                input_function=self._cp_np.copy(),
                n_iterations=int(getattr(ls_result, 'nfev', 0)),
                converged=bool(ls_result.success),
                residual_norm=float(np.linalg.norm(residual)),
            )
        except Exception as e:
            logger.error(f"LM拟合失败: {e}")
            import traceback
            traceback.print_exc()
            raise

    def fit_with_multistart(self, n_starts: int = 8, seed: int = 42,
                            **fit_kwargs) -> KineticFittingResult:
        rng = np.random.RandomState(seed)
        best_result: Optional[KineticFittingResult] = None
        best_r2 = -float('inf')
        bounds_np = self.DEFAULT_PARAM_BOUNDS_NP

        for start_idx in range(n_starts):
            if start_idx == 0:
                init = self.DEFAULT_INITIAL_PARAMS.copy()
            else:
                init = {}
                for name in self.PARAM_NAMES:
                    lo, hi = bounds_np[name]
                    if name == 'Vb':
                        init[name] = 0.05
                    else:
                        log_lo = np.log10(lo)
                        log_hi = np.log10(hi)
                        mid = (log_lo + log_hi) / 2.0
                        spread = 0.35 * (log_hi - log_lo)
                        log_val = mid + rng.uniform(-spread, spread)
                        init[name] = float(10.0 ** log_val)
                        init[name] = np.clip(init[name], lo, hi)

            try:
                result = self.levenberg_marquardt_fit(initial_params=init, **fit_kwargs)
                if result.r_squared > best_r2:
                    best_r2 = result.r_squared
                    best_result = result
                logger.info(f"多起点{start_idx + 1}/{n_starts}: R²={result.r_squared:.5f}, "
                            f"BPND={result.bpnd:.3f}")
            except Exception as e:
                logger.warning(f"多起点{start_idx + 1}失败: {e}")

        if best_result is None:
            raise RuntimeError("所有拟合起点均失败")
        return best_result


def compute_z_scores(params: Dict[str, float],
                     reference_stats: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    z_scores = {}
    for param_name in ['bpnd', 'k1', 'k2', 'k3', 'k4']:
        if param_name in params and param_name in reference_stats:
            mean = reference_stats[param_name].get('mean')
            std = reference_stats[param_name].get('std')
            if mean is not None and std is not None and std > 1e-20:
                z_scores[f'{param_name}_zscore'] = float((params[param_name] - mean) / std)
            else:
                z_scores[f'{param_name}_zscore'] = None
    return z_scores


def fit_2tcm_model(time_points: np.ndarray,
                   striatum_tac: np.ndarray,
                   reference_tac: np.ndarray,
                   frame_durations: Optional[np.ndarray] = None,
                   use_multistart: bool = True,
                   **kwargs) -> KineticFittingResult:
    model = TwoCompartmentModel(
        time_points=time_points,
        tac_target=striatum_tac,
        reference_tac=reference_tac,
        frame_durations=frame_durations,
    )
    if use_multistart:
        return model.fit_with_multistart(**kwargs)
    else:
        return model.levenberg_marquardt_fit(**kwargs)
