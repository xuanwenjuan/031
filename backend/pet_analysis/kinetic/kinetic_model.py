import logging
import numpy as np
from typing import Dict, Any, Optional, Tuple, List, Union
from dataclasses import dataclass, field

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None

try:
    from scipy.optimize import least_squares, curve_fit
    from scipy.interpolate import interp1d
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    least_squares = None

logger = logging.getLogger(__name__)


@dataclass
class KineticFittingResult:
    model_type: str = '2TCM'
    k1: Optional[float] = None
    k2: Optional[float] = None
    k3: Optional[float] = None
    k4: Optional[float] = None
    bpnd: float = 0.0
    r_squared: float = 0.0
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
    aic: float = 0.0
    aicc: float = 0.0
    bic: float = 0.0
    n_params: int = 0
    r1: Optional[float] = None
    k2a: Optional[float] = None
    k2a_stderr: Optional[float] = None
    r1_stderr: Optional[float] = None
    region_name: str = 'striatum'

    def to_dict(self) -> Dict[str, Any]:
        return {
            'model_type': self.model_type,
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
            'aic': self.aic,
            'aicc': self.aicc,
            'bic': self.bic,
            'n_params': self.n_params,
            'r1': self.r1,
            'k2a': self.k2a,
            'r1_stderr': self.r1_stderr,
            'k2a_stderr': self.k2a_stderr,
            'region_name': self.region_name,
        }


def compute_information_criteria(n_data: int, n_params: int,
                                 ssr: float) -> Dict[str, float]:
    """
    计算信息准则
    AIC: Akaike Information Criterion
    AICc: AIC with small sample correction
    BIC: Bayesian Information Criterion
    """
    if n_data - n_params - 1 <= 0:
        n_data_eff = max(n_data, n_params + 2)
    else:
        n_data_eff = n_data

    aic = n_data * np.log(ssr / max(n_data, 1)) + 2 * n_params
    aicc = aic + (2 * n_params * (n_params + 1)) / max(n_data_eff - n_params - 1, 1)
    bic = n_data * np.log(ssr / max(n_data, 1)) + n_params * np.log(max(n_data, 1))

    return {'aic': float(aic), 'aicc': float(aicc), 'bic': float(bic)}


class TwoCompartmentModel:
    DEFAULT_PARAM_BOUNDS_NP = {
        'K1': (1e-3, 1.0),
        'k2': (1e-3, 1.0),
        'k3': (1e-5, 0.5),
        'k4': (1e-6, 0.1),
        'Vb': (0.0, 0.1),
    }
    DEFAULT_INITIAL_PARAMS = {
        'K1': 0.10, 'k2': 0.08, 'k3': 0.04, 'k4': 0.008, 'Vb': 0.05,
    }
    PARAM_NAMES = ['K1', 'k2', 'k3', 'k4', 'Vb']
    MODEL_NAME = '2TCM'
    N_PARAMS = 5

    def __init__(self, time_points, tac_target, reference_tac,
                 frame_durations=None, device=None):
        if not HAS_TORCH:
            raise ImportError("PyTorch未安装")
        if not HAS_SCIPY:
            raise ImportError("SciPy未安装")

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
        self._precompute_convolution_exp()

    def _precompute_convolution_exp(self):
        n = self.n_frames
        t = self.time_points
        dt = self.frame_durations / 60.0
        self._weights_np = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1):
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

    def _estimate_input_function(self):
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

    def simulate_2tcm_np(self, params_np):
        K1, k2, k3, k4, Vb = params_np
        Cp = self._cp_np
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

    def compute_r_squared(self, y_true, y_pred):
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot < 1e-20:
            return 1.0 if ss_res < 1e-20 else 0.0
        return float(1.0 - ss_res / ss_tot)

    def _residual_func(self, params_np):
        try:
            y_pred = self.simulate_2tcm_np(params_np)
            residual = (y_pred - self.tac_target) / (np.abs(self.tac_target) + 1e-5)
            return residual.astype(np.float64)
        except Exception as e:
            logger.warning(f"数值残差计算异常: {e}")
            return np.full(self.n_frames, 1e6, dtype=np.float64)

    def _jacobian_numerical(self, params_np, eps=1e-6):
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

    def levenberg_marquardt_fit(self, initial_params=None, bounds=None,
                                 max_iter=300, tol=1e-10):
        if initial_params is None:
            initial_params = self.DEFAULT_INITIAL_PARAMS.copy()
        if bounds is None:
            bounds = self.DEFAULT_PARAM_BOUNDS_NP.copy()

        p0 = np.array([initial_params[name] for name in self.PARAM_NAMES], dtype=np.float64)
        lb = np.array([bounds[name][0] for name in self.PARAM_NAMES], dtype=np.float64)
        ub = np.array([bounds[name][1] for name in self.PARAM_NAMES], dtype=np.float64)
        p0 = np.clip(p0, lb, ub)

        try:
            ls_result = least_squares(
                fun=self._residual_func,
                x0=p0,
                jac='2-point',
                bounds=(lb, ub),
                method='trf',
                ftol=tol, xtol=tol, gtol=1e-8,
                max_nfev=max_iter * 5,
                x_scale='jac',
            )
            opt_params = ls_result.x
            y_pred = self.simulate_2tcm_np(opt_params)
            r_squared = self.compute_r_squared(self.tac_target, y_pred)
            K1, k2, k3, k4, Vb = opt_params
            bpnd = k3 / (k4 + 1e-20)
            ssr = np.sum(ls_result.fun ** 2)
            ic = compute_information_criteria(self.n_frames, self.N_PARAMS, ssr)

            dof = max(self.n_frames - self.N_PARAMS, 1)
            mse = ssr / dof
            J_final = ls_result.jac if ls_result.jac is not None else self._jacobian_numerical(opt_params)
            try:
                cov = mse * np.linalg.pinv(J_final.T @ J_final + 1e-12 * np.eye(self.N_PARAMS))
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
                model_type=self.MODEL_NAME,
                k1=float(K1), k2=float(k2), k3=float(k3), k4=float(k4),
                bpnd=float(bpnd), r_squared=float(r_squared),
                k1_stderr=float(k1_se) if k1_se is not None else None,
                k2_stderr=float(k2_se) if k2_se is not None else None,
                k3_stderr=float(k3_se) if k3_se is not None else None,
                k4_stderr=float(k4_se) if k4_se is not None else None,
                bpnd_stderr=bpnd_se,
                fitted_tac=y_pred.astype(np.float64),
                input_function=self._cp_np.copy(),
                n_iterations=int(getattr(ls_result, 'nfev', 0)),
                converged=bool(ls_result.success),
                residual_norm=float(np.linalg.norm(ls_result.fun)),
                aic=ic['aic'], aicc=ic['aicc'], bic=ic['bic'],
                n_params=self.N_PARAMS,
            )
        except Exception as e:
            logger.error(f"LM拟合失败: {e}")
            raise

    def fit_with_multistart(self, n_starts=5, seed=42, **fit_kwargs):
        """
        多起点随机初始化拟合，避免局部最优

        Args:
            n_starts: 起点数量，默认5组
            seed: 随机种子
            **fit_kwargs: 传递给levenberg_marquardt_fit的参数

        Returns:
            最优拟合结果（基于AICc选择）
        """
        rng = np.random.RandomState(seed)
        all_results = []
        bounds_np = self.DEFAULT_PARAM_BOUNDS_NP

        for start_idx in range(n_starts):
            if start_idx == 0:
                init = self.DEFAULT_INITIAL_PARAMS.copy()
            else:
                init = self._generate_random_initial_params(rng, bounds_np)

            try:
                result = self.levenberg_marquardt_fit(initial_params=init, **fit_kwargs)
                all_results.append(result)
            except Exception as e:
                logger.warning(f"多起点{start_idx + 1}失败: {e}")

        if not all_results:
            raise RuntimeError("所有拟合起点均失败")

        best_result = self._select_best_result(all_results)
        best_result.n_iterations = sum(r.n_iterations for r in all_results)
        logger.info(f"多起点拟合完成: {len(all_results)}/{n_starts}成功, "
                    f"最优R²={best_result.r_squared:.4f}, AICc={best_result.aicc:.2f}")
        return best_result

    def _generate_random_initial_params(self, rng, bounds_np):
        """生成随机初始参数，使用对数空间均匀采样以覆盖更广范围"""
        init = {}
        for name in self.PARAM_NAMES:
            lo, hi = bounds_np[name]
            if name == 'Vb':
                init[name] = float(rng.uniform(0.02, 0.08))
            else:
                log_lo = np.log10(lo) if lo > 0 else -5.0
                log_hi = np.log10(hi) if hi > 0 else 0.0

                mid = (log_lo + log_hi) / 2.0
                spread = 0.5 * (log_hi - log_lo)
                log_val = mid + rng.uniform(-spread, spread)
                init[name] = float(10.0 ** log_val)
                init[name] = float(np.clip(init[name], lo, hi))

        if self._is_param_valid(init):
            return init

        for _ in range(10):
            init_candidate = {}
            for name in self.PARAM_NAMES:
                lo, hi = bounds_np[name]
                if name == 'Vb':
                    init_candidate[name] = float(rng.uniform(0.02, 0.08))
                else:
                    log_lo = np.log10(lo) if lo > 0 else -5.0
                    log_hi = np.log10(hi) if hi > 0 else 0.0
                    log_val = rng.uniform(log_lo, log_hi)
                    init_candidate[name] = float(10.0 ** log_val)
                    init_candidate[name] = float(np.clip(init_candidate[name], lo, hi))
            if self._is_param_valid(init_candidate):
                return init_candidate

        return self.DEFAULT_INITIAL_PARAMS.copy()

    def _is_param_valid(self, params):
        """检查初始参数是否产生合理的TAC曲线形状"""
        try:
            p = np.array([params[name] for name in self.PARAM_NAMES], dtype=np.float64)
            y_pred = self.simulate_2tcm_np(p)
            if np.any(np.isnan(y_pred)) or np.any(np.isinf(y_pred)):
                return False
            if np.max(y_pred) <= 0 or np.min(y_pred) < 0:
                return False
            if np.max(y_pred) > 1e6:
                return False
            return True
        except Exception:
            return False

    @staticmethod
    def _select_best_result(results):
        """
        选择最优拟合结果
        优先使用AICc（兼顾拟合优度和模型复杂度），
        AICc相差不大时（<2）选择R²更高的
        """
        if len(results) == 1:
            return results[0]

        sorted_by_aicc = sorted(results, key=lambda r: r.aicc)
        best_aicc = sorted_by_aicc[0]
        second_best = sorted_by_aicc[1] if len(sorted_by_aicc) > 1 else None

        if second_best is None:
            return best_aicc

        delta_aicc = second_best.aicc - best_aicc.aicc
        if delta_aicc < 2.0:
            if second_best.r_squared > best_aicc.r_squared:
                return second_best

        return best_aicc


class SimplifiedReferenceTissueModel:
    """
    简化参考组织模型 (Simplified Reference Tissue Model, SRTM)
    
    无需动脉输入函数，直接以参考区域TAC作为输入。
    模型参数: R1 (K1_target/K1_ref), k2 (靶区出脑速率), k2a = k2/(1+BPND)
    
    方程: Ct(t) = R1 * Cr(t) + (k2 - R1*k2a) * ∫Cr(τ)exp(-k2a(t-τ)) dτ
    
    优势:
      - 无需动脉采血
      - 只有3个参数，更稳健
      - 适合临床常规使用
    """

    MODEL_NAME = 'SRTM'
    N_PARAMS = 3
    PARAM_NAMES = ['R1', 'k2', 'k2a']

    DEFAULT_INITIAL_PARAMS = {
        'R1': 1.0,
        'k2': 0.1,
        'k2a': 0.03,
    }
    DEFAULT_PARAM_BOUNDS = {
        'R1': (0.1, 3.0),
        'k2': (0.001, 1.0),
        'k2a': (0.0001, 0.3),
    }

    def __init__(self,
                 time_points: np.ndarray,
                 target_tac: np.ndarray,
                 reference_tac: np.ndarray,
                 frame_durations: Optional[np.ndarray] = None):
        if not HAS_SCIPY:
            raise ImportError("SciPy未安装")

        self.time_points = np.asarray(time_points, dtype=np.float64)
        self.target_tac = np.asarray(target_tac, dtype=np.float64)
        self.reference_tac = np.asarray(reference_tac, dtype=np.float64)
        self.n_frames = len(self.time_points)

        if frame_durations is None:
            self.frame_durations = np.diff(np.concatenate([[0], self.time_points * 60.0]))
            if len(self.frame_durations) < self.n_frames:
                self.frame_durations = np.concatenate([self.frame_durations,
                                                       [self.frame_durations[-1]]])[:self.n_frames]
        else:
            self.frame_durations = np.asarray(frame_durations, dtype=np.float64)
            if len(self.frame_durations) < self.n_frames:
                self.frame_durations = np.pad(self.frame_durations,
                                              (0, self.n_frames - len(self.frame_durations)),
                                              mode='edge')

        self._precompute_integral_basis()

    def _precompute_integral_basis(self):
        n = self.n_frames
        t = self.time_points
        dt_min = self.frame_durations / 60.0
        self._weights = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1):
                if j == 0 and i == 0:
                    w = dt_min[0]
                elif j == 0:
                    w = dt_min[0] / 2.0
                elif j == i:
                    w = dt_min[i] / 2.0
                else:
                    w = (dt_min[j - 1] + dt_min[j]) / 2.0
                self._weights[i, j] = w
        self._t_diff = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1):
                self._t_diff[i, j] = t[i] - t[j]

    def simulate_srtm_np(self, params_np: np.ndarray) -> np.ndarray:
        R1, k2, k2a = params_np
        n = self.n_frames
        Cr = self.reference_tac
        TD = self._t_diff
        W = self._weights

        conv = np.zeros(n, dtype=np.float64)
        for i in range(n):
            exp_term = np.exp(-k2a * TD[i, :i + 1])
            cr_w = Cr[:i + 1] * W[i, :i + 1]
            conv[i] = np.sum(cr_w * exp_term)

        Ct = R1 * Cr + (k2 - R1 * k2a) * conv
        return Ct

    def compute_r_squared(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot < 1e-20:
            return 1.0 if ss_res < 1e-20 else 0.0
        return float(1.0 - ss_res / ss_tot)

    def _residual_func(self, params_np: np.ndarray) -> np.ndarray:
        try:
            y_pred = self.simulate_srtm_np(params_np)
            weight = 1.0 / (np.abs(self.target_tac) + 1e-5)
            residual = (y_pred - self.target_tac) * weight
            return residual.astype(np.float64)
        except Exception as e:
            logger.warning(f"SRTM残差计算异常: {e}")
            return np.full(self.n_frames, 1e6, dtype=np.float64)

    def fit(self, initial_params: Optional[Dict[str, float]] = None,
            bounds: Optional[Dict[str, Tuple[float, float]]] = None,
            max_iter: int = 500,
            tol: float = 1e-10) -> KineticFittingResult:
        if initial_params is None:
            initial_params = self.DEFAULT_INITIAL_PARAMS.copy()
        if bounds is None:
            bounds = self.DEFAULT_PARAM_BOUNDS.copy()

        p0 = np.array([initial_params[name] for name in self.PARAM_NAMES], dtype=np.float64)
        lb = np.array([bounds[name][0] for name in self.PARAM_NAMES], dtype=np.float64)
        ub = np.array([bounds[name][1] for name in self.PARAM_NAMES], dtype=np.float64)
        p0 = np.clip(p0, lb, ub)

        try:
            ls_result = least_squares(
                fun=self._residual_func,
                x0=p0,
                jac='2-point',
                bounds=(lb, ub),
                method='trf',
                ftol=tol, xtol=tol, gtol=1e-8,
                max_nfev=max_iter * 5,
                x_scale='jac',
            )

            opt_params = ls_result.x
            y_pred = self.simulate_srtm_np(opt_params)
            R1, k2, k2a = opt_params
            r_squared = self.compute_r_squared(self.target_tac, y_pred)

            bpnd = (k2 / (k2a + 1e-20)) - 1.0
            bpnd = max(bpnd, 0.0)

            ssr = np.sum(ls_result.fun ** 2)
            ic = compute_information_criteria(self.n_frames, self.N_PARAMS, ssr)

            dof = max(self.n_frames - self.N_PARAMS, 1)
            mse = ssr / dof
            try:
                J_final = ls_result.jac
                if J_final is None or J_final.shape[1] != self.N_PARAMS:
                    J_final = np.zeros((self.n_frames, self.N_PARAMS))
                    r0 = self._residual_func(opt_params)
                    for j in range(self.N_PARAMS):
                        p_plus = opt_params.copy()
                        step = max(abs(opt_params[j]) * 1e-6, 1e-8)
                        p_plus[j] += step
                        r_plus = self._residual_func(p_plus)
                        J_final[:, j] = (r_plus - r0) / step

                cov = mse * np.linalg.pinv(J_final.T @ J_final + 1e-12 * np.eye(self.N_PARAMS))
                param_std = np.sqrt(np.maximum(np.diag(cov), 0.0))
                R1_se, k2_se, k2a_se = param_std

                d_bpnd_dk2 = 1.0 / (k2a + 1e-20)
                d_bpnd_dk2a = -k2 / (k2a ** 2 + 1e-20)
                var_bpnd = (d_bpnd_dk2 ** 2) * k2_se ** 2 + \
                           (d_bpnd_dk2a ** 2) * k2a_se ** 2 + \
                           2 * d_bpnd_dk2 * d_bpnd_dk2a * cov[1, 2]
                bpnd_se = float(np.sqrt(max(var_bpnd, 0.0)))
            except Exception as e:
                logger.warning(f"SRTM标准误计算失败: {e}")
                R1_se = k2_se = k2a_se = bpnd_se = None

            return KineticFittingResult(
                model_type=self.MODEL_NAME,
                k1=None, k2=float(k2), k3=None, k4=None,
                bpnd=float(bpnd),
                r_squared=float(r_squared),
                k1_stderr=None,
                k2_stderr=float(k2_se) if k2_se is not None else None,
                k3_stderr=None,
                k4_stderr=None,
                bpnd_stderr=bpnd_se,
                fitted_tac=y_pred.astype(np.float64),
                input_function=self.reference_tac.copy(),
                n_iterations=int(getattr(ls_result, 'nfev', 0)),
                converged=bool(ls_result.success),
                residual_norm=float(np.linalg.norm(ls_result.fun)),
                aic=ic['aic'], aicc=ic['aicc'], bic=ic['bic'],
                n_params=self.N_PARAMS,
                r1=float(R1), k2a=float(k2a),
                r1_stderr=float(R1_se) if R1_se is not None else None,
                k2a_stderr=float(k2a_se) if k2a_se is not None else None,
            )
        except Exception as e:
            logger.error(f"SRTM拟合失败: {e}")
            import traceback
            traceback.print_exc()
            raise

    def fit_with_multistart(self, n_starts: int = 5, seed: int = 42,
                            **fit_kwargs) -> KineticFittingResult:
        """
        多起点随机初始化拟合，避免局部最优

        Args:
            n_starts: 起点数量，默认5组
            seed: 随机种子
            **fit_kwargs: 传递给fit的参数

        Returns:
            最优拟合结果（基于AICc选择）
        """
        rng = np.random.RandomState(seed)
        all_results = []

        for start_idx in range(n_starts):
            if start_idx == 0:
                init = self.DEFAULT_INITIAL_PARAMS.copy()
            else:
                init = self._generate_random_initial_params(rng)

            try:
                result = self.fit(initial_params=init, **fit_kwargs)
                all_results.append(result)
            except Exception as e:
                logger.warning(f"SRTM多起点{start_idx + 1}失败: {e}")

        if not all_results:
            raise RuntimeError("SRTM所有拟合起点均失败")

        best_result = self._select_best_result(all_results)
        best_result.n_iterations = sum(r.n_iterations for r in all_results)
        logger.info(f"SRTM多起点拟合完成: {len(all_results)}/{n_starts}成功, "
                    f"最优R²={best_result.r_squared:.4f}, AICc={best_result.aicc:.2f}")
        return best_result

    def _generate_random_initial_params(self, rng):
        """生成随机初始参数，对数空间采样"""
        init = {}
        for name in self.PARAM_NAMES:
            lo, hi = self.DEFAULT_PARAM_BOUNDS[name]
            log_lo = np.log10(lo) if lo > 0 else -5.0
            log_hi = np.log10(hi) if hi > 0 else 0.0

            mid = (log_lo + log_hi) / 2.0
            spread = 0.5 * (log_hi - log_lo)
            log_val = mid + rng.uniform(-spread, spread)
            init[name] = float(10.0 ** log_val)
            init[name] = float(np.clip(init[name], lo, hi))

        if self._is_param_valid(init):
            return init

        for _ in range(10):
            init_candidate = {}
            for name in self.PARAM_NAMES:
                lo, hi = self.DEFAULT_PARAM_BOUNDS[name]
                log_lo = np.log10(lo) if lo > 0 else -5.0
                log_hi = np.log10(hi) if hi > 0 else 0.0
                log_val = rng.uniform(log_lo, log_hi)
                init_candidate[name] = float(10.0 ** log_val)
                init_candidate[name] = float(np.clip(init_candidate[name], lo, hi))
            if self._is_param_valid(init_candidate):
                return init_candidate

        return self.DEFAULT_INITIAL_PARAMS.copy()

    def _is_param_valid(self, params):
        """检查初始参数是否产生合理的TAC曲线"""
        try:
            p = np.array([params[name] for name in self.PARAM_NAMES], dtype=np.float64)
            y_pred = self.simulate_srtm_np(p)
            if np.any(np.isnan(y_pred)) or np.any(np.isinf(y_pred)):
                return False
            if np.max(y_pred) <= 0 or np.min(y_pred) < 0:
                return False
            if np.max(y_pred) > 1e6:
                return False
            return True
        except Exception:
            return False

    @staticmethod
    def _select_best_result(results):
        """选择最优拟合结果（基于AICc）"""
        if len(results) == 1:
            return results[0]

        sorted_by_aicc = sorted(results, key=lambda r: r.aicc)
        best_aicc = sorted_by_aicc[0]
        second_best = sorted_by_aicc[1] if len(sorted_by_aicc) > 1 else None

        if second_best is None:
            return best_aicc

        delta_aicc = second_best.aicc - best_aicc.aicc
        if delta_aicc < 2.0:
            if second_best.r_squared > best_aicc.r_squared:
                return second_best

        return best_aicc


class ModelComparison:
    """模型比较与选择：基于AICc的自动推荐"""

    def __init__(self):
        self.results: Dict[str, KineticFittingResult] = {}
        self.recommended: str = ''

    def add_result(self, model_name: str, result: KineticFittingResult):
        self.results[model_name] = result

    def compare(self, criterion: str = 'aicc') -> Dict[str, Any]:
        if not self.results:
            raise ValueError("没有可比较的模型结果")

        values = {}
        for name, res in self.results.items():
            values[name] = {
                'aic': res.aic,
                'aicc': res.aicc,
                'bic': res.bic,
                'r_squared': res.r_squared,
                'n_params': res.n_params,
                'bpnd': res.bpnd,
            }

        model_names = list(self.results.keys())
        if len(model_names) < 2:
            return {
                'recommended': model_names[0] if model_names else None,
                'reason': '只有一个模型可用',
                'values': values,
                'delta_aicc': {},
                'akaike_weights': {},
            }

        crit_key = criterion.lower()
        crit_values = {name: getattr(res, crit_key) for name, res in self.results.items()}
        best_model = min(crit_values, key=crit_values.get)
        best_val = crit_values[best_model]

        delta = {name: v - best_val for name, v in crit_values.items()}

        exp_delta = {name: np.exp(-0.5 * d) for name, d in delta.items()}
        sum_exp = sum(exp_delta.values())
        akaike_weights = {name: float(w / sum_exp) for name, w in exp_delta.items()}

        reason_parts = []
        for name in sorted(delta, key=delta.get):
            w = akaike_weights[name]
            d = delta[name]
            if name == best_model:
                reason_parts.append(f"{name}: Δ{crit_key.upper()}={d:.2f}, 权重={w*100:.1f}% (推荐)")
            else:
                reason_parts.append(f"{name}: Δ{crit_key.upper()}={d:.2f}, 权重={w*100:.1f}%")

        self.recommended = best_model

        return {
            'recommended': best_model,
            'criterion': criterion,
            'reason': '; '.join(reason_parts),
            'delta': delta,
            'delta_aicc': delta if crit_key == 'aicc' else {},
            'akaike_weights': akaike_weights,
            'values': values,
            'all_results': {name: res.to_dict() for name, res in self.results.items()},
        }


class MultiRegionAnalyzer:
    """
    多脑区并行分析
    支持批量计算多个脑区的动力学参数
    生成参数热图、交互式表格数据
    """

    BRAIN_REGIONS = {
        'striatum': {'label': '纹状体 (全)', 'color': '#e53e3e', 'location': '基底节'},
        'caudate_left': {'label': '左侧尾状核', 'color': '#ed8936', 'location': '基底节'},
        'caudate_right': {'label': '右侧尾状核', 'color': '#dd6b20', 'location': '基底节'},
        'putamen_left': {'label': '左侧壳核', 'color': '#c53030', 'location': '基底节'},
        'putamen_right': {'label': '右侧壳核', 'color': '#9b2c2c', 'location': '基底节'},
        'nucleus_accumbens': {'label': '伏隔核', 'color': '#9f7aea', 'location': '基底节'},
        'thalamus': {'label': '丘脑', 'color': '#4299e1', 'location': '间脑'},
        'frontal_cortex': {'label': '前额叶皮层', 'color': '#38b2ac', 'location': '皮层'},
        'parietal_cortex': {'label': '顶叶皮层', 'color': '#319795', 'location': '皮层'},
        'temporal_cortex': {'label': '颞叶皮层', 'color': '#2c7a7b', 'location': '皮层'},
        'occipital_cortex': {'label': '枕叶皮层', 'color': '#285e61', 'location': '皮层'},
        'cerebellum': {'label': '小脑 (参考)', 'color': '#718096', 'location': '后脑'},
    }

    def __init__(self, time_points: np.ndarray,
                 reference_tac: np.ndarray,
                 frame_durations: Optional[np.ndarray] = None):
        self.time_points = np.asarray(time_points, dtype=np.float64)
        self.reference_tac = np.asarray(reference_tac, dtype=np.float64)
        self.frame_durations = frame_durations
        self.region_tacs: Dict[str, np.ndarray] = {}
        self.results: Dict[str, Dict[str, KineticFittingResult]] = {}

    def add_region_tac(self, region_name: str, tac: np.ndarray):
        self.region_tacs[region_name] = np.asarray(tac, dtype=np.float64)

    def analyze_single_region(self, region_name: str,
                              model_types: List[str] = ('SRTM', '2TCM'),
                              use_multistart: bool = True) -> Dict[str, KineticFittingResult]:
        if region_name not in self.region_tacs:
            raise ValueError(f"脑区 {region_name} 未注册TAC数据")

        tac = self.region_tacs[region_name]
        region_results = {}

        if 'SRTM' in model_types:
            try:
                model = SimplifiedReferenceTissueModel(
                    time_points=self.time_points,
                    target_tac=tac,
                    reference_tac=self.reference_tac,
                    frame_durations=self.frame_durations,
                )
                if use_multistart:
                    result = model.fit_with_multistart(n_starts=5)
                else:
                    result = model.fit()
                result.region_name = region_name
                region_results['SRTM'] = result
            except Exception as e:
                logger.error(f"脑区{region_name} SRTM拟合失败: {e}")

        if '2TCM' in model_types:
            try:
                model = TwoCompartmentModel(
                    time_points=self.time_points,
                    tac_target=tac,
                    reference_tac=self.reference_tac,
                    frame_durations=self.frame_durations,
                )
                if use_multistart:
                    result = model.fit_with_multistart(n_starts=5)
                else:
                    result = model.levenberg_marquardt_fit()
                result.region_name = region_name
                region_results['2TCM'] = result
            except Exception as e:
                logger.error(f"脑区{region_name} 2TCM拟合失败: {e}")

        self.results[region_name] = region_results
        return region_results

    def analyze_all_regions(self, model_types: List[str] = ('SRTM', '2TCM'),
                            use_multistart: bool = True) -> Dict[str, Dict[str, KineticFittingResult]]:
        for region_name in self.region_tacs:
            try:
                self.analyze_single_region(region_name, model_types, use_multistart)
                logger.info(f"完成脑区分析: {region_name}")
            except Exception as e:
                logger.warning(f"跳过脑区 {region_name}: {e}")
        return self.results

    def get_bpnd_table(self, model_type: str = 'SRTM') -> Dict[str, Any]:
        table_data = []
        for region_name, region_results in self.results.items():
            if model_type in region_results:
                res = region_results[model_type]
                info = self.BRAIN_REGIONS.get(region_name, {'label': region_name, 'location': '未知'})
                table_data.append({
                    'region': region_name,
                    'label': info['label'],
                    'location': info.get('location', ''),
                    'bpnd': res.bpnd,
                    'bpnd_stderr': res.bpnd_stderr,
                    'r_squared': res.r_squared,
                    'aicc': res.aicc,
                    'k2': res.k2,
                    'r1': res.r1 if hasattr(res, 'r1') else None,
                })
        table_data.sort(key=lambda x: x['bpnd'], reverse=True)
        return {
            'model_type': model_type,
            'n_regions': len(table_data),
            'data': table_data,
        }

    def get_comparison_table(self) -> Dict[str, Any]:
        rows = []
        for region_name in self.results:
            region_res = self.results[region_name]
            info = self.BRAIN_REGIONS.get(region_name, {'label': region_name})
            row = {'region': region_name, 'label': info['label']}
            model_names = list(region_res.keys())
            for mt in model_names:
                res = region_res[mt]
                row[f'{mt}_bpnd'] = res.bpnd
                row[f'{mt}_r2'] = res.r_squared
                row[f'{mt}_aicc'] = res.aicc
            if len(model_names) >= 2:
                aicc_values = {mt: region_res[mt].aicc for mt in model_names}
                best = min(aicc_values, key=aicc_values.get)
                row['recommended_model'] = best
                row['delta_aicc'] = abs(aicc_values[model_names[0]] - aicc_values[model_names[1]])
            rows.append(row)
        return {'data': rows, 'models': list(set(m for r in rows for m in self.results.get(r['region'], {}).keys()))}

    def generate_heatmap_data(self, model_type: str = 'SRTM',
                              param: str = 'bpnd') -> Dict[str, Any]:
        regions = []
        values = []
        labels = []
        colors = []
        for region_name, region_results in self.results.items():
            if model_type in region_results:
                res = region_results[model_type]
                val = getattr(res, param, None)
                if val is not None:
                    info = self.BRAIN_REGIONS.get(region_name, {'label': region_name, 'color': '#888'})
                    regions.append(region_name)
                    values.append(float(val))
                    labels.append(info['label'])
                    colors.append(info.get('color', '#888'))
        return {
            'model_type': model_type,
            'parameter': param,
            'regions': regions,
            'labels': labels,
            'values': values,
            'colors': colors,
            'min_value': min(values) if values else 0,
            'max_value': max(values) if values else 0,
            'mean_value': float(np.mean(values)) if values else 0,
        }

    def to_dict(self, model_types: List[str] = ('SRTM', '2TCM')) -> Dict[str, Any]:
        return {
            'time_points': self.time_points.tolist(),
            'reference_tac': self.reference_tac.tolist(),
            'regions': {
                name: {
                    'info': self.BRAIN_REGIONS.get(name, {'label': name}),
                    'tac': tac.tolist(),
                    'results': {
                        mt: res.to_dict() for mt, res in region_res.items()
                    }
                }
                for name, region_res in self.results.items()
                for name, tac in self.region_tacs.items()
                if name in self.results
            },
            'bpnd_table_srtm': self.get_bpnd_table('SRTM'),
            'bpnd_table_2tcm': self.get_bpnd_table('2TCM'),
            'comparison_table': self.get_comparison_table(),
        }


def fit_2tcm_model(time_points, striatum_tac, reference_tac,
                   frame_durations=None, use_multistart=True, **kwargs):
    model = TwoCompartmentModel(time_points, striatum_tac, reference_tac, frame_durations)
    if use_multistart:
        return model.fit_with_multistart(**kwargs)
    else:
        return model.levenberg_marquardt_fit(**kwargs)


def fit_srtm_model(time_points, target_tac, reference_tac,
                   frame_durations=None, use_multistart=True, **kwargs):
    model = SimplifiedReferenceTissueModel(time_points, target_tac, reference_tac, frame_durations)
    if use_multistart:
        return model.fit_with_multistart(**kwargs)
    else:
        return model.fit(**kwargs)


def compare_models(time_points, target_tac, reference_tac,
                   frame_durations=None, criterion='aicc',
                   use_multistart=True) -> Dict[str, Any]:
    comparison = ModelComparison()

    try:
        result_2tcm = fit_2tcm_model(time_points, target_tac, reference_tac,
                                     frame_durations, use_multistart)
        comparison.add_result('2TCM', result_2tcm)
    except Exception as e:
        logger.warning(f"2TCM拟合失败，跳过: {e}")

    try:
        result_srtm = fit_srtm_model(time_points, target_tac, reference_tac,
                                      frame_durations, use_multistart)
        comparison.add_result('SRTM', result_srtm)
    except Exception as e:
        logger.warning(f"SRTM拟合失败，跳过: {e}")

    return comparison.compare(criterion)


def compute_z_scores(params, reference_stats):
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
