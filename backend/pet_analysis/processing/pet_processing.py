import os
import logging
import numpy as np
import nibabel as nib
from typing import Tuple, Optional, Dict, Any, Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)

LARGE_IMAGE_THRESHOLD = 128 * 128 * 64 * 20
PROGRESS_STAGES = {
    'loading': 0.1,
    'mask_creation': 0.2,
    'tac_extraction': 0.6,
    'post_processing': 0.1,
}


@dataclass
class TACData:
    time_points: np.ndarray
    striatum_tac: np.ndarray
    reference_tac: np.ndarray
    frame_durations: np.ndarray
    voxel_count_striatum: int
    voxel_count_reference: int
    image_shape: Tuple[int, ...]
    affine: np.ndarray
    region_tacs: Optional[Dict[str, np.ndarray]] = None
    region_voxel_counts: Optional[Dict[str, int]] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            'time_points': self.time_points.tolist(),
            'striatum_tac': self.striatum_tac.tolist(),
            'reference_tac': self.reference_tac.tolist(),
            'frame_durations': self.frame_durations.tolist(),
            'voxel_count_striatum': int(self.voxel_count_striatum),
            'voxel_count_reference': int(self.voxel_count_reference),
            'image_shape': list(self.image_shape),
        }
        if self.region_tacs:
            result['region_tacs'] = {k: v.tolist() for k, v in self.region_tacs.items()}
        if self.region_voxel_counts:
            result['region_voxel_counts'] = self.region_voxel_counts
        return result


class PETProcessor:
    STRIATUM_RADIUS_RATIO = 0.08
    REFERENCE_RADIUS_RATIO = 0.06

    BRAIN_REGIONS = {
        'striatum': {'label': '纹状体 (全)', 'type': 'striatum'},
        'caudate_left': {'label': '左侧尾状核', 'type': 'caudate', 'side': 'left'},
        'caudate_right': {'label': '右侧尾状核', 'type': 'caudate', 'side': 'right'},
        'putamen_left': {'label': '左侧壳核', 'type': 'putamen', 'side': 'left'},
        'putamen_right': {'label': '右侧壳核', 'type': 'putamen', 'side': 'right'},
        'nucleus_accumbens': {'label': '伏隔核', 'type': 'nacc'},
        'thalamus': {'label': '丘脑', 'type': 'thalamus'},
        'frontal_cortex': {'label': '前额叶皮层', 'type': 'cortex', 'location': 'frontal'},
        'parietal_cortex': {'label': '顶叶皮层', 'type': 'cortex', 'location': 'parietal'},
        'temporal_cortex': {'label': '颞叶皮层', 'type': 'cortex', 'location': 'temporal'},
        'occipital_cortex': {'label': '枕叶皮层', 'type': 'cortex', 'location': 'occipital'},
        'cerebellum': {'label': '小脑 (参考)', 'type': 'cerebellum'},
    }

    def __init__(self, progress_callback: Optional[Callable[[float, str], None]] = None):
        self._nifti_img = None
        self._data_4d = None
        self._dataobj = None
        self._affine = None
        self._header = None
        self._is_large_image = False
        self._shape_3d = None
        self._num_frames = None
        self._progress_callback = progress_callback
        self._progress = 0.0

    def _report_progress(self, progress: float, message: str = ''):
        """报告进度，progress范围0-1，保证单调递增（只增不减）"""
        new_progress = max(0.0, min(1.0, progress))
        if new_progress >= self._progress - 1e-12:
            self._progress = new_progress
        if self._progress_callback:
            try:
                self._progress_callback(self._progress, message)
            except Exception as e:
                logger.debug(f"进度回调失败: {e}")

    def _is_large(self, shape_3d, num_frames) -> bool:
        """判断是否为大图像，需要使用内存映射"""
        total_voxels = shape_3d[0] * shape_3d[1] * shape_3d[2] * num_frames
        return total_voxels > LARGE_IMAGE_THRESHOLD

    def load_nifti(self, file_path: str, use_memmap: Optional[bool] = None) -> None:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"NIfTI文件不存在: {file_path}")
        logger.info(f"加载NIfTI文件: {file_path}")

        self._report_progress(0.0, '开始加载NIfTI文件')
        self._nifti_img = nib.load(file_path, mmap=use_memmap if use_memmap is not None else True)
        self._affine = self._nifti_img.affine
        self._header = self._nifti_img.header

        ndim = self._nifti_img.ndim
        if ndim == 3:
            self._shape_3d = self._nifti_img.shape
            self._num_frames = 1
        elif ndim == 4:
            self._shape_3d = self._nifti_img.shape[:3]
            self._num_frames = self._nifti_img.shape[3]
        else:
            raise ValueError(f"不支持的数据维度: {ndim}D")

        self._is_large_image = self._is_large(self._shape_3d, self._num_frames)

        total_voxels = np.prod(self._shape_3d) * self._num_frames
        est_mem_mb = total_voxels * 8 / (1024 * 1024)

        if self._is_large_image:
            logger.info(f"大图像检测: 形状={self._shape_3d}, 帧数={self._num_frames}, "
                        f"估计内存={est_mem_mb:.1f}MB，使用内存映射模式")
            self._dataobj = self._nifti_img.dataobj
        else:
            logger.info(f"数据维度: {self._shape_3d}, 帧数={self._num_frames}, dtype={self._header.get_data_dtype()}, "
                        f"估计内存={est_mem_mb:.1f}MB")
            self._data_4d = np.asarray(self._nifti_img.get_fdata(), dtype=np.float64)

        self._report_progress(PROGRESS_STAGES['loading'], 'NIfTI文件加载完成')

    def load_nifti_from_bytes(self, data_bytes: bytes) -> None:
        from io import BytesIO
        file_map = nib.FileHolder(fileobj=BytesIO(data_bytes))
        self._nifti_img = nib.Nifti1Image.from_file_map({'image': file_map})

        ndim = self._nifti_img.ndim
        if ndim == 3:
            self._shape_3d = self._nifti_img.shape
            self._num_frames = 1
        else:
            self._shape_3d = self._nifti_img.shape[:3]
            self._num_frames = self._nifti_img.shape[3]

        self._affine = self._nifti_img.affine
        self._header = self._nifti_img.header
        self._data_4d = np.asarray(self._nifti_img.get_fdata(), dtype=np.float64)
        self._is_large_image = False

        logger.info(f"从字节加载数据维度: {self._shape_3d}, 帧数={self._num_frames}")
        self._report_progress(PROGRESS_STAGES['loading'], 'NIfTI数据加载完成')

    def _validate_data(self) -> None:
        if self._data_4d is None and self._dataobj is None:
            raise ValueError("数据未加载，请先调用load_nifti()")
        if self._shape_3d is None:
            raise ValueError("数据形状未知")

    def _get_num_frames(self) -> int:
        self._validate_data()
        return self._num_frames or 1

    def _get_3d_shape(self) -> Tuple[int, int, int]:
        self._validate_data()
        return self._shape_3d

    def _get_frame_data(self, frame_idx: int) -> np.ndarray:
        """
        获取指定帧的数据
        对于大图像，使用内存映射按需读取
        对于小图像，直接从内存中取
        """
        if self._data_4d is not None:
            if self._data_4d.ndim == 4:
                return self._data_4d[..., frame_idx]
            else:
                return self._data_4d
        else:
            if self._num_frames == 1:
                return np.asarray(self._dataobj[...], dtype=np.float64)
            else:
                return np.asarray(self._dataobj[..., frame_idx], dtype=np.float64)

    def _extract_frame_times(self, num_frames: int) -> Tuple[np.ndarray, np.ndarray]:
        frame_durations = None
        time_points = None

        try:
            if self._header is not None:
                if hasattr(self._header, 'get_frame_duration'):
                    durations = []
                    for i in range(num_frames):
                        try:
                            d = self._header.get_frame_duration(i)
                            durations.append(float(d))
                        except Exception:
                            break
                    if len(durations) == num_frames:
                        frame_durations = np.array(durations, dtype=np.float64)

                if frame_durations is None and 'descrip' in self._header:
                    descrip = str(self._header['descrip'])
                    if 'frame_duration' in descrip.lower():
                        pass
        except Exception as e:
            logger.warning(f"从header读取frame信息失败: {e}")

        if frame_durations is None:
            default_durations = [30, 30, 30, 30, 60, 60, 60, 120, 120, 120,
                                 240, 240, 240, 300, 300, 300]
            if num_frames <= len(default_durations):
                frame_durations = np.array(default_durations[:num_frames], dtype=np.float64)
            else:
                frame_durations = np.full(num_frames, 60.0, dtype=np.float64)

        mid_frames = np.cumsum(frame_durations) - frame_durations / 2.0
        start_frames = np.concatenate([[0.0], np.cumsum(frame_durations[:-1])])
        time_points = start_frames / 60.0

        return time_points, frame_durations

    def _create_striatum_mask(self, shape_3d: Tuple[int, int, int]) -> np.ndarray:
        mask = np.zeros(shape_3d, dtype=np.uint8)
        X, Y, Z = shape_3d
        cx, cy, cz = X // 2, int(Y * 0.55), Z // 2
        r = max(2, int(min(X, Y, Z) * self.STRIATUM_RADIUS_RATIO))

        for dx, offset in [(-int(X * 0.18), 1), (int(X * 0.18), 2)]:
            x0, x1 = max(0, cx + dx - r), min(X, cx + dx + r + 1)
            y0, y1 = max(0, cy - r), min(Y, cy + r + 1)
            z0, z1 = max(0, cz - r), min(Z, cz + r + 1)
            for x in range(x0, x1):
                for y in range(y0, y1):
                    for z in range(z0, z1):
                        dist = np.sqrt((x - (cx + dx)) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
                        if dist <= r:
                            mask[x, y, z] = offset
        return mask

    def _create_reference_mask(self, shape_3d: Tuple[int, int, int]) -> np.ndarray:
        mask = np.zeros(shape_3d, dtype=np.uint8)
        X, Y, Z = shape_3d
        cx, cy, cz = X // 2, int(Y * 0.72), Z // 2
        r = max(2, int(min(X, Y, Z) * self.REFERENCE_RADIUS_RATIO))

        x0, x1 = max(0, cx - r), min(X, cx + r + 1)
        y0, y1 = max(0, cy - r), min(Y, cy + r + 1)
        z0, z1 = max(0, cz - r), min(Z, cz + r + 1)

        for x in range(x0, x1):
            for y in range(y0, y1):
                for z in range(z0, z1):
                    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
                    if dist <= r:
                        mask[x, y, z] = 1
        return mask

    def _create_region_masks(self, shape_3d: Tuple[int, int, int]) -> Dict[str, np.ndarray]:
        masks = {}
        X, Y, Z = shape_3d
        cx, cy, cz = X // 2, Y // 2, Z // 2
        r_striatum = max(2, int(min(X, Y, Z) * self.STRIATUM_RADIUS_RATIO))
        r_cerebellum = max(2, int(min(X, Y, Z) * self.REFERENCE_RADIUS_RATIO))

        striatum_mask = np.zeros(shape_3d, dtype=np.uint8)
        for dx, offset in [(-int(X * 0.18), 1), (int(X * 0.18), 2)]:
            x0, x1 = max(0, cx + dx - r_striatum), min(X, cx + dx + r_striatum + 1)
            y0, y1 = max(0, cy - r_striatum), min(Y, cy + r_striatum + 1)
            z0, z1 = max(0, cz - r_striatum), min(Z, cz + r_striatum + 1)
            for x in range(x0, x1):
                for y in range(y0, y1):
                    for z in range(z0, z1):
                        dist = np.sqrt((x - (cx + dx)) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
                        if dist <= r_striatum:
                            striatum_mask[x, y, z] = offset
        masks['striatum'] = (striatum_mask > 0).astype(np.uint8)

        caudate_r = int(r_striatum * 0.6)
        putamen_r = int(r_striatum * 0.7)
        nacc_r = int(r_striatum * 0.35)

        for side, dx in [('left', -int(X * 0.18)), ('right', int(X * 0.18))]:
            c_caudate = (cx + dx, int(cy * 0.95), cz)
            c_putamen = (cx + dx, int(cy * 1.05), int(cz * 0.95))
            c_nacc = (cx + dx, int(cy * 0.85), int(cz * 0.9))

            caudate_mask = np.zeros(shape_3d, dtype=np.uint8)
            r = caudate_r
            for x in range(max(0, c_caudate[0] - r), min(X, c_caudate[0] + r + 1)):
                for y in range(max(0, c_caudate[1] - r), min(Y, c_caudate[1] + r + 1)):
                    for z in range(max(0, c_caudate[2] - r), min(Z, c_caudate[2] + r + 1)):
                        dist = np.sqrt((x - c_caudate[0]) ** 2 + (y - c_caudate[1]) ** 2 + (z - c_caudate[2]) ** 2)
                        if dist <= r:
                            caudate_mask[x, y, z] = 1
            masks[f'caudate_{side}'] = caudate_mask

            putamen_mask = np.zeros(shape_3d, dtype=np.uint8)
            r = putamen_r
            for x in range(max(0, c_putamen[0] - r), min(X, c_putamen[0] + r + 1)):
                for y in range(max(0, c_putamen[1] - r), min(Y, c_putamen[1] + r + 1)):
                    for z in range(max(0, c_putamen[2] - r), min(Z, c_putamen[2] + r + 1)):
                        dist = np.sqrt((x - c_putamen[0]) ** 2 + (y - c_putamen[1]) ** 2 + (z - c_putamen[2]) ** 2)
                        if dist <= r:
                            putamen_mask[x, y, z] = 1
            masks[f'putamen_{side}'] = putamen_mask

        nacc_mask = np.zeros(shape_3d, dtype=np.uint8)
        c_nacc = (cx, int(cy * 0.85), int(cz * 0.9))
        r = nacc_r
        for x in range(max(0, c_nacc[0] - r), min(X, c_nacc[0] + r + 1)):
            for y in range(max(0, c_nacc[1] - r), min(Y, c_nacc[1] + r + 1)):
                for z in range(max(0, c_nacc[2] - r), min(Z, c_nacc[2] + r + 1)):
                    dist = np.sqrt((x - c_nacc[0]) ** 2 + (y - c_nacc[1]) ** 2 + (z - c_nacc[2]) ** 2)
                    if dist <= r:
                        nacc_mask[x, y, z] = 1
        masks['nucleus_accumbens'] = nacc_mask

        thalamus_mask = np.zeros(shape_3d, dtype=np.uint8)
        c_thalamus = (cx, int(cy * 0.95), int(cz * 1.05))
        r_thalamus = int(r_striatum * 0.65)
        for x in range(max(0, c_thalamus[0] - r_thalamus), min(X, c_thalamus[0] + r_thalamus + 1)):
            for y in range(max(0, c_thalamus[1] - r_thalamus), min(Y, c_thalamus[1] + r_thalamus + 1)):
                for z in range(max(0, c_thalamus[2] - r_thalamus), min(Z, c_thalamus[2] + r_thalamus + 1)):
                    dist = np.sqrt((x - c_thalamus[0]) ** 2 + (y - c_thalamus[1]) ** 2 + (z - c_thalamus[2]) ** 2)
                    if dist <= r_thalamus:
                        thalamus_mask[x, y, z] = 1
        masks['thalamus'] = thalamus_mask

        cortex_mask = np.zeros(shape_3d, dtype=np.uint8)
        for x in range(X):
            for y in range(Y):
                for z in range(Z):
                    r_norm = np.sqrt(
                        ((x - cx) / (X * 0.45)) ** 2 +
                        ((y - cy) / (Y * 0.40)) ** 2 +
                        ((z - cz) / (Z * 0.45)) ** 2
                    )
                    if 0.65 <= r_norm <= 1.0:
                        cortex_mask[x, y, z] = 1

        frontal_mask = np.zeros(shape_3d, dtype=np.uint8)
        parietal_mask = np.zeros(shape_3d, dtype=np.uint8)
        temporal_mask = np.zeros(shape_3d, dtype=np.uint8)
        occipital_mask = np.zeros(shape_3d, dtype=np.uint8)

        for x in range(X):
            for y in range(Y):
                for z in range(Z):
                    if cortex_mask[x, y, z]:
                        y_ratio = y / Y
                        z_ratio = z / Z
                        if y_ratio < 0.35:
                            frontal_mask[x, y, z] = 1
                        elif y_ratio < 0.6:
                            parietal_mask[x, y, z] = 1
                        elif y_ratio < 0.8:
                            temporal_mask[x, y, z] = 1
                        else:
                            occipital_mask[x, y, z] = 1

        masks['frontal_cortex'] = frontal_mask
        masks['parietal_cortex'] = parietal_mask
        masks['temporal_cortex'] = temporal_mask
        masks['occipital_cortex'] = occipital_mask

        cerebellum_mask = np.zeros(shape_3d, dtype=np.uint8)
        c_cerebellum = (cx, int(Y * 0.72), cz)
        for x in range(max(0, c_cerebellum[0] - r_cerebellum), min(X, c_cerebellum[0] + r_cerebellum + 1)):
            for y in range(max(0, c_cerebellum[1] - r_cerebellum), min(Y, c_cerebellum[1] + r_cerebellum + 1)):
                for z in range(max(0, c_cerebellum[2] - r_cerebellum), min(Z, c_cerebellum[2] + r_cerebellum + 1)):
                    dist = np.sqrt((x - c_cerebellum[0]) ** 2 + (y - c_cerebellum[1]) ** 2 + (z - c_cerebellum[2]) ** 2)
                    if dist <= r_cerebellum:
                        cerebellum_mask[x, y, z] = 1
        masks['cerebellum'] = cerebellum_mask

        return masks

    def _compute_mask_mean(self, mask: np.ndarray, region_label: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """
        计算掩码区域的平均TAC曲线
        对于大图像，使用分帧计算避免一次性加载全部数据到内存
        """
        if region_label is not None:
            region_mask = (mask == region_label)
        else:
            region_mask = mask > 0

        num_frames = self._get_num_frames()
        n_voxels = int(np.sum(region_mask))

        if n_voxels == 0:
            logger.warning("区域无体素，返回全零曲线")
            return np.zeros(num_frames, dtype=np.float64), 0

        if self._data_4d is not None:
            if self._data_4d.ndim == 4:
                data_masked = self._data_4d[region_mask, :]
                tac = np.mean(data_masked, axis=0).astype(np.float64)
            else:
                tac = np.array([float(np.mean(self._data_4d[region_mask]))], dtype=np.float64)
        else:
            tac = np.zeros(num_frames, dtype=np.float64)
            for f in range(num_frames):
                frame_data = self._get_frame_data(f)
                tac[f] = float(np.mean(frame_data[region_mask]))
                if f % 10 == 0 and self._is_large_image:
                    pass

        if np.any(np.isnan(tac)) or np.any(np.isinf(tac)):
            tac = np.nan_to_num(tac, nan=0.0, posinf=0.0, neginf=0.0)

        return tac, n_voxels

    def _compute_multi_mask_means(self, masks: Dict[str, np.ndarray]) -> Dict[str, Tuple[np.ndarray, int]]:
        """
        批量计算多个掩码的平均TAC
        对于大图像，分帧计算所有掩码，减少磁盘IO次数
        """
        num_frames = self._get_num_frames()
        results = {}
        voxel_counts = {}

        for name, mask in masks.items():
            n_voxels = int(np.sum(mask > 0))
            voxel_counts[name] = n_voxels
            results[name] = np.zeros(num_frames, dtype=np.float64)

        if self._data_4d is not None:
            for name, mask in masks.items():
                if voxel_counts[name] == 0:
                    continue
                if self._data_4d.ndim == 4:
                    results[name] = np.mean(self._data_4d[mask > 0, :], axis=0).astype(np.float64)
                else:
                    results[name] = np.array([float(np.mean(self._data_4d[mask > 0]))], dtype=np.float64)
        else:
            total_frames = num_frames
            for f in range(num_frames):
                frame_data = self._get_frame_data(f)
                for name, mask in masks.items():
                    if voxel_counts[name] == 0:
                        continue
                    results[name][f] = float(np.mean(frame_data[mask > 0]))

                if f % 5 == 0 and self._is_large_image:
                    progress = PROGRESS_STAGES['loading'] + PROGRESS_STAGES['mask_creation'] + \
                               (f / max(total_frames, 1)) * PROGRESS_STAGES['tac_extraction']
                    self._report_progress(progress, f'提取TAC曲线 ({f + 1}/{total_frames}帧)')

        for name in results:
            tac = results[name]
            if np.any(np.isnan(tac)) or np.any(np.isinf(tac)):
                results[name] = np.nan_to_num(tac, nan=0.0, posinf=0.0, neginf=0.0)

        return {name: (results[name], voxel_counts[name]) for name in masks}

    def extract_multi_region_tacs(self) -> Dict[str, np.ndarray]:
        self._validate_data()
        shape_3d = self._get_3d_shape()

        mask_start = PROGRESS_STAGES['loading']
        self._report_progress(mask_start, '生成脑区掩码')
        region_masks = self._create_region_masks(shape_3d)
        self._report_progress(mask_start + PROGRESS_STAGES['mask_creation'], '脑区掩码生成完成')

        region_data = self._compute_multi_mask_means(region_masks)
        region_tacs = {name: data[0] for name, data in region_data.items()}

        return region_tacs

    def extract_tacs(self, multi_region: bool = False) -> TACData:
        self._validate_data()

        num_frames = self._get_num_frames()
        shape_3d = self._get_3d_shape()

        logger.info(f"提取TAC曲线: {num_frames}帧, 图像尺寸={shape_3d}, "
                    f"大图像模式={'是' if self._is_large_image else '否'}")

        mask_start = PROGRESS_STAGES['loading']
        self._report_progress(mask_start, '生成区域掩码')

        striatum_mask = self._create_striatum_mask(shape_3d)
        reference_mask = self._create_reference_mask(shape_3d)

        self._report_progress(mask_start + PROGRESS_STAGES['mask_creation'], '掩码生成完成')

        left_striatum_tac, n_left = self._compute_mask_mean(striatum_mask, 1)
        right_striatum_tac, n_right = self._compute_mask_mean(striatum_mask, 2)
        reference_tac, n_ref = self._compute_mask_mean(reference_mask, 1)

        n_striatum_total = n_left + n_right
        if n_striatum_total > 0:
            striatum_tac = (left_striatum_tac * n_left + right_striatum_tac * n_right) / n_striatum_total
        else:
            striatum_tac = (left_striatum_tac + right_striatum_tac) / 2.0
            n_striatum_total = 1
            logger.warning("纹状体无体素，使用左右均值作为替代")

        if n_ref == 0:
            logger.warning("参考区域无体素，使用全局均值作为替代")
            global_mask = np.ones(shape_3d, dtype=np.uint8)
            reference_tac, n_ref = self._compute_mask_mean(global_mask)

        time_points, frame_durations = self._extract_frame_times(num_frames)

        if num_frames == 1:
            time_points = np.array([0.5], dtype=np.float64)
            frame_durations = np.array([60.0], dtype=np.float64)

        if len(time_points) < num_frames:
            time_points = np.pad(time_points, (0, num_frames - len(time_points)),
                                 mode='edge')
            time_points[-1] = time_points[-2] + 1.0 if len(time_points) > 1 else 1.0

        region_tacs = None
        region_voxel_counts = None
        if multi_region:
            region_data = self._compute_multi_mask_means(self._create_region_masks(shape_3d))
            region_tacs = {name: data[0] for name, data in region_data.items()}
            region_voxel_counts = {name: data[1] for name, data in region_data.items()}
            if 'cerebellum' in region_tacs:
                reference_tac = region_tacs['cerebellum']
                n_ref = region_voxel_counts['cerebellum']

        total_progress = PROGRESS_STAGES['loading'] + PROGRESS_STAGES['mask_creation'] + \
                         PROGRESS_STAGES['tac_extraction'] + PROGRESS_STAGES['post_processing']
        self._report_progress(total_progress, 'TAC提取完成')

        return TACData(
            time_points=time_points,
            striatum_tac=striatum_tac,
            reference_tac=reference_tac,
            frame_durations=frame_durations,
            voxel_count_striatum=n_striatum_total,
            voxel_count_reference=n_ref,
            image_shape=shape_3d,
            affine=self._affine if self._affine is not None else np.eye(4),
            region_tacs=region_tacs,
            region_voxel_counts=region_voxel_counts,
        )

    @staticmethod
    def generate_synthetic_pet(save_path: Optional[str] = None,
                               num_frames: int = 16,
                               shape: Tuple[int, int, int] = (32, 32, 32),
                               noise_level: float = 0.05,
                               seed: int = 42) -> Tuple[str, TACData]:
        np.random.seed(seed)
        processor = PETProcessor()

        time_points = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 4.5, 6.0,
                                8.0, 10.0, 13.0, 17.0, 21.0, 27.5, 37.5, 47.5],
                               dtype=np.float64)
        time_points = time_points[:num_frames] if num_frames <= len(time_points) else \
            np.linspace(0, num_frames * 1.5, num_frames)

        frame_durations = np.array([30, 30, 30, 30, 60, 60, 60, 120, 120, 120,
                                    240, 240, 240, 300, 300, 300], dtype=np.float64)
        frame_durations = frame_durations[:num_frames]

        true_K1, true_k2, true_k3, true_k4 = 0.12, 0.08, 0.04, 0.006
        true_Vb = 0.05

        def plasma_input(t):
            return 8.0 * t * np.exp(-t / 3.0) + 1.5 * (1.0 - np.exp(-t / 15.0)) * np.exp(-t / 80.0)

        def simulate_2tcm(t, Cp, K1, k2, k3, k4, Vb):
            dt = np.diff(np.concatenate([[0], t]))
            Cp_int = np.cumsum(Cp * dt)
            Cp_int2 = np.zeros_like(t)
            for i in range(len(t)):
                Cp_int2[i] = np.trapz(Cp[:i + 1] * np.exp(-(k3 + k4) * (t[i] - t[:i + 1])),
                                      t[:i + 1]) if i > 0 else 0
            C1 = K1 * np.exp(-k2 * t) * np.convolve(Cp, np.exp(k2 * t), mode='full')[:len(t)] * dt[0]
            C2 = (K1 * k3 / (k3 + k4 - k2)) * (
                    np.exp(-k2 * t) * np.convolve(Cp, np.exp(k2 * t), mode='full')[:len(t)] -
                    np.exp(-(k3 + k4) * t) * np.convolve(Cp, np.exp((k3 + k4) * t), mode='full')[:len(t)]
            ) * dt[0]
            Ct = (1 - Vb) * (C1 + C2) + Vb * Cp
            return Ct

        Cp = plasma_input(time_points)
        striatum_true = simulate_2tcm(time_points, Cp, true_K1, true_k2, true_k3, true_k4, true_Vb)
        reference_true = simulate_2tcm(time_points, Cp, true_K1 * 0.9, true_k2 * 1.1, 0.001, 0.0001, true_Vb)

        striatum_tac = striatum_true * (1 + np.random.normal(0, noise_level, num_frames))
        reference_tac = reference_true * (1 + np.random.normal(0, noise_level, num_frames))
        striatum_tac = np.maximum(striatum_tac, 0.01)
        reference_tac = np.maximum(reference_tac, 0.01)

        data_4d = np.zeros(shape + (num_frames,), dtype=np.float32)
        X, Y, Z = shape

        mask_cortex = np.zeros(shape, dtype=bool)
        cx, cy, cz = X // 2, Y // 2, Z // 2
        for x in range(X):
            for y in range(Y):
                for z in range(Z):
                    r = np.sqrt(((x - cx) / (X * 0.45)) ** 2 +
                                ((y - cy) / (Y * 0.40)) ** 2 +
                                ((z - cz) / (Z * 0.45)) ** 2)
                    if r <= 1.0:
                        mask_cortex[x, y, z] = True

        for f in range(num_frames):
            frame = np.zeros(shape, dtype=np.float32)
            frame[mask_cortex] = reference_tac[f] * (0.8 + 0.4 * np.random.rand(mask_cortex.sum()))

            for dx, sign in [(-int(X * 0.18), 1.0), (int(X * 0.18), 0.95)]:
                r_st = max(2, int(min(X, Y, Z) * 0.08))
                for x in range(max(0, cx + dx - r_st), min(X, cx + dx + r_st + 1)):
                    for y in range(max(0, cy - r_st), min(Y, cy + r_st + 1)):
                        for z in range(max(0, cz - r_st), min(Z, cz + r_st + 1)):
                            dist = np.sqrt((x - (cx + dx)) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
                            if dist <= r_st:
                                decay = np.exp(-dist / (r_st * 0.6))
                                frame[x, y, z] = striatum_tac[f] * sign * decay

            data_4d[..., f] = frame

        affine = np.array([
            [2.0, 0, 0, -X],
            [0, 2.0, 0, -Y],
            [0, 0, 2.0, -Z],
            [0, 0, 0, 1]
        ], dtype=np.float64)

        img = nib.Nifti1Image(data_4d, affine)

        if save_path is None:
            save_dir = os.path.join(os.path.dirname(__file__), '..', 'media', 'test')
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f'synthetic_pet_{seed}_{num_frames}frames.nii.gz')

        nib.save(img, save_path)
        logger.info(f"合成PET数据已保存: {save_path}")

        tac_data = TACData(
            time_points=time_points,
            striatum_tac=striatum_tac,
            reference_tac=reference_tac,
            frame_durations=frame_durations,
            voxel_count_striatum=2 * int((4 / 3) * np.pi * (max(2, int(min(X, Y, Z) * 0.08))) ** 3 * 0.6),
            voxel_count_reference=int(mask_cortex.sum() * 0.03),
            image_shape=shape,
            affine=affine,
        )

        return save_path, tac_data


def process_pet_file(file_path: str, multi_region: bool = False,
                     progress_callback: Optional[Callable[[float, str], None]] = None) -> TACData:
    processor = PETProcessor(progress_callback=progress_callback)
    processor.load_nifti(file_path)
    return processor.extract_tacs(multi_region=multi_region)
