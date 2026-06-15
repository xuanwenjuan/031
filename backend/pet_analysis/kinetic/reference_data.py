import logging
from typing import Dict, Optional, Any
from ..models import ReferencePopulation

logger = logging.getLogger(__name__)

REFERENCE_DATASETS = {
    'FDOPA': {
        'M': {
            'age_50_70': {
                'sample_size': 45,
                'bpnd': {'mean': 2.85, 'std': 0.52},
                'k1': {'mean': 0.102, 'std': 0.018},
                'k2': {'mean': 0.075, 'std': 0.012},
                'k3': {'mean': 0.045, 'std': 0.008},
                'k4': {'mean': 0.0068, 'std': 0.0015},
            },
            'age_40_50': {
                'sample_size': 32,
                'bpnd': {'mean': 3.20, 'std': 0.48},
                'k1': {'mean': 0.108, 'std': 0.015},
                'k2': {'mean': 0.078, 'std': 0.010},
                'k3': {'mean': 0.049, 'std': 0.007},
                'k4': {'mean': 0.0065, 'std': 0.0012},
            },
            'age_30_40': {
                'sample_size': 28,
                'bpnd': {'mean': 3.52, 'std': 0.45},
                'k1': {'mean': 0.112, 'std': 0.014},
                'k2': {'mean': 0.080, 'std': 0.009},
                'k3': {'mean': 0.052, 'std': 0.006},
                'k4': {'mean': 0.0063, 'std': 0.0010},
            },
        },
        'F': {
            'age_50_70': {
                'sample_size': 40,
                'bpnd': {'mean': 2.92, 'std': 0.48},
                'k1': {'mean': 0.098, 'std': 0.016},
                'k2': {'mean': 0.073, 'std': 0.011},
                'k3': {'mean': 0.046, 'std': 0.007},
                'k4': {'mean': 0.0066, 'std': 0.0013},
            },
            'age_40_50': {
                'sample_size': 29,
                'bpnd': {'mean': 3.28, 'std': 0.45},
                'k1': {'mean': 0.104, 'std': 0.013},
                'k2': {'mean': 0.076, 'std': 0.009},
                'k3': {'mean': 0.050, 'std': 0.006},
                'k4': {'mean': 0.0063, 'std': 0.0011},
            },
            'age_30_40': {
                'sample_size': 26,
                'bpnd': {'mean': 3.60, 'std': 0.42},
                'k1': {'mean': 0.108, 'std': 0.012},
                'k2': {'mean': 0.078, 'std': 0.008},
                'k3': {'mean': 0.053, 'std': 0.005},
                'k4': {'mean': 0.0061, 'std': 0.0009},
            },
        },
    },
    'CFT': {
        'M': {
            'age_50_70': {
                'sample_size': 38,
                'bpnd': {'mean': 3.20, 'std': 0.65},
                'k1': {'mean': 0.088, 'std': 0.016},
                'k2': {'mean': 0.062, 'std': 0.010},
                'k3': {'mean': 0.038, 'std': 0.008},
                'k4': {'mean': 0.0052, 'std': 0.0012},
            },
        },
        'F': {
            'age_50_70': {
                'sample_size': 35,
                'bpnd': {'mean': 3.32, 'std': 0.60},
                'k1': {'mean': 0.085, 'std': 0.014},
                'k2': {'mean': 0.060, 'std': 0.009},
                'k3': {'mean': 0.039, 'std': 0.007},
                'k4': {'mean': 0.0050, 'std': 0.0010},
            },
        },
    },
}


def _get_age_group_key(age: Optional[int]) -> str:
    if age is None:
        return 'age_50_70'
    if age < 40:
        return 'age_30_40'
    elif age < 50:
        return 'age_40_50'
    elif age <= 70:
        return 'age_50_70'
    else:
        return 'age_50_70'


def _get_gender_key(gender: Optional[str]) -> str:
    if gender == 'M':
        return 'M'
    elif gender == 'F':
        return 'F'
    return 'M'


def get_reference_statistics(tracer_type: str,
                             age: Optional[int] = None,
                             gender: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    tracer = tracer_type.upper() if tracer_type else 'FDOPA'
    if tracer not in REFERENCE_DATASETS:
        tracer = 'FDOPA'

    gender_key = _get_gender_key(gender)
    age_key = _get_age_group_key(age)

    tracer_data = REFERENCE_DATASETS.get(tracer, {})

    if gender_key in tracer_data and age_key in tracer_data[gender_key]:
        stats = tracer_data[gender_key][age_key]
        logger.info(f"使用参考数据: {tracer}-{gender_key}-{age_key} "
                    f"(样本量={stats.get('sample_size', 'N/A')})")
        return {k: v for k, v in stats.items() if k != 'sample_size'}

    if 'M' in tracer_data:
        for gender_val in tracer_data:
            if age_key in tracer_data[gender_val]:
                logger.info(f"回退到参考数据: {tracer}-{gender_val}-{age_key}")
                return {k: v for k, v in tracer_data[gender_val][age_key].items()
                        if k != 'sample_size'}
        first_gender = list(tracer_data.keys())[0]
        first_age = list(tracer_data[first_gender].keys())[0]
        logger.warning(f"使用默认参考数据: {tracer}-{first_gender}-{first_age}")
        return {k: v for k, v in tracer_data[first_gender][first_age].items()
                if k != 'sample_size'}

    logger.warning("使用内置FDOPA默认参考数据")
    return {
        'bpnd': {'mean': 2.85, 'std': 0.52},
        'k1': {'mean': 0.102, 'std': 0.018},
        'k2': {'mean': 0.075, 'std': 0.012},
        'k3': {'mean': 0.045, 'std': 0.008},
        'k4': {'mean': 0.0068, 'std': 0.0015},
    }


def initialize_reference_database():
    count = ReferencePopulation.objects.count()
    if count > 0:
        logger.info(f"参考数据库已存在 {count} 条记录，跳过初始化")
        return

    created = 0
    for tracer, genders in REFERENCE_DATASETS.items():
        for gender, ages in genders.items():
            for age_key, data in ages.items():
                age_parts = age_key.replace('age_', '').split('_')
                age_min = int(age_parts[0]) if len(age_parts) > 0 else 30
                age_max = int(age_parts[1]) if len(age_parts) > 1 else 70
                gender_display = 'M' if gender == 'M' else 'F' if gender == 'F' else 'B'

                try:
                    ReferencePopulation.objects.create(
                        tracer_type=tracer,
                        gender=gender_display,
                        age_min=age_min,
                        age_max=age_max,
                        sample_size=data.get('sample_size', 30),
                        bpnd_mean=data['bpnd']['mean'],
                        bpnd_std=data['bpnd']['std'],
                        k1_mean=data['k1']['mean'],
                        k1_std=data['k1']['std'],
                        k2_mean=data['k2']['mean'],
                        k2_std=data['k2']['std'],
                        k3_mean=data['k3']['mean'],
                        k3_std=data['k3']['std'],
                        k4_mean=data['k4']['mean'],
                        k4_std=data['k4']['std'],
                        description=f"参考人群数据: {tracer}示踪剂, "
                                    f"{gender_display}性, {age_min}-{age_max}岁",
                    )
                    created += 1
                except Exception as e:
                    logger.warning(f"创建参考数据失败 {tracer}-{gender}-{age_key}: {e}")

    logger.info(f"初始化参考数据库完成，创建 {created} 条记录")


def get_zscore_interpretation(z_score: Optional[float]) -> str:
    if z_score is None:
        return "数据不足"
    if z_score > -1.0:
        return "在正常范围内"
    elif z_score > -2.0:
        return "轻度降低，需进一步观察"
    elif z_score > -2.5:
        return "中度降低，提示多巴胺功能受损"
    else:
        return "显著降低，高度提示帕金森病可能"
