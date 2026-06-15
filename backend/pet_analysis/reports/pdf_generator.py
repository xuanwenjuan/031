import os
import io
import logging
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from typing import Dict, Any, Optional, Tuple
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm, cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, KeepTogether,
)
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

logger = logging.getLogger(__name__)

TITLE_COLOR = HexColor('#1a365d')
HEADER_COLOR = HexColor('#2b6cb0')
ACCENT_COLOR = HexColor('#e53e3e')
BORDER_COLOR = HexColor('#cbd5e0')
BG_COLOR_STRIPE = HexColor('#f7fafc')


def _setup_chinese_fonts():
    font_names = {
        'SimHei': ['simhei.ttf', 'SimHei.ttf'],
        'MicrosoftYaHei': ['msyh.ttc', 'MSYH.ttc', 'MicrosoftYaHei.ttc'],
        'NotoSansCJK': ['NotoSansCJK-Regular.ttc'],
        'WenQuanYi': ['wqy-zenhei.ttc'],
    }
    font_search_paths = [
        'C:/Windows/Fonts',
        '/usr/share/fonts',
        '/usr/share/fonts/truetype',
        '/Library/Fonts',
        os.path.join(os.path.dirname(__file__), '..', 'assets', 'fonts'),
    ]
    loaded = False
    for font_name, candidates in font_names.items():
        for search_path in font_search_paths:
            for candidate in candidates:
                font_path = os.path.join(search_path, candidate)
                if os.path.exists(font_path):
                    try:
                        if candidate.endswith('.ttc'):
                            pdfmetrics.registerFont(TTFont(font_name, font_path, subfontIndex=0))
                        else:
                            pdfmetrics.registerFont(TTFont(font_name, font_path))
                        rcParams['font.sans-serif'] = [font_name]
                        rcParams['axes.unicode_minus'] = False
                        logger.info(f"已加载中文字体: {font_name} ({font_path})")
                        loaded = True
                        return font_name
                    except Exception as e:
                        logger.warning(f"加载字体 {font_path} 失败: {e}")
    if not loaded:
        rcParams['font.sans-serif'] = ['DejaVu Sans']
        rcParams['axes.unicode_minus'] = False
        logger.warning("未找到中文字体，使用默认字体，中文可能显示为方框")
    return None


FONT_NAME = _setup_chinese_fonts()
if FONT_NAME is None:
    FONT_NAME = 'Helvetica'


def generate_fitting_curve_plot(time_points: np.ndarray,
                                tac_observed: np.ndarray,
                                tac_fitted: np.ndarray,
                                input_function: Optional[np.ndarray] = None,
                                reference_tac: Optional[np.ndarray] = None,
                                r_squared: Optional[float] = None,
                                save_path: Optional[str] = None,
                                figsize: Tuple[int, int] = (10, 6),
                                dpi: int = 150) -> bytes:
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi, facecolor='white')

    ax.plot(time_points, tac_observed, 'o-', color='#2b6cb0', markersize=5,
            linewidth=1.5, label='观测纹状体TAC', alpha=0.85, zorder=3)
    ax.plot(time_points, tac_fitted, '-', color='#e53e3e', linewidth=2.0,
            label=f'2TCM拟合曲线', zorder=4)

    if reference_tac is not None and len(reference_tac) == len(time_points):
        ax.plot(time_points, reference_tac, 's--', color='#38a169', markersize=4,
                linewidth=1.2, label='参考区域TAC', alpha=0.75, zorder=2)

    if input_function is not None and len(input_function) == len(time_points):
        ax2 = ax.twinx()
        ax2.plot(time_points, input_function, ':', color='#d69e2e', linewidth=1.5,
                 label='血浆输入函数', alpha=0.8, zorder=1)
        ax2.set_ylabel('血浆浓度 (kBq/mL)', fontsize=11, color='#d69e2e')
        ax2.tick_params(axis='y', labelcolor='#d69e2e')

    ax.set_xlabel('时间 (分钟)', fontsize=12, fontweight='bold')
    ax.set_ylabel('放射性浓度 (Bq/cm³)', fontsize=12, fontweight='bold')
    ax.set_title('PET动态TAC曲线及2TCM模型拟合', fontsize=14, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(axis='both', labelsize=10)

    title_parts = []
    if r_squared is not None:
        title_parts.append(f'R² = {r_squared:.4f}')
    if title_parts:
        props = dict(boxstyle='round,pad=0.4', facecolor='#fffaf0', alpha=0.9,
                     edgecolor='#d69e2e')
        ax.text(0.02, 0.98, '  |  '.join(title_parts), transform=ax.transAxes,
                fontsize=11, verticalalignment='top', bbox=props,
                fontweight='bold', color='#744210')

    lines1, labels1 = ax.get_legend_handles_labels()
    if input_function is not None and len(input_function) == len(time_points):
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right',
                  fontsize=10, framealpha=0.9, edgecolor=BORDER_COLOR)
    else:
        ax.legend(loc='upper right', fontsize=10, framealpha=0.9, edgecolor=BORDER_COLOR)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    img_bytes = buf.read()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        with open(save_path, 'wb') as f:
            f.write(img_bytes)

    return img_bytes


def generate_model_comparison_plot(comparison_data: Dict[str, Any],
                                   save_path: Optional[str] = None,
                                   figsize: Tuple[int, int] = (10, 6),
                                   dpi: int = 150) -> Optional[bytes]:
    if not comparison_data or 'values' not in comparison_data:
        return None

    values = comparison_data.get('values', {})
    akaike_weights = comparison_data.get('akaike_weights', {})
    delta = comparison_data.get('delta', {})
    recommended = comparison_data.get('recommended', '')

    model_names = list(values.keys())
    if not model_names:
        return None

    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=dpi, facecolor='white')

    metrics = ['AICc', 'R²', 'Akaike权重']
    for idx, (ax, metric) in enumerate(zip(axes, metrics)):
        bar_data = []
        for name in model_names:
            v = values.get(name, {})
            if metric == 'AICc':
                bar_data.append(v.get('aicc', 0))
            elif metric == 'R²':
                bar_data.append(v.get('r_squared', 0))
            elif metric == 'Akaike权重':
                bar_data.append(akaike_weights.get(name, 0) * 100)

        colors = ['#2b6cb0' if name != recommended else '#e53e3e' for name in model_names]
        x = np.arange(len(model_names))
        bars = ax.bar(x, bar_data, color=colors, edgecolor='white', linewidth=1.5, width=0.6)

        for bar, val in zip(bars, bar_data):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + (max(bar_data) * 0.01 if max(bar_data) > 0 else 0.01),
                    f'{val:.2f}' if metric != 'Akaike权重' else f'{val:.1f}%',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(model_names, fontsize=10, fontweight='bold')
        ax.set_title(metric, fontsize=12, fontweight='bold', pad=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('模型对比分析 (基于AICc)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    img_bytes = buf.read()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        with open(save_path, 'wb') as f:
            f.write(img_bytes)

    return img_bytes


def generate_bpnd_heatmap(heatmap_data: Dict[str, Any],
                          save_path: Optional[str] = None,
                          figsize: Tuple[int, int] = (12, 6),
                          dpi: int = 150) -> Optional[bytes]:
    if not heatmap_data or 'values' not in heatmap_data:
        return None

    regions = heatmap_data.get('labels', [])
    values = heatmap_data.get('values', [])
    param_name = heatmap_data.get('parameter', 'bpnd')
    model_type = heatmap_data.get('model_type', 'SRTM')

    if not regions or not values:
        return None

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi, facecolor='white')

    sorted_data = sorted(zip(regions, values), key=lambda x: x[1], reverse=True)
    regions_sorted = [d[0] for d in sorted_data]
    values_sorted = [d[1] for d in sorted_data]

    cmap = plt.cm.RdYlGn_r
    vmin, vmax = min(values_sorted), max(values_sorted)
    if vmax - vmin < 1e-6:
        vmax = vmin + 0.1

    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    bar_colors = [cmap(norm(v)) for v in values_sorted]

    y_pos = np.arange(len(regions_sorted))
    bars = ax.barh(y_pos, values_sorted, color=bar_colors, edgecolor='white', linewidth=1, height=0.7)

    for bar, val in zip(bars, values_sorted):
        ax.text(val + (vmax - vmin) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', ha='left', fontsize=10, fontweight='bold')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(regions_sorted, fontsize=10)
    ax.set_xlabel(f'{param_name.upper()} 值', fontsize=12, fontweight='bold')
    ax.set_title(f'{model_type} 模型 - 各脑区 {param_name.upper()} 分布热图',
                 fontsize=14, fontweight='bold', pad=15)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(param_name.upper(), fontsize=10)

    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    img_bytes = buf.read()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        with open(save_path, 'wb') as f:
            f.write(img_bytes)

    return img_bytes


def generate_zscore_bar_plot(z_scores: Dict[str, Optional[float]],
                             param_names_cn: Optional[Dict[str, str]] = None,
                             save_path: Optional[str] = None,
                             figsize: Tuple[int, int] = (9, 5),
                             dpi: int = 150) -> Optional[bytes]:
    if param_names_cn is None:
        param_names_cn = {
            'bpnd_zscore': 'BPND',
            'k1_zscore': 'K₁',
            'k2_zscore': 'k₂',
            'k3_zscore': 'k₃',
            'k4_zscore': 'k₄',
        }

    labels = []
    values = []
    for key, cn_name in param_names_cn.items():
        if key in z_scores and z_scores[key] is not None:
            labels.append(cn_name)
            values.append(float(z_scores[key]))

    if not values:
        return None

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi, facecolor='white')

    bar_colors = []
    for v in values:
        if v >= -1.0:
            bar_colors.append('#38a169')
        elif v >= -2.0:
            bar_colors.append('#d69e2e')
        elif v >= -2.5:
            bar_colors.append('#ed8936')
        else:
            bar_colors.append('#e53e3e')

    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=bar_colors, edgecolor='white', linewidth=1.5,
                  width=0.6, zorder=3)

    ax.axhline(y=-1.0, color='#4299e1', linestyle='--', linewidth=1.2,
               label='正常下限 (-1σ)', zorder=2, alpha=0.8)
    ax.axhline(y=-2.0, color='#ed8936', linestyle='--', linewidth=1.2,
               label='中度降低 (-2σ)', zorder=2, alpha=0.8)
    ax.axhline(y=-2.5, color='#e53e3e', linestyle='--', linewidth=1.2,
               label='显著降低 (-2.5σ)', zorder=2, alpha=0.8)
    ax.axhline(y=0, color='#718096', linestyle='-', linewidth=0.8, zorder=1)

    for bar, val in zip(bars, values):
        height = bar.get_height()
        va = 'bottom' if height >= 0 else 'top'
        offset = 0.1 if height >= 0 else -0.1
        ax.text(bar.get_x() + bar.get_width() / 2.0, height + offset,
                f'{val:.2f}', ha='center', va=va, fontsize=10, fontweight='bold',
                color='#2d3748')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12, fontweight='bold')
    ax.set_ylabel('Z-score (标准分数)', fontsize=12, fontweight='bold')
    ax.set_title('动力学参数Z-score分析 (与参考人群比较)',
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower left', fontsize=9, framealpha=0.9)
    ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    y_min = min(-3.2, min(values) - 0.8)
    y_max = max(1.2, max(values) + 0.8)
    ax.set_ylim(y_min, y_max)

    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    img_bytes = buf.read()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        with open(save_path, 'wb') as f:
            f.write(img_bytes)

    return img_bytes


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        super().showPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for (page_num, state) in enumerate(self._saved_page_states, 1):
            self.__dict__.update(state)
            self.draw_page_number(page_num, num_pages)
            self.draw_header_footer()
            super().showPage()
        super().save()

    def draw_page_number(self, page_num, total_pages):
        self.setFont(FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica', 8)
        self.setFillColor(HexColor('#4a5568'))
        self.drawRightString(A4[0] - 20 * mm, 12 * mm,
                             f'第 {page_num} 页 / 共 {total_pages} 页')

    def draw_header_footer(self):
        self.setStrokeColor(HexColor('#2b6cb0'))
        self.setLineWidth(1)
        self.line(15 * mm, A4[1] - 14 * mm, A4[0] - 15 * mm, A4[1] - 14 * mm)
        self.line(15 * mm, 16 * mm, A4[0] - 15 * mm, 16 * mm)

        self.setFont(FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica', 8)
        self.setFillColor(HexColor('#4a5568'))
        self.drawString(15 * mm, 12 * mm,
                        'PET动力学分析报告 | 帕金森病辅助诊断系统')


class PDFReportGenerator:
    def __init__(self, output_path: str):
        self.output_path = output_path
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.',
                    exist_ok=True)
        self._styles = self._setup_styles()
        self._elements = []

    def _setup_styles(self):
        styles = getSampleStyleSheet()
        font = FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica'

        styles.add(ParagraphStyle(
            'ReportTitle',
            parent=styles['Title'],
            fontName=font,
            fontSize=22,
            leading=28,
            textColor=TITLE_COLOR,
            alignment=TA_CENTER,
            spaceAfter=6,
        ))
        styles.add(ParagraphStyle(
            'ReportSubtitle',
            parent=styles['Normal'],
            fontName=font,
            fontSize=11,
            leading=16,
            textColor=HexColor('#4a5568'),
            alignment=TA_CENTER,
            spaceAfter=18,
        ))
        styles.add(ParagraphStyle(
            'SectionHeader',
            parent=styles['Heading1'],
            fontName=font,
            fontSize=15,
            leading=20,
            textColor=HEADER_COLOR,
            spaceBefore=12,
            spaceAfter=8,
            borderPadding=(0, 0, 4, 0),
        ))
        styles.add(ParagraphStyle(
            'SubHeader',
            parent=styles['Heading2'],
            fontName=font,
            fontSize=12,
            leading=16,
            textColor=HexColor('#2d3748'),
            spaceBefore=8,
            spaceAfter=4,
        ))
        styles.add(ParagraphStyle(
            'BodyTextCN',
            parent=styles['Normal'],
            fontName=font,
            fontSize=10,
            leading=16,
            textColor=HexColor('#2d3748'),
            spaceAfter=6,
        ))
        styles.add(ParagraphStyle(
            'HighlightText',
            parent=styles['Normal'],
            fontName=font,
            fontSize=11,
            leading=16,
            textColor=HexColor('#1a365d'),
            spaceAfter=8,
            leftIndent=12,
        ))
        return styles

    def add_title_section(self, patient_info: Dict[str, Any], task_info: Dict[str, Any]):
        self._elements.append(Spacer(1, 10 * mm))

        title_table_data = [
            [Paragraph('PET放射性示踪剂动力学分析报告', self._styles['ReportTitle'])],
            [Paragraph('帕金森病辅助诊断系统 · 两组织房室模型 (2TCM)',
                       self._styles['ReportSubtitle'])],
        ]
        title_table = Table(title_table_data, colWidths=[170 * mm])
        title_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        self._elements.append(title_table)
        self._elements.append(Spacer(1, 6 * mm))

        info_data = [
            ['患者信息', '', '', '检查信息', ''],
            ['患者编号:', patient_info.get('patient_id', '-'),
             '', '报告编号:', str(task_info.get('task_id', '-'))[:13] + '...'],
            ['姓名:', patient_info.get('name', '匿名'),
             '', '检查日期:', task_info.get('created_at', '-')],
            ['年龄/性别:',
             f"{patient_info.get('age', '-')}岁 / {patient_info.get('gender_display', '-')}",
             '', '示踪剂类型:', task_info.get('tracer_display', '-')],
            ['报告生成时间:', datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
             '', '处理状态:', task_info.get('status_display', '-')],
        ]
        info_table = Table(info_data, colWidths=[22 * mm, 45 * mm, 12 * mm, 22 * mm, 69 * mm])
        info_table.setStyle(TableStyle([
            ('SPAN', (0, 0), (2, 0)),
            ('SPAN', (3, 0), (4, 0)),
            ('FONTNAME', (0, 0), (-1, -1), FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica'),
            ('FONTSIZE', (0, 0), (2, 0), 12),
            ('FONTSIZE', (3, 0), (4, 0), 12),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('TEXTCOLOR', (0, 0), (2, 0), HEADER_COLOR),
            ('TEXTCOLOR', (3, 0), (4, 0), HEADER_COLOR),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
            ('BACKGROUND', (0, 0), (2, 0), HexColor('#ebf8ff')),
            ('BACKGROUND', (3, 0), (4, 0), HexColor('#faf5ff')),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 4),
            ('TOPPADDING', (0, 1), (-1, -1), 4),
            ('GRID', (0, 0), (-1, -1), 0.3, BORDER_COLOR),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        self._elements.append(info_table)
        self._elements.append(Spacer(1, 6 * mm))

    def add_summary_section(self, bpnd: float, bpnd_zscore: Optional[float],
                            r_squared: float, interpretation: str):
        self._elements.append(Paragraph('一、分析摘要', self._styles['SectionHeader']))

        bpnd_level = '正常'
        bpnd_color = '#38a169'
        if bpnd_zscore is not None:
            if bpnd_zscore > -1.0:
                bpnd_level = '正常范围内'
                bpnd_color = '#38a169'
            elif bpnd_zscore > -2.0:
                bpnd_level = '轻度降低'
                bpnd_color = '#d69e2e'
            elif bpnd_zscore > -2.5:
                bpnd_level = '中度降低'
                bpnd_color = '#ed8936'
            else:
                bpnd_level = '显著降低'
                bpnd_color = '#e53e3e'

        summary_data = [
            ['核心指标', '数值', '参考范围(Z-score)', '评估'],
            ['BPND (结合潜力)', f'{bpnd:.4f}',
             f'{bpnd_zscore:.2f}' if bpnd_zscore is not None else '-',
             bpnd_level],
            ['R² (拟合优度)', f'{r_squared:.4f}', '≥ 0.90 最佳',
             '拟合良好' if r_squared >= 0.90 else ('可接受' if r_squared >= 0.80 else '需注意')],
        ]
        summary_table = Table(summary_data, colWidths=[40 * mm, 30 * mm, 50 * mm, 50 * mm],
                              hAlign='LEFT')
        summary_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BACKGROUND', (0, 0), (-1, 0), HEADER_COLOR),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('FONTNAME', (0, 0), (-1, 0), FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('BACKGROUND', (0, 1), (-1, 1), BG_COLOR_STRIPE),
            ('TEXTCOLOR', (3, 1), (3, 1), HexColor(bpnd_color)),
            ('FONTNAME', (3, 1), (3, 1), FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica-Bold'),
        ]))
        self._elements.append(summary_table)
        self._elements.append(Spacer(1, 4 * mm))

        self._elements.append(Paragraph(f'<b>临床解读：</b>{interpretation}',
                                        self._styles['HighlightText']))

    def add_fitting_curve_section(self, curve_plot_bytes: bytes):
        self._elements.append(Paragraph('二、TAC曲线与模型拟合', self._styles['SectionHeader']))
        self._elements.append(Paragraph(
            '下图显示了纹状体区域的时间-放射性曲线（TAC）与两组织房室模型（2TCM）的拟合结果。'
            'R²值表示模型对数据的拟合优度，值越接近1表示拟合效果越好。',
            self._styles['BodyTextCN']
        ))
        self._elements.append(Spacer(1, 3 * mm))

        img = Image(io.BytesIO(curve_plot_bytes), width=165 * mm, height=99 * mm)
        img.hAlign = 'CENTER'
        self._elements.append(img)
        self._elements.append(Spacer(1, 4 * mm))

    def add_parameters_table(self, params: Dict[str, float],
                             param_stderr: Dict[str, Optional[float]]):
        self._elements.append(Paragraph('三、动力学参数估计', self._styles['SectionHeader']))
        self._elements.append(Paragraph(
            '使用Levenberg-Marquardt非线性最小二乘算法，并结合PyTorch自动微分加速雅可比矩阵计算。'
            '参数为双侧纹状体区域的平均值。',
            self._styles['BodyTextCN']
        ))
        self._elements.append(Spacer(1, 3 * mm))

        param_defs = [
            ('K₁', 'k1', 'mL/cm³/min', '血浆到脑组织的转运速率常数'),
            ('k₂', 'k2', '1/min', '脑组织到血浆的转运速率常数'),
            ('k₃', 'k3', '1/min', '特异性结合速率常数'),
            ('k₄', 'k4', '1/min', '解离速率常数'),
            ('BPND', 'bpnd', '-', '非位移结合潜力 (k₃/k₄)'),
        ]

        table_data = [
            ['参数', '符号', '估计值', '标准误', '单位', '生理学意义']
        ]
        for display_name, key, unit, meaning in param_defs:
            value = params.get(key)
            stderr = param_stderr.get(f'{key}_stderr')
            value_str = f'{value:.5f}' if value is not None else '-'
            stderr_str = f'{stderr:.5f}' if stderr is not None else '-'
            table_data.append([display_name, key, value_str, stderr_str, unit, meaning])

        col_widths = [16 * mm, 14 * mm, 26 * mm, 24 * mm, 22 * mm, 68 * mm]
        param_table = Table(table_data, colWidths=col_widths, hAlign='LEFT')

        style_cmds = [
            ('FONTNAME', (0, 0), (-1, -1), FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BACKGROUND', (0, 0), (-1, 0), HEADER_COLOR),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('ALIGN', (5, 1), (5, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ]
        for i in range(1, len(table_data)):
            if i % 2 == 0:
                style_cmds.append(('BACKGROUND', (0, i), (-1, i), BG_COLOR_STRIPE))

        param_table.setStyle(TableStyle(style_cmds))
        self._elements.append(param_table)

    def add_zscore_section(self, z_scores: Dict[str, Optional[float]],
                           zscore_plot_bytes: Optional[bytes],
                           reference_info: Dict[str, Any]):
        self._elements.append(Paragraph('四、与参考人群比较 (Z-score)', self._styles['SectionHeader']))
        self._elements.append(Paragraph(
            f'参考数据集: {reference_info.get("description", "标准参考人群")} '
            f'(样本量 N={reference_info.get("sample_size", "N/A")})',
            self._styles['BodyTextCN']
        ))
        self._elements.append(Spacer(1, 3 * mm))

        param_cn = {
            'bpnd_zscore': ('BPND', '结合潜力'),
            'k1_zscore': ('K₁', '入脑速率'),
            'k2_zscore': ('k₂', '出脑速率'),
            'k3_zscore': ('k₃', '结合速率'),
            'k4_zscore': ('k₄', '解离速率'),
        }
        table_data = [
            ['参数', 'Z-score', '偏离程度', '临床意义']
        ]
        for key, (cn_name, meaning) in param_cn.items():
            z = z_scores.get(key)
            if z is None:
                continue
            z_val = float(z)
            if z_val >= -1.0:
                level = '正常'
                color = '#38a169'
                clinical = '与参考人群无显著差异'
            elif z_val >= -2.0:
                level = '轻度'
                color = '#d69e2e'
                clinical = f'略低于参考均值，建议随访观察'
            elif z_val >= -2.5:
                level = '中度'
                color = '#ed8936'
                clinical = f'{meaning}低于正常，提示多巴胺能功能减退'
            else:
                level = '显著'
                color = '#e53e3e'
                clinical = f'{meaning}显著降低，高度提示帕金森病可能'

            row = [cn_name, f'{z_val:.3f}', level, clinical]
            table_data.append(row)

        if len(table_data) > 1:
            z_table = Table(table_data, colWidths=[25 * mm, 30 * mm, 30 * mm, 85 * mm],
                            hAlign='LEFT')
            style_cmds = [
                ('FONTNAME', (0, 0), (-1, -1), FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BACKGROUND', (0, 0), (-1, 0), HEADER_COLOR),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('ALIGN', (3, 1), (3, -1), 'LEFT'),
                ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                ('TOPPADDING', (0, 0), (-1, -1), 5),
            ]
            for i in range(1, len(table_data)):
                if i % 2 == 0:
                    style_cmds.append(('BACKGROUND', (0, i), (-1, i), BG_COLOR_STRIPE))
            z_table.setStyle(TableStyle(style_cmds))
            self._elements.append(z_table)

        if zscore_plot_bytes:
            self._elements.append(Spacer(1, 4 * mm))
            img = Image(io.BytesIO(zscore_plot_bytes), width=165 * mm, height=90 * mm)
            img.hAlign = 'CENTER'
            self._elements.append(img)

    def add_model_comparison_section(self, comparison_data: Dict[str, Any],
                                      comparison_plot_bytes: Optional[bytes]):
        if not comparison_data:
            return

        self._elements.append(Paragraph('五、模型对比分析', self._styles['SectionHeader']))
        self._elements.append(Paragraph(
            '使用修正赤池信息准则（AICc）比较不同动力学模型的拟合效果，AICc值越低表示模型越优。'
            '同时计算Akaike权重（Akaike Weights），表示各模型为最优模型的相对概率。',
            self._styles['BodyTextCN']
        ))
        self._elements.append(Spacer(1, 3 * mm))

        recommended = comparison_data.get('recommended', '-')
        values = comparison_data.get('values', {})
        akaike_weights = comparison_data.get('akaike_weights', {})
        delta = comparison_data.get('delta', {})

        table_data = [
            ['模型', '参数数', 'BPND', 'R²', 'AICc', 'ΔAICc', 'Akaike权重', '推荐']
        ]
        for model_name in sorted(values.keys()):
            v = values.get(model_name, {})
            d = delta.get(model_name, 0)
            w = akaike_weights.get(model_name, 0)
            is_rec = '✓ 推荐' if model_name == recommended else ''
            table_data.append([
                model_name,
                str(v.get('n_params', '-')),
                f"{v.get('bpnd', '-'):.4f}" if v.get('bpnd') is not None else '-',
                f"{v.get('r_squared', '-'):.4f}" if v.get('r_squared') is not None else '-',
                f"{v.get('aicc', '-'):.2f}" if v.get('aicc') is not None else '-',
                f"{d:.2f}",
                f"{w*100:.1f}%",
                is_rec,
            ])

        col_widths = [20 * mm, 16 * mm, 22 * mm, 18 * mm, 22 * mm, 20 * mm, 24 * mm, 24 * mm]
        comp_table = Table(table_data, colWidths=col_widths, hAlign='LEFT')
        style_cmds = [
            ('FONTNAME', (0, 0), (-1, -1), FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BACKGROUND', (0, 0), (-1, 0), HEADER_COLOR),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('FONTNAME', (0, 0), (-1, 0), FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ]
        for i in range(1, len(table_data)):
            if i % 2 == 0:
                style_cmds.append(('BACKGROUND', (0, i), (-1, i), BG_COLOR_STRIPE))
            if table_data[i][0] == recommended:
                style_cmds.append(('BACKGROUND', (0, i), (-1, i), HexColor('#fffaf0')))
                style_cmds.append(('FONTNAME', (0, i), (-1, i), FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica-Bold'))
        comp_table.setStyle(TableStyle(style_cmds))
        self._elements.append(comp_table)

        if comparison_plot_bytes:
            self._elements.append(Spacer(1, 4 * mm))
            img = Image(io.BytesIO(comparison_plot_bytes), width=165 * mm, height=95 * mm)
            img.hAlign = 'CENTER'
            self._elements.append(img)

        self._elements.append(Spacer(1, 3 * mm))
        self._elements.append(Paragraph(
            f'<b>结论：</b>基于AICc准则，推荐使用 <b>{recommended}</b> 模型。'
            f' {comparison_data.get("reason", "")}',
            self._styles['HighlightText']
        ))

    def add_multi_region_section(self, multi_region_data: Dict[str, Any],
                                  heatmap_data: Dict[str, Any],
                                  heatmap_plot_bytes: Optional[bytes]):
        if not multi_region_data:
            return

        self._elements.append(Paragraph('六、多脑区参数分析', self._styles['SectionHeader']))
        self._elements.append(Paragraph(
            '对全脑多个感兴趣区（ROI）进行动力学参数分析，包括纹状体、丘脑、皮层等12个脑区。'
            '各脑区BPND值反映了多巴胺受体的区域分布特征。',
            self._styles['BodyTextCN']
        ))
        self._elements.append(Spacer(1, 3 * mm))

        srtm_table = multi_region_data.get('srtm_table')
        tcm_table = multi_region_data.get('tcm_table')
        display_table = srtm_table or tcm_table

        if display_table and display_table.get('data'):
            self._elements.append(Paragraph(
                f'<b>{display_table.get("model_type", "SRTM")} 模型 - 各脑区BPND参数表</b>',
                self._styles['SubHeader']
            ))

            table_data = [['排名', '脑区', '位置', 'BPND', '标准误', 'R²', 'AICc']]
            for idx, row in enumerate(display_table['data'], 1):
                table_data.append([
                    str(idx),
                    row.get('label', row.get('region', '-')),
                    row.get('location', '-'),
                    f"{row.get('bpnd', '-'):.4f}" if row.get('bpnd') is not None else '-',
                    f"{row.get('bpnd_stderr', '-'):.4f}" if row.get('bpnd_stderr') is not None else '-',
                    f"{row.get('r_squared', '-'):.4f}" if row.get('r_squared') is not None else '-',
                    f"{row.get('aicc', '-'):.2f}" if row.get('aicc') is not None else '-',
                ])

            col_widths = [12 * mm, 40 * mm, 22 * mm, 24 * mm, 24 * mm, 20 * mm, 23 * mm]
            param_table = Table(table_data, colWidths=col_widths, hAlign='LEFT')
            style_cmds = [
                ('FONTNAME', (0, 0), (-1, -1), FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BACKGROUND', (0, 0), (-1, 0), HEADER_COLOR),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('ALIGN', (1, 1), (1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), FONT_NAME if FONT_NAME != 'Helvetica' else 'Helvetica-Bold'),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ]
            for i in range(1, len(table_data)):
                if i % 2 == 0:
                    style_cmds.append(('BACKGROUND', (0, i), (-1, i), BG_COLOR_STRIPE))
            param_table.setStyle(TableStyle(style_cmds))
            self._elements.append(param_table)

        if heatmap_plot_bytes:
            self._elements.append(Spacer(1, 5 * mm))
            img = Image(io.BytesIO(heatmap_plot_bytes), width=165 * mm, height=90 * mm)
            img.hAlign = 'CENTER'
            self._elements.append(img)

    def add_methodology_section(self, model_type: str = '2TCM'):
        self._elements.append(Paragraph('七、分析方法说明', self._styles['SectionHeader']))

        methods = [
            ('<b>1. 数据处理</b>: 读取4D NIfTI格式的动态PET扫描序列，自动识别纹状体区域（左右尾状核、壳核）'
             '和小脑参考区域，分别计算时间-放射性曲线（TAC）。支持12个脑区的并行分析。'),
        ]

        if model_type in ['2TCM', 'BOTH', 'AUTO']:
            methods.append(
                '<b>2. 2TCM模型</b>: 标准两组织房室模型（2-Tissue Compartment Model），'
                '包含血浆输入函数、非特异性结合室（C₁）和特异性结合室（C₂），共5个参数。'
                '方程：dC₁/dt = K₁Cₚ - (k₂+k₃)C₁ + k₄C₂; dC₂/dt = k₃C₁ - k₄C₂'
            )

        if model_type in ['SRTM', 'BOTH', 'AUTO']:
            methods.append(
                '<b>3. SRTM模型</b>: 简化参考组织模型（Simplified Reference Tissue Model），'
                '无需动脉采血，以小脑等参考区域作为输入，共3个参数（R₁, k₂, k₂a）。'
                '方程：Ct(t) = R₁·Cr(t) + (k₂ - R₁·k₂a)·∫Cr(τ)exp(-k₂a(t-τ))dτ。'
                '临床更实用，对无动脉输入函数的数据更友好。'
            )

        methods.extend([
            ('<b>4. 参数拟合</b>: 使用Levenberg-Marquardt (LM) 非线性最小二乘算法（scipy.optimize.least_squares），'
             '采用多起点策略避免局部最优，使用加权最小二乘提高晚期时相拟合精度。'),
            ('<b>5. 模型选择</b>: 基于修正赤池信息准则（AICc）进行模型比较，'
             '同时计算Akaike权重，自动推荐最优模型。AICc平衡了拟合优度与模型复杂度。'),
            ('<b>6. 衍生指标</b>: 结合潜力 BPND = k₃/k₄ (2TCM) 或 BPND = k₂/k₂a - 1 (SRTM)，'
             '反映多巴胺受体的密度与亲和力，是帕金森病诊断中最敏感的指标之一。'),
            ('<b>7. Z-score分析</b>: 将患者参数与年龄、性别匹配的参考人群比较，计算标准分数（Z-score）。'
             'Z < -2.5提示显著异常。'),
        ])
        for method_text in methods:
            self._elements.append(Paragraph(method_text, self._styles['BodyTextCN']))

    def add_disclaimer(self):
        self._elements.append(Spacer(1, 8 * mm))
        disclaimer_text = (
            '<b>免责声明：</b>本报告由帕金森病辅助诊断系统自动生成，仅作为临床医师的参考工具。'
            '最终诊断结论需由经验丰富的核医学科和神经内科医师结合患者临床症状、体征及其他辅助检查综合判断。'
            '本系统不替代专业医学诊断。'
        )
        self._elements.append(Paragraph(disclaimer_text, self._styles['BodyTextCN']))

    def build(self,
              patient_info: Dict[str, Any],
              task_info: Dict[str, Any],
              fitting_result: Dict[str, Any],
              z_scores: Dict[str, Optional[float]],
              curve_plot_bytes: bytes,
              zscore_plot_bytes: Optional[bytes],
              reference_info: Dict[str, Any],
              interpretation: str,
              model_comparison: Optional[Dict[str, Any]] = None,
              comparison_plot_bytes: Optional[bytes] = None,
              multi_region_data: Optional[Dict[str, Any]] = None,
              heatmap_data: Optional[Dict[str, Any]] = None,
              heatmap_plot_bytes: Optional[bytes] = None,
              model_type: str = '2TCM'):
        self.add_title_section(patient_info, task_info)

        params = {
            'k1': fitting_result.get('k1'),
            'k2': fitting_result.get('k2'),
            'k3': fitting_result.get('k3'),
            'k4': fitting_result.get('k4'),
            'bpnd': fitting_result.get('bpnd'),
        }
        param_stderr = {
            'k1_stderr': fitting_result.get('k1_stderr'),
            'k2_stderr': fitting_result.get('k2_stderr'),
            'k3_stderr': fitting_result.get('k3_stderr'),
            'k4_stderr': fitting_result.get('k4_stderr'),
            'bpnd_stderr': fitting_result.get('bpnd_stderr'),
        }

        self.add_summary_section(
            bpnd=fitting_result.get('bpnd', 0.0),
            bpnd_zscore=z_scores.get('bpnd_zscore'),
            r_squared=fitting_result.get('r_squared', 0.0),
            interpretation=interpretation,
        )

        self.add_fitting_curve_section(curve_plot_bytes)
        self.add_parameters_table(params, param_stderr)
        self.add_zscore_section(z_scores, zscore_plot_bytes, reference_info)

        if model_comparison and model_comparison.get('values'):
            self.add_model_comparison_section(model_comparison, comparison_plot_bytes)

        if multi_region_data and multi_region_data.get('srtm_table') or multi_region_data.get('tcm_table'):
            self.add_multi_region_section(multi_region_data, heatmap_data or {}, heatmap_plot_bytes)

        self.add_methodology_section(model_type)
        self.add_disclaimer()

        doc = SimpleDocTemplate(
            self.output_path,
            pagesize=A4,
            rightMargin=18 * mm,
            leftMargin=18 * mm,
            topMargin=20 * mm,
            bottomMargin=20 * mm,
            title='PET动力学分析报告',
            author='帕金森病辅助诊断系统',
        )
        doc.build(self._elements, canvasmaker=NumberedCanvas)
        logger.info(f"PDF报告已生成: {self.output_path}")
        return self.output_path


def generate_pdf_report(output_path: str,
                        patient_info: Dict[str, Any],
                        task_info: Dict[str, Any],
                        fitting_result: Dict[str, Any],
                        z_scores: Dict[str, Optional[float]],
                        time_points: np.ndarray,
                        tac_observed: np.ndarray,
                        reference_tac: np.ndarray,
                        reference_info: Dict[str, Any],
                        interpretation: str,
                        plots_dir: Optional[str] = None,
                        model_comparison: Optional[Dict[str, Any]] = None,
                        multi_region_data: Optional[Dict[str, Any]] = None,
                        heatmap_data: Optional[Dict[str, Any]] = None,
                        fitting_result_2tcm: Optional[Dict[str, Any]] = None,
                        fitting_result_srtm: Optional[Dict[str, Any]] = None) -> str:
    task_id = task_info.get('task_id', 'unknown')
    model_type = fitting_result.get('model_type', '2TCM')

    if plots_dir:
        os.makedirs(plots_dir, exist_ok=True)
        curve_path = os.path.join(plots_dir, f'task_{task_id}_fitting_curve.png')
        zscore_path = os.path.join(plots_dir, f'task_{task_id}_zscore_plot.png')
        comp_path = os.path.join(plots_dir, f'task_{task_id}_model_comparison.png')
        heatmap_path = os.path.join(plots_dir, f'task_{task_id}_bpnd_heatmap.png')
    else:
        curve_path = None
        zscore_path = None
        comp_path = None
        heatmap_path = None

    curve_plot_bytes = generate_fitting_curve_plot(
        time_points=time_points,
        tac_observed=tac_observed,
        tac_fitted=np.asarray(fitting_result.get('fitted_tac', tac_observed)),
        input_function=np.asarray(fitting_result.get('input_function', [])),
        reference_tac=reference_tac,
        r_squared=fitting_result.get('r_squared'),
        save_path=curve_path,
    )

    zscore_plot_bytes = generate_zscore_bar_plot(
        z_scores=z_scores,
        save_path=zscore_path,
    )

    comparison_plot_bytes = None
    if model_comparison and model_comparison.get('values'):
        comparison_plot_bytes = generate_model_comparison_plot(
            model_comparison,
            save_path=comp_path,
        )

    heatmap_plot_bytes = None
    if heatmap_data:
        for mt in ['SRTM', '2TCM']:
            if mt in heatmap_data and heatmap_data[mt]:
                heatmap_plot_bytes = generate_bpnd_heatmap(
                    heatmap_data[mt],
                    save_path=heatmap_path,
                )
                break

    generator = PDFReportGenerator(output_path)
    return generator.build(
        patient_info=patient_info,
        task_info=task_info,
        fitting_result=fitting_result,
        z_scores=z_scores,
        curve_plot_bytes=curve_plot_bytes,
        zscore_plot_bytes=zscore_plot_bytes,
        reference_info=reference_info,
        interpretation=interpretation,
        model_comparison=model_comparison,
        comparison_plot_bytes=comparison_plot_bytes,
        multi_region_data=multi_region_data,
        heatmap_data=heatmap_data,
        heatmap_plot_bytes=heatmap_plot_bytes,
        model_type=model_type,
    )
