import React, { useEffect, useState, useRef } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import {
  Card, Row, Col, Descriptions, Tag, Button, Spin, Alert, Progress,
  Tabs, Statistic, Divider, Space, Empty, message, Tooltip, Popconfirm,
} from 'antd'
import {
  ArrowLeftOutlined,
  ReloadOutlined,
  DownloadOutlined,
  ExperimentOutlined,
  CheckCircleFilled,
  CloseCircleFilled,
  SyncOutlined,
  FileTextOutlined,
  WarningOutlined,
  InfoCircleOutlined,
  SmileOutlined,
  MehOutlined,
  FrownOutlined,
} from '@ant-design/icons'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip as RTooltip,
  Legend, ResponsiveContainer, BarChart, Bar, ReferenceLine, Cell,
} from 'recharts'
import { petApi } from '../services/api.js'
import dayjs from 'dayjs'

const STATUS_MAP = {
  PENDING: { color: 'default', label: '等待中', step: 0 },
  UPLOADED: { color: 'cyan', label: '已上传', step: 1 },
  PROCESSING: { color: 'blue', label: '处理中', step: 2 },
  COMPLETED: { color: 'green', label: '已完成', step: 4 },
  FAILED: { color: 'red', label: '失败', step: -1 },
}

const PROCESS_STEPS = [
  '等待队列',
  '读取NIfTI数据',
  '提取TAC曲线',
  '2TCM模型拟合',
  '生成报告',
]

export default function TaskDetailPage() {
  const { taskId } = useParams()
  const navigate = useNavigate()
  const [task, setTask] = useState(null)
  const [diagnostic, setDiagnostic] = useState(null)
  const [loading, setLoading] = useState(true)
  const [diagnosticLoading, setDiagnosticLoading] = useState(false)
  const pollRef = useRef(null)

  const loadTask = async () => {
    try {
      const res = await petApi.getTask(taskId)
      setTask(res.data)

      if (res.data.status === 'COMPLETED' && res.data.kinetic_result) {
        if (!diagnostic) {
          setDiagnosticLoading(true)
          try {
            const dRes = await petApi.getDiagnosticSummary(res.data.kinetic_result.id)
            setDiagnostic(dRes.data)
          } finally {
            setDiagnosticLoading(false)
          }
        }
      }
    } catch (e) {
      message.error('加载任务详情失败')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadTask()

    pollRef.current = setInterval(() => {
      if (task && ['PENDING', 'UPLOADED', 'PROCESSING'].includes(task.status)) {
        loadTask()
      }
    }, 3000)

    return () => {
      if (pollRef.current) clearInterval(pollRef.current)
    }
  }, [taskId])

  const handleRetry = async () => {
    try {
      await petApi.retryTask(taskId)
      message.success('已重新提交任务')
      loadTask()
    } catch (e) {
      message.error(e.response?.data?.error || '重试失败')
    }
  }

  const handleDownload = () => {
    petApi.downloadReport(taskId)
  }

  const getCurrentStep = () => {
    if (!task) return 0
    const statusInfo = STATUS_MAP[task.status]
    if (task.status === 'PROCESSING') {
      if (task.started_at) {
        const elapsed = (Date.now() - new Date(task.started_at).getTime()) / 1000
        if (elapsed < 20) return 2
        if (elapsed < 60) return 3
        return 3
      }
      return 2
    }
    if (statusInfo?.step === 4) return 4
    return Math.max(0, statusInfo?.step || 0)
  }

  if (loading && !task) {
    return (
      <div style={{ display: 'flex', justifyContent: 'center', padding: 100 }}>
        <Spin size="large" />
      </div>
    )
  }

  if (!task) {
    return <Alert type="error" message="任务不存在" showIcon />
  }

  const statusInfo = STATUS_MAP[task.status] || STATUS_MAP.PENDING
  const currentStep = getCurrentStep()

  const tacData = diagnostic?.summary?.tac_data
  const chartData = tacData?.time_points?.map((t, i) => ({
    time: Number(t).toFixed(1),
    观测纹状体: Number(tacData.striatum_tac?.[i] || 0).toFixed(3),
    拟合曲线: Number(tacData.fitted_tac?.[i] || 0).toFixed(3),
    参考区域: Number(tacData.reference_tac?.[i] || 0).toFixed(3),
  })) || []

  const zscores = diagnostic?.summary?.z_scores || {}
  const zscoreData = Object.entries({
    'BPND': zscores.bpnd_zscore,
    'K₁': zscores.k1_zscore,
    'k₃': zscores.k3_zscore,
  }).filter(([, v]) => v != null).map(([name, value]) => ({
    name,
    value: Number(value).toFixed(2),
    absValue: Math.abs(Number(value)),
  }))

  const params = diagnostic?.summary?.parameters || {}
  const recommendations = diagnostic?.summary?.clinical_recommendations || []

  const bpndStatus = task.kinetic_result?.bpnd_zscore
  let bpndTag, bpndIcon
  if (bpndStatus == null) {
    bpndTag = <Tag color="default">待计算</Tag>
    bpndIcon = <InfoCircleOutlined />
  } else if (bpndStatus > -1.0) {
    bpndTag = <Tag color="success" icon={<SmileOutlined />}>正常范围</Tag>
    bpndIcon = <CheckCircleFilled style={{ color: '#52c41a' }} />
  } else if (bpndStatus > -2.0) {
    bpndTag = <Tag color="warning" icon={<MehOutlined />}>轻度降低</Tag>
    bpndIcon = <WarningOutlined style={{ color: '#faad14' }} />
  } else {
    bpndTag = <Tag color="error" icon={<FrownOutlined />}>显著降低</Tag>
    bpndIcon = <CloseCircleFilled style={{ color: '#ff4d4f' }} />
  }

  const paramColorClass = (paramName) => {
    if (paramName === 'BPND') {
      if (bpndStatus > -1.0) return 'param-normal'
      if (bpndStatus > -2.0) return 'param-warn'
      return 'param-danger'
    }
    return ''
  }

  return (
    <div>
      <div className="sticky-actions">
        <Space>
          <Button icon={<ArrowLeftOutlined />} onClick={() => navigate('/tasks')}>
            返回列表
          </Button>
          <h1 style={{ display: 'inline', fontSize: 20, fontWeight: 600, margin: 0 }}>
            🔬 任务详情 - {task.id.slice(0, 8)}
          </h1>
        </Space>
        <Space style={{ float: 'right' }}>
          <Button
            icon={<ReloadOutlined />}
            onClick={loadTask}
          >
            刷新
          </Button>
          {task.status === 'FAILED' && (
            <Popconfirm
              title="重新运行此任务？"
              onConfirm={handleRetry}
              okText="确认重试"
              cancelText="取消"
            >
              <Button type="default">重试任务</Button>
            </Popconfirm>
          )}
          {task.status === 'COMPLETED' && task.kinetic_result && (
            <Button
              type="primary"
              icon={<DownloadOutlined />}
              onClick={handleDownload}
            >
              下载PDF报告
            </Button>
          )}
        </Space>
      </div>

      <Card bordered={false} style={{ marginBottom: 24 }}>
        <Row gutter={[24, 16]} align="middle">
          <Col xs={24} md={16}>
            <Descriptions
              title="任务基本信息"
              column={{ xs: 1, sm: 2 }}
              size="small"
              bordered
            >
              <Descriptions.Item label="任务ID">
                <code>{task.id}</code>
              </Descriptions.Item>
              <Descriptions.Item label="状态">
                <Tag color={statusInfo.color}>{statusInfo.label}</Tag>
              </Descriptions.Item>
              <Descriptions.Item label="患者">
                {task.patient ? (
                  <span>
                    {task.patient.name || '匿名'}
                    {task.patient.patient_id && ` (${task.patient.patient_id})`}
                  </span>
                ) : '未关联'}
              </Descriptions.Item>
              <Descriptions.Item label="示踪剂类型">{task.tracer_display}</Descriptions.Item>
              <Descriptions.Item label="创建时间">{dayjs(task.created_at).format('YYYY-MM-DD HH:mm:ss')}</Descriptions.Item>
              <Descriptions.Item label="完成时间">
                {task.completed_at ? dayjs(task.completed_at).format('YYYY-MM-DD HH:mm:ss') : '-'}
              </Descriptions.Item>
              {task.started_at && (
                <Descriptions.Item label="处理耗时">
                  {dayjs(task.completed_at || new Date()).diff(task.started_at, 'second')} 秒
                </Descriptions.Item>
              )}
            </Descriptions>
          </Col>
          <Col xs={24} md={8}>
            <div style={{ textAlign: 'center' }}>
              <div style={{ fontSize: 64, marginBottom: 12 }}>{bpndIcon}</div>
              <div style={{ fontSize: 28, fontWeight: 700, marginBottom: 8, color: bpndStatus > -1 ? '#52c41a' : bpndStatus > -2 ? '#faad14' : '#ff4d4f' }}>
                {task.kinetic_result?.bpnd != null
                  ? Number(task.kinetic_result.bpnd).toFixed(4)
                  : statusInfo.label}
              </div>
              <div style={{ marginBottom: 8 }}>{bpndTag}</div>
              <div style={{ fontSize: 13, color: 'rgba(0,0,0,0.55)' }}>
                BPND (结合潜力)
              </div>
            </div>
          </Col>
        </Row>

        {task.status !== 'COMPLETED' && task.status !== 'FAILED' && (
          <div style={{ marginTop: 24 }}>
            <Progress
              percent={Math.min(100, Math.round(currentStep / 4 * 100))}
              status={task.status === 'FAILED' ? 'exception' : 'active'}
              strokeColor={{
                '0%': '#108ee9',
                '100%': '#87d068',
              }}
            />
            <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 12 }}>
              {PROCESS_STEPS.map((step, idx) => (
                <div
                  key={step}
                  style={{
                    fontSize: 12,
                    color: idx <= currentStep ? '#1677ff' : 'rgba(0,0,0,0.35)',
                    fontWeight: idx <= currentStep ? 600 : 400,
                  }}
                >
                  {idx < currentStep ? '✓ ' : idx === currentStep && task.status === 'PROCESSING' ? '⏳ ' : '○ '}
                  {step}
                </div>
              ))}
            </div>
          </div>
        )}

        {task.status === 'FAILED' && task.error_message && (
          <Alert
            type="error"
            showIcon
            message="处理失败"
            description={<pre style={{ whiteSpace: 'pre-wrap', margin: 0 }}>{task.error_message}</pre>}
            style={{ marginTop: 24 }}
          />
        )}
      </Card>

      {task.status === 'COMPLETED' && diagnostic && !diagnosticLoading && (
        <>
          <Card
            bordered={false}
            title={<span className="card-title">📊 动力学参数拟合结果</span>}
            style={{ marginBottom: 24 }}
          >
            <div className="param-grid">
              {[
                { key: 'K1', name: 'K₁ 入脑速率', extra: '血浆→脑组织' },
                { key: 'k2', name: 'k₂ 出脑速率', extra: '脑组织→血浆' },
                { key: 'k3', name: 'k₃ 结合速率', extra: '特异性结合' },
                { key: 'k4', name: 'k₄ 解离速率', extra: '受体解离' },
              ].map(item => {
                const p = params[item.key] || {}
                return (
                  <div key={item.key} className="param-card">
                    <div className="param-name">{item.name}</div>
                    <div className={`param-value ${paramColorClass(item.key)}`}>
                      {p.value != null ? Number(p.value).toFixed(4) : '-'}
                    </div>
                    <div className="param-unit">
                      {p.unit} {p.stderr != null && `± ${Number(p.stderr).toFixed(5)}`}
                    </div>
                    <div style={{ fontSize: 11, color: 'rgba(0,0,0,0.35)', marginTop: 4 }}>
                      {item.extra}
                    </div>
                  </div>
                )
              })}
            </div>

            <Divider />

            <Row gutter={[24, 16]}>
              <Col xs={24} sm={12}>
                <Card size="small">
                  <Statistic
                    title="BPND 结合潜力 (k₃/k₄)"
                    value={params['BPND']?.value}
                    precision={4}
                    valueStyle={{ color: bpndStatus > -1 ? '#52c41a' : bpndStatus > -2 ? '#faad14' : '#ff4d4f' }}
                    suffix={bpndTag}
                  />
                </Card>
              </Col>
              <Col xs={24} sm={12}>
                <Card size="small">
                  <Statistic
                    title="R² 拟合优度"
                    value={params['R²']?.value}
                    precision={4}
                    valueStyle={{
                      color: (params['R²']?.value || 0) >= 0.9
                        ? '#52c41a'
                        : (params['R²']?.value || 0) >= 0.8
                          ? '#faad14'
                          : '#ff4d4f'
                    }}
                    suffix={
                      <Tag color={(params['R²']?.value || 0) >= 0.9 ? 'success' : (params['R²']?.value || 0) >= 0.8 ? 'warning' : 'error'}>
                        {(params['R²']?.value || 0) >= 0.9 ? '优秀' : (params['R²']?.value || 0) >= 0.8 ? '良好' : '需注意'}
                      </Tag>
                    }
                  />
                </Card>
              </Col>
            </Row>
          </Card>

          <Card
            bordered={false}
            title={<span className="card-title">📈 TAC曲线与模型拟合</span>}
            style={{ marginBottom: 24 }}
          >
            {chartData.length > 0 ? (
              <div className="tac-chart-container" style={{ height: 360 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 10, right: 30, left: 10, bottom: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                    <XAxis
                      dataKey="time"
                      label={{ value: '时间 (分钟)', position: 'bottom', offset: 0 }}
                    />
                    <YAxis
                      label={{ value: '放射性浓度', angle: -90, position: 'insideLeft' }}
                    />
                    <RTooltip
                      formatter={(value, name) => [Number(value).toFixed(3), name]}
                      labelFormatter={(v) => `时间: ${v} min`}
                    />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="观测纹状体"
                      stroke="#1677ff"
                      strokeWidth={2}
                      dot={{ r: 4 }}
                      activeDot={{ r: 6 }}
                    />
                    <Line
                      type="monotone"
                      dataKey="拟合曲线"
                      stroke="#ff4d4f"
                      strokeWidth={2.5}
                      dot={false}
                      strokeDasharray="0"
                    />
                    <Line
                      type="monotone"
                      dataKey="参考区域"
                      stroke="#52c41a"
                      strokeWidth={1.5}
                      dot={{ r: 3 }}
                      strokeDasharray="5 5"
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <Empty description="TAC曲线数据不可用" />
            )}
            <div style={{ marginTop: 12, fontSize: 12, color: 'rgba(0,0,0,0.55)' }}>
              🔵 观测纹状体TAC · 🔴 2TCM模型拟合曲线 · 🟢 小脑参考区域TAC
            </div>
          </Card>

          <Row gutter={[24, 16]} style={{ marginBottom: 24 }}>
            <Col xs={24} lg={12}>
              <Card
                bordered={false}
                title={<span className="card-title">📉 Z-score 与参考人群比较</span>}
              >
                {zscoreData.length > 0 ? (
                  <div style={{ padding: '16px 0' }}>
                    {zscoreData.map((item, idx) => {
                      const v = Number(item.value)
                      let pct = 50 + (v / 4) * 50
                      pct = Math.max(0, Math.min(100, pct))
                      let color = '#52c41a'
                      if (v <= -2.5) color = '#ff4d4f'
                      else if (v <= -2.0) color = '#fa8c16'
                      else if (v <= -1.0) color = '#faad14'

                      return (
                        <div key={item.name} className="zscore-bar">
                          <div className="zscore-label">{item.name}</div>
                          <div className="zscore-track">
                            <div
                              className="zscore-marker"
                              style={{
                                left: `${pct}%`,
                                background: color,
                              }}
                              title={`Z = ${v}`}
                            />
                          </div>
                          <div
                            className="zscore-value"
                            style={{ color }}
                          >
                            Z = {v}
                          </div>
                        </div>
                      )
                    })}
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'rgba(0,0,0,0.45)', marginTop: 8 }}>
                      <span>-3σ 显著异常</span>
                      <span>-2.5σ</span>
                      <span>-2σ 中度</span>
                      <span>-1σ 轻度</span>
                      <span>均值</span>
                      <span>+3σ</span>
                    </div>
                  </div>
                ) : (
                  <Empty description="Z-score 数据不可用" />
                )}
              </Card>
            </Col>
            <Col xs={24} lg={12}>
              <Card
                bordered={false}
                title={<span className="card-title">🩺 综合诊断评估</span>}
              >
                <div style={{
                  padding: 20,
                  borderRadius: 8,
                  background: diagnostic?.summary?.bpnd_level?.includes('正常') ? '#f6ffed'
                    : diagnostic?.summary?.bpnd_level?.includes('轻度') ? '#fffbe6'
                    : '#fff2f0',
                  border: `1px solid ${diagnostic?.summary?.bpnd_level?.includes('正常') ? '#b7eb8f'
                    : diagnostic?.summary?.bpnd_level?.includes('轻度') ? '#ffe58f'
                    : '#ffccc7'}`,
                  marginBottom: 16,
                }}>
                  <div style={{ fontSize: 13, color: 'rgba(0,0,0,0.55)', marginBottom: 8 }}>
                    总体评估
                  </div>
                  <div style={{
                    fontSize: 20,
                    fontWeight: 700,
                    color: diagnostic?.summary?.bpnd_level?.includes('正常') ? '#52c41a'
                      : diagnostic?.summary?.bpnd_level?.includes('轻度') ? '#faad14'
                      : '#ff4d4f',
                    marginBottom: 8,
                  }}>
                    {diagnostic?.summary?.overall_assessment || '评估中...'}
                  </div>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    <span className={`diagnosis-tag ${diagnostic?.summary?.bpnd_level?.includes('正常') ? 'tag-success'
                      : diagnostic?.summary?.bpnd_level?.includes('轻度') ? 'tag-warning' : 'tag-danger'}`}>
                      BPND: {diagnostic?.summary?.bpnd_level}
                    </span>
                    <span className={`diagnosis-tag ${diagnostic?.summary?.r2_quality === '优秀' ? 'tag-success'
                      : diagnostic?.summary?.r2_quality === '良好' ? 'tag-info'
                      : diagnostic?.summary?.r2_quality === '可接受' ? 'tag-warning' : 'tag-danger'}`}>
                      拟合度: {diagnostic?.summary?.r2_quality}
                    </span>
                  </div>
                </div>

                <Divider style={{ margin: '16px 0' }} orientation="left">临床建议</Divider>
                <div className="recommendation-list">
                  {recommendations.length === 0 ? (
                    <Empty description="暂无建议" image={Empty.PRESENTED_IMAGE_SIMPLE} />
                  ) : (
                    recommendations.map((rec, idx) => {
                      const cls = rec.level === 'success' ? 'rec-success'
                        : rec.level === 'warning' ? 'rec-warning'
                        : rec.level === 'danger' ? 'rec-danger' : 'rec-info'
                      const icon = rec.level === 'success' ? '✅'
                        : rec.level === 'warning' ? '⚠️'
                        : rec.level === 'danger' ? '🔴' : 'ℹ️'
                      return (
                        <div key={idx} className={`recommendation-item ${cls}`}>
                          <div className="rec-icon">{icon}</div>
                          <div className="rec-content">{rec.content}</div>
                        </div>
                      )
                    })
                  )}
                </div>
              </Card>
            </Col>
          </Row>

          <Card
            bordered={false}
            title={<span className="card-title">🧬 模型拟合细节</span>}
          >
            <Descriptions column={{ xs: 1, sm: 2, md: 3 }} size="small" bordered>
              <Descriptions.Item label="拟合算法">
                Levenberg-Marquardt + PyTorch AutoGrad
              </Descriptions.Item>
              <Descriptions.Item label="多起点策略">
                {task.kinetic_result?.model_params_json?.multistart ? '启用 (8起点)' : '未启用'}
              </Descriptions.Item>
              <Descriptions.Item label="收敛">
                {task.kinetic_result?.model_params_json?.converged ? (
                  <Tag color="success">是</Tag>
                ) : (
                  <Tag color="warning">未完全收敛</Tag>
                )}
              </Descriptions.Item>
              <Descriptions.Item label="迭代次数">
                {task.kinetic_result?.model_params_json?.n_iterations || '-'}
              </Descriptions.Item>
              <Descriptions.Item label="残差范数">
                {task.kinetic_result?.model_params_json?.residual_norm?.toFixed?.(4) || '-'}
              </Descriptions.Item>
              <Descriptions.Item label="帧数">
                {diagnostic?.summary?.tac_data?.num_frames || '-'} 帧
              </Descriptions.Item>
            </Descriptions>

            <Divider />
            <Alert
              type="info"
              showIcon
              icon={<InfoCircleOutlined />}
              message="关于诊断报告"
              description="本分析结果由动力学模型自动计算生成，仅作为临床参考。最终诊断请由经验丰富的专科医师结合临床症状综合判断。完整结果请下载PDF报告存档。"
              action={
                <Button size="small" type="primary" onClick={handleDownload}>
                  <FileTextOutlined /> 下载PDF
                </Button>
              }
            />
          </Card>
        </>
      )}

      {task.status === 'PROCESSING' && (
        <Card bordered={false}>
          <div className="loading-placeholder">
            <div className="loading-spinner">
              <SyncOutlined />
            </div>
            <h3 style={{ color: '#1677ff', marginBottom: 8 }}>正在分析中...</h3>
            <p>预计还需要 30秒 - 3分钟完成</p>
            <p style={{ fontSize: 12, marginTop: 8, color: 'rgba(0,0,0,0.45)' }}>
              <ExperimentOutlined /> 正在执行: {PROCESS_STEPS[currentStep] || '准备中'}
            </p>
          </div>
        </Card>
      )}
    </div>
  )
}
