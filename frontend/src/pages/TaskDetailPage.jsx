import React, { useEffect, useState, useRef } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import {
  Card, Row, Col, Descriptions, Tag, Button, Spin, Alert, Progress,
  Tabs, Statistic, Divider, Space, Empty, message, Tooltip, Popconfirm,
  Table, Select,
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
  RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar,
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
  '模型拟合计算',
  '生成报告',
]

const MODEL_LABELS = {
  AUTO: '自动选择',
  '2TCM': '两组织房室模型 (2TCM)',
  SRTM: '简化参考组织模型 (SRTM)',
  BOTH: '双模型对比分析',
}

export default function TaskDetailPage() {
  const { taskId } = useParams()
  const navigate = useNavigate()
  const [task, setTask] = useState(null)
  const [diagnostic, setDiagnostic] = useState(null)
  const [loading, setLoading] = useState(true)
  const [diagnosticLoading, setDiagnosticLoading] = useState(false)
  const [regionResults, setRegionResults] = useState([])
  const [activeTab, setActiveTab] = useState('overview')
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
        if (res.data.region_results && res.data.region_results.length > 0) {
          setRegionResults(res.data.region_results)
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
              <Descriptions.Item label="分析模型">{task.model_type_display || MODEL_LABELS[task.model_type] || '-'}</Descriptions.Item>
              <Descriptions.Item label="多脑区分析">{task.multi_region ? '已启用' : '未启用'}</Descriptions.Item>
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
              percent={task.status === 'PROCESSING' ? (task.progress_percent || 0) : Math.min(100, Math.round(currentStep / 4 * 100))}
              status={task.status === 'FAILED' ? 'exception' : 'active'}
              strokeColor={{
                '0%': '#108ee9',
                '100%': '#87d068',
              }}
            />
            {task.status === 'PROCESSING' && task.progress_message && (
              <div style={{ textAlign: 'center', marginTop: 8, fontSize: 13, color: '#1677ff' }}>
                <SyncOutlined spin /> {task.progress_message}
              </div>
            )}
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
        <Card
          bordered={false}
          style={{ marginBottom: 24 }}
          bodyStyle={{ padding: 0 }}
        >
          <Tabs
            activeKey={activeTab}
            onChange={setActiveTab}
            type="card"
            items={[
              {
                key: 'overview',
                label: '📊 参数总览',
              },
              {
                key: 'fitting',
                label: '📈 拟合曲线',
              },
              {
                key: 'comparison',
                label: '⚖️ 模型对比',
                disabled: !task.kinetic_result?.model_comparison_json?.values,
              },
              {
                key: 'regions',
                label: '🧠 多脑区分析',
                disabled: !task.multi_region || regionResults.length === 0,
              },
              {
                key: 'zscore',
                label: '📉 Z-score',
              },
              {
                key: 'details',
                label: '🔬 详细信息',
              },
            ]}
            style={{ marginBottom: 0 }}
          />

          <div style={{ padding: 24 }}>
            {activeTab === 'overview' && (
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
            )}

            {activeTab === 'fitting' && (
              <div className="tac-chart-container" style={{ height: 400 }}>
                {chartData.length > 0 ? (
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
                ) : (
                  <Empty description="TAC曲线数据不可用" />
                )}
                <div style={{ marginTop: 12, fontSize: 12, color: 'rgba(0,0,0,0.55)', textAlign: 'center' }}>
                  🔵 观测纹状体TAC · 🔴 模型拟合曲线 · 🟢 小脑参考区域TAC
                </div>
              </div>
            )}

            {activeTab === 'comparison' && (
              <ModelComparisonSection kineticResult={task.kinetic_result} />
            )}

            {activeTab === 'regions' && (
              <MultiRegionSection
                regionResults={regionResults}
                heatmapData={task.kinetic_result?.heatmap_data_json}
              />
            )}

            {activeTab === 'zscore' && (
              <ZScoreSection
                zscoreData={zscoreData}
                recommendations={recommendations}
                diagnostic={diagnostic}
              />
            )}

            {activeTab === 'details' && (
              <DetailsSection kineticResult={task.kinetic_result} diagnostic={diagnostic} />
            )}
          </div>
        </Card>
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

function ModelComparisonSection({ kineticResult }) {
  const comparison = kineticResult?.model_comparison_json || {}
  const values = comparison.values || {}
  const weights = comparison.akaike_weights || {}
  const deltas = comparison.delta || {}

  const chartData = [
    { name: 'AICc', '2TCM': values['2TCM']?.aicc || 0, SRTM: values.SRTM?.aicc || 0 },
    { name: 'R²', '2TCM': values['2TCM']?.r_squared || 0, SRTM: values.SRTM?.r_squared || 0 },
  ]

  const weightData = Object.entries(weights).map(([model, weight]) => ({
    model,
    weight: Number(weight) * 100,
  }))

  const getAICcColor = (model) => {
    if (!deltas[model] === 0) return '#52c41a'
    return '#faad14'
  }

  return (
    <div>
      <Alert
        type={comparison.recommended === '2TCM' ? 'info' : 'success'}
        showIcon
        message={`推荐模型: ${comparison.recommended === '2TCM' ? '两组织房室模型 (2TCM)' : '简化参考组织模型 (SRTM)'}`}
        description={comparison.reason || '基于AICc准则自动选择最优模型'}
        style={{ marginBottom: 24 }}
      />

      <Row gutter={[24, 16]}>
        <Col xs={24} md={14}>
          <Card title="信息准则与拟合优度对比" size="small">
            <div style={{ height: 280 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis type="number" />
                  <YAxis dataKey="name" type="category" width={60} />
                  <RTooltip />
                  <Legend />
                  <Bar dataKey="2TCM" fill="#1677ff" name="2TCM" />
                  <Bar dataKey="SRTM" fill="#52c41a" name="SRTM" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </Col>
        <Col xs={24} md={10}>
          <Card title="Akaike 权重 (相对概率)" size="small">
            <div style={{ height: 280 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={weightData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="model" />
                  <YAxis label={{ value: '概率 (%)', angle: -90, position: 'insideLeft' }} />
                  <RTooltip formatter={(value) => [`${Number(value).toFixed(2)}%`, 'Akaike权重']} />
                  <Bar dataKey="weight" fill="#fa8c16">
                    {weightData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={index === 0 ? '#1677ff' : '#52c41a'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </Col>
      </Row>

      <Divider />

      <Card title="详细对比表" size="small" style={{ marginTop: 16 }}>
        <Table
          size="small"
          pagination={false}
          dataSource={[
            {
              model: '2TCM',
              label: '两组织房室模型',
              params: 5,
              aic: values['2TCM']?.aic?.toFixed(2) || '-',
              aicc: values['2TCM']?.aicc?.toFixed(2) || '-',
              bic: values['2TCM']?.bic?.toFixed(2) || '-',
              r2: values['2TCM']?.r_squared?.toFixed(4) || '-',
              delta: deltas['2TCM']?.toFixed(2) || '-',
              weight: weights['2TCM'] ? `${(weights['2TCM'] * 100).toFixed(2)}%` : '-',
            },
            {
              model: 'SRTM',
              label: '简化参考组织模型',
              params: 3,
              aic: values.SRTM?.aic?.toFixed(2) || '-',
              aicc: values.SRTM?.aicc?.toFixed(2) || '-',
              bic: values.SRTM?.bic?.toFixed(2) || '-',
              r2: values.SRTM?.r_squared?.toFixed(4) || '-',
              delta: deltas.SRTM?.toFixed(2) || '-',
              weight: weights.SRTM ? `${(weights.SRTM * 100).toFixed(2)}%` : '-',
            },
          ]}
          columns={[
            { title: '模型', dataIndex: 'label', key: 'label' },
            { title: '参数数', dataIndex: 'params', key: 'params', width: 80 },
            { title: 'AIC', dataIndex: 'aic', key: 'aic' },
            { title: 'AICc', dataIndex: 'aicc', key: 'aicc' },
            { title: 'BIC', dataIndex: 'bic', key: 'bic' },
            { title: 'R²', dataIndex: 'r2', key: 'r2' },
            { title: 'ΔAICc', dataIndex: 'delta', key: 'delta' },
            { title: 'Akaike权重', dataIndex: 'weight', key: 'weight' },
          ]}
          rowClassName={(record) =>
            record.model === comparison.recommended ? 'table-row-highlight' : ''
          }
        />
      </Card>

      <Alert
        type="info"
        showIcon
        message="关于模型选择说明"
        description={
          <div>
            <p style={{ margin: '4px 0' }}><strong>AICc (修正赤池信息准则</strong>：权衡拟合优度与模型复杂度，值越小越好。</p>
            <p style={{ margin: '4px 0' }}><strong>Akaike 权重</strong>：模型为最优的相对概率，范围0-100%。</p>
            <p style={{ margin: '4px 0' }}>
              <strong>建议</strong>：SRTM无需动脉输入函数，临床更实用；2TCM参数更丰富但需动脉采血。
            </p>
          </div>
        }
        style={{ marginTop: 16 }}
      />
    </div>
  )
}

function MultiRegionSection({ regionResults = [], heatmapData }) {
  const [selectedModel, setSelectedModel] = useState('SRTM')
  const [selectedParam, setSelectedParam] = useState('bpnd')

  const srtmResults = regionResults.filter(r => r.model_type === 'SRTM')
  const tcmResults = regionResults.filter(r => r.model_type === '2TCM')

  const displayResults = selectedModel === 'SRTM' ? srtmResults : tcmResults

  const paramOptions = [
    { value: 'bpnd', label: 'BPND (结合潜力)' },
    { value: 'r_squared', label: 'R² (拟合优度)' },
    { value: 'bpnd_zscore', label: 'BPND Z-score' },
    ...(selectedModel === 'SRTM'
      ? [
          { value: 'r1', label: 'R₁ (相对血流)' },
          { value: 'k2a', label: 'k₂a' },
        ]
      : [
          { value: 'k1', label: 'K₁' },
          { value: 'k2', label: 'k₂' },
          { value: 'k3', label: 'k₃' },
          { value: 'k4', label: 'k₄' },
        ]),
  ]

  const chartData = displayResults
    .filter(r => r[selectedParam] != null)
    .map(r => ({
      region: r.region_label || r.region_name,
      value: Number(r[selectedParam]),
      zscore: r.bpnd_zscore,
    }))
    .sort((a, b) => b.value - a.value)

  const getBarColor = (value, param) => {
    if (param === 'bpnd_zscore') {
      if (value > -1) return '#52c41a'
      if (value > -2) return '#faad14'
      return '#ff4d4f'
    }
    if (param === 'r_squared') {
      if (value >= 0.9) return '#52c41a'
      if (value >= 0.8) return '#faad14'
      return '#ff4d4f'
    }
    return '#1677ff'
  }

  const columns = [
    {
      title: '脑区',
      dataIndex: 'region_label',
      key: 'region_label',
      render: (_, record) => record.region_label || record.region_name,
      sorter: (a, b) => (a.region_label || a.region_name).localeCompare(b.region_label || b.region_name),
    },
    {
      title: '模型',
      dataIndex: 'model_type',
      key: 'model_type',
      width: 80,
      filters: [
        { text: 'SRTM', value: 'SRTM' },
        { text: '2TCM', value: '2TCM' },
      ],
      onFilter: (value, record) => record.model_type === value,
    },
    {
      title: 'BPND',
      dataIndex: 'bpnd',
      key: 'bpnd',
      width: 100,
      render: (v) => v != null ? Number(v).toFixed(4) : '-',
      sorter: (a, b) => (a.bpnd || 0) - (b.bpnd || 0),
    },
    {
      title: 'R²',
      dataIndex: 'r_squared',
      key: 'r_squared',
      width: 100,
      render: (v) => v != null ? Number(v).toFixed(4) : '-',
      sorter: (a, b) => (a.r_squared || 0) - (b.r_squared || 0),
    },
    {
      title: 'BPND Z-score',
      dataIndex: 'bpnd_zscore',
      key: 'bpnd_zscore',
      width: 120,
      render: (v) => {
        if (v == null) return '-'
        const color = v > -1 ? '#52c41a' : v > -2 ? '#faad14' : '#ff4d4f'
        return <span style={{ color, fontWeight: 600 }}>{Number(v).toFixed(2)}</span>
      },
      sorter: (a, b) => (a.bpnd_zscore || 0) - (b.bpnd_zscore || 0),
    },
    ...(selectedModel === 'SRTM' ? [
      {
        title: 'R₁',
        dataIndex: 'r1',
        key: 'r1',
        width: 100,
        render: (v) => v != null ? Number(v).toFixed(4) : '-',
      },
      {
        title: 'k₂a',
        dataIndex: 'k2a',
        key: 'k2a',
        width: 100,
        render: (v) => v != null ? Number(v).toFixed(4) : '-',
      },
    ] : [
      {
        title: 'K₁',
        dataIndex: 'k1',
        key: 'k1',
        width: 100,
        render: (v) => v != null ? Number(v).toFixed(4) : '-',
      },
      {
        title: 'k₂',
        dataIndex: 'k2',
        key: 'k2',
        width: 100,
        render: (v) => v != null ? Number(v).toFixed(4) : '-',
      },
    ]),
    {
      title: 'AICc',
      dataIndex: 'aicc',
      key: 'aicc',
      width: 100,
      render: (v) => v != null ? Number(v).toFixed(2) : '-',
    },
  ]

  return (
    <div>
      <Row gutter={[16, 16]} style={{ marginBottom: 16 }}>
        <Col xs={24} sm={12} md={6}>
          <div className="stat-card">
            <div className="stat-label">分析脑区数</div>
            <div className="stat-value">{displayResults.length}</div>
          </div>
        </Col>
        <Col xs={24} sm={12} md={6}>
          <div className="stat-card">
            <div className="stat-label">平均 BPND</div>
            <div className="stat-value">
              {displayResults.length > 0
                ? (displayResults.reduce((s, r) => s + (r.bpnd || 0), 0) / displayResults.length).toFixed(4)
                : '-'}
            </div>
          </div>
        </Col>
        <Col xs={24} sm={12} md={6}>
          <Select
            value={selectedModel}
            onChange={setSelectedModel}
            style={{ width: '100%' }}
            size="large"
          >
            <Select.Option value="SRTM">SRTM 模型</Select.Option>
            <Select.Option value="2TCM">2TCM 模型</Select.Option>
          </Select>
        </Col>
        <Col xs={24} sm={12} md={6}>
          <Select
            value={selectedParam}
            onChange={setSelectedParam}
            style={{ width: '100%' }}
            size="large"
          >
            {paramOptions.map(opt => (
              <Select.Option key={opt.value} value={opt.value}>{opt.label}</Select.Option>
            ))}
          </Select>
        </Col>
      </Row>

      <Card title="🧠 脑区参数热图" size="small" style={{ marginBottom: 16 }}>
        {chartData.length > 0 ? (
          <div style={{ height: Math.max(300, displayResults.length * 32) }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} layout="vertical" margin={{ left: 20, right: 30 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" />
                <YAxis dataKey="region" type="category" width={120} />
                <RTooltip
                  formatter={(value) => [Number(value).toFixed(4), selectedParam}
                />
                <Bar dataKey="value" name={paramOptions.find(p => p.value === selectedParam)?.label}>
                  {chartData.map((entry, index) => (
                    <Cell
                      key={`cell-${index}`}
                      fill={getBarColor(entry.value, selectedParam)}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
            <Empty description="暂无脑区数据" />
          )}
      </Card>

      <Card title="📋 交互式参数表格" size="small">
        <Table
          size="small"
          dataSource={regionResults}
          columns={columns}
          rowKey="id"
          pagination={{ pageSize: 10, showSizeChanger: true }}
          scroll={{ x: 800 }}
        />
      </Card>
    </div>
  )
}

function ZScoreSection({ zscoreData, recommendations, diagnostic }) {
  return (
    <Row gutter={[24, 16]}>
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
  )
}

function DetailsSection({ kineticResult, diagnostic }) {
  return (
    <div>
      <Descriptions column={{ xs: 1, sm: 2, md: 3 }} size="small" bordered>
        <Descriptions.Item label="拟合算法">
          Levenberg-Marquardt 非线性最小二乘
        </Descriptions.Item>
        <Descriptions.Item label="使用模型">
          {kineticResult?.model_type || '-'}
        </Descriptions.Item>
        <Descriptions.Item label="推荐模型">
          {kineticResult?.recommended_model || '-'}
        </Descriptions.Item>
        <Descriptions.Item label="多起点策略">
          {kineticResult?.model_params_json?.multistart ? '启用 (8起点)' : '未启用'}
        </Descriptions.Item>
        <Descriptions.Item label="收敛状态">
          {kineticResult?.model_params_json?.converged ? (
            <Tag color="success">收敛</Tag>
          ) : (
            <Tag color="warning">未完全收敛</Tag>
          )}
        </Descriptions.Item>
        <Descriptions.Item label="迭代次数">
          {kineticResult?.model_params_json?.n_iterations || '-'}
        </Descriptions.Item>
        <Descriptions.Item label="残差范数">
          {kineticResult?.model_params_json?.residual_norm?.toFixed?.(4) || '-'}
        </Descriptions.Item>
        <Descriptions.Item label="时间帧数">
          {diagnostic?.summary?.tac_data?.num_frames || '-'} 帧
        </Descriptions.Item>
        <Descriptions.Item label="AIC">
          {kineticResult?.aic?.toFixed(2) || '-'}
        </Descriptions.Item>
        <Descriptions.Item label="AICc">
          {kineticResult?.aicc?.toFixed(2) || '-'}
        </Descriptions.Item>
        <Descriptions.Item label="BIC">
          {kineticResult?.bic?.toFixed(2) || '-'}
        </Descriptions.Item>
      </Descriptions>

      <Divider />

      <Alert
        type="info"
        showIcon
        icon={<InfoCircleOutlined />}
        message="关于诊断报告"
        description="本分析结果由动力学模型自动计算生成，仅作为临床参考。最终诊断请由经验丰富的专科医师结合临床症状综合判断。完整结果请下载PDF报告存档。"
      />
    </div>
  )
}

export default TaskDetailPage
