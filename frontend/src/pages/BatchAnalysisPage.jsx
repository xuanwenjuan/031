import React, { useState, useEffect, useRef } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import {
  Card, Row, Col, Button, Upload, Form, Input, Select, Checkbox,
  Table, Tag, Progress, Space, Alert, Modal, message, Divider,
  Statistic, Empty, Spin, Descriptions,
} from 'antd'
import {
  UploadOutlined,
  InboxOutlined,
  ArrowLeftOutlined,
  ReloadOutlined,
  FileTextOutlined,
  ExperimentOutlined,
  BarChartOutlined,
  TableOutlined,
  SyncOutlined,
} from '@ant-design/icons'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RTooltip,
  Legend, ResponsiveContainer, Cell,
} from 'recharts'
import { petApi } from '../services/api.js'
import dayjs from 'dayjs'

const { Dragger } = Upload
const { Option } = Select
const { TextArea } = Input

const TRACER_OPTIONS = [
  { value: 'FDOPA', label: '18F-FDOPA (多巴胺合成示踪剂)' },
  { value: 'CFT', label: '11C-CFT (多巴胺转运体示踪剂)' },
  { value: 'DTBZ', label: '11C-DTBZ (囊泡单胺转运体示踪剂)' },
  { value: 'RACLOPRIDE', label: '11C-Raclopride (D2受体示踪剂)' },
  { value: 'OTHER', label: '其他示踪剂' },
]

const MODEL_OPTIONS = [
  { value: 'AUTO', label: '自动选择 (AICc推荐)' },
  { value: '2TCM', label: '两组织房室模型 (2TCM)' },
  { value: 'SRTM', label: '简化参考组织模型 (SRTM)' },
  { value: 'BOTH', label: '双模型对比分析' },
]

const STATUS_MAP = {
  PENDING: { color: 'default', label: '等待中' },
  PROCESSING: { color: 'blue', label: '处理中' },
  COMPLETED: { color: 'green', label: '已完成' },
  PARTIAL: { color: 'orange', label: '部分完成' },
  FAILED: { color: 'red', label: '失败' },
}

export default function BatchAnalysisPage() {
  const navigate = useNavigate()
  const { batchId } = useParams()
  const [form] = Form.useForm()
  const [viewMode, setViewMode] = useState(batchId ? 'detail' : 'list')
  const [batchList, setBatchList] = useState([])
  const [batchDetail, setBatchDetail] = useState(null)
  const [loading, setLoading] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  const [fileList, setFileList] = useState([])
  const [useSynthetic, setUseSynthetic] = useState(false)
  const [syntheticCount, setSyntheticCount] = useState(3)
  const [activeTab, setActiveTab] = useState('tasks')
  const pollRef = useRef(null)

  useEffect(() => {
    if (viewMode === 'list') {
      loadBatchList()
    } else if (batchId) {
      loadBatchDetail()
    }
  }, [viewMode, batchId])

  useEffect(() => {
    if (viewMode === 'detail' && batchDetail) {
      const needsPolling = ['PENDING', 'PROCESSING'].includes(batchDetail.status)
      if (needsPolling) {
        pollRef.current = setInterval(() => {
          loadBatchDetail()
        }, 5000)
      }
    }
    return () => {
      if (pollRef.current) clearInterval(pollRef.current)
    }
  }, [viewMode, batchDetail?.status])

  const loadBatchList = async () => {
    try {
      setLoading(true)
      const res = await petApi.listBatchTasks()
      setBatchList(res.data.results || res.data || [])
    } catch (e) {
      message.error('加载批量任务列表失败')
    } finally {
      setLoading(false)
    }
  }

  const loadBatchDetail = async () => {
    try {
      const res = await petApi.getBatchTask(batchId)
      setBatchDetail(res.data)
    } catch (e) {
      message.error('加载批量任务详情失败')
    }
  }

  const handleFileChange = ({ fileList: newFileList }) => {
    setFileList(newFileList)
  }

  const handleCreateBatch = async () => {
    try {
      await form.validateFields()
    } catch {
      message.warning('请正确填写必填项')
      return
    }

    if (!useSynthetic && fileList.length === 0) {
      message.warning('请上传NIfTI文件，或勾选使用测试数据')
      return
    }

    setSubmitting(true)
    try {
      const values = form.getFieldsValue()
      const formData = new FormData()

      formData.append('batch_name', values.batch_name || '')
      formData.append('description', values.description || '')
      formData.append('tracer_type', values.tracer_type || 'FDOPA')
      formData.append('model_type', values.model_type || 'AUTO')
      formData.append('multi_region', values.multi_region ? 'true' : 'false')

      if (useSynthetic) {
        formData.append('generate_synthetic_count', syntheticCount)
      } else {
        fileList.forEach(file => {
          if (file.originFileObj) {
            formData.append('nifti_files', file.originFileObj)
          }
        })
      }

      const res = await petApi.createBatchTask(formData)
      message.success(`批量任务创建成功！共 ${res.data.task_count} 个任务`)

      if (res.data.batch_id) {
        navigate(`/batch/${res.data.batch_id}`)
        setViewMode('detail')
      }
    } catch (e) {
      console.error(e)
      message.error(e.response?.data?.error || '创建批量任务失败')
    } finally {
      setSubmitting(false)
    }
  }

  const handleViewDetail = (id) => {
    navigate(`/tasks/${id}`)
  }

  const handleRetry = async () => {
    try {
      await petApi.retryBatchTask(batchId)
      message.success('已重新提交失败任务')
      loadBatchDetail()
    } catch (e) {
      message.error(e.response?.data?.error || '重试失败')
    }
  }

  const getProgress = () => {
    if (!batchDetail || !batchDetail.total_tasks) return 0
    return Math.round(((batchDetail.completed_tasks || 0) + (batchDetail.failed_tasks || 0)) / batchDetail.total_tasks * 100)
  }

  const columns = [
    {
      title: '任务名称',
      dataIndex: 'name',
      key: 'name',
      render: (_, record) => (
        <a onClick={() => navigate(`/batch/${record.id}`)}>
          {record.name || `批量任务 ${record.id.slice(0, 8)}`}
        </a>
      ),
    },
    {
      title: '状态',
      dataIndex: 'status',
      key: 'status',
      width: 100,
      render: (status) => {
        const info = STATUS_MAP[status] || STATUS_MAP.PENDING
        return <Tag color={info.color}>{info.label}</Tag>
      },
    },
    {
      title: '任务数',
      dataIndex: 'total_tasks',
      key: 'total_tasks',
      width: 100,
      render: (v, record) => `${record.completed_tasks || 0}/${v || 0}`,
    },
    {
      title: '示踪剂',
      dataIndex: 'tracer_display',
      key: 'tracer_display',
      width: 120,
    },
    {
      title: '模型',
      dataIndex: 'model_type',
      key: 'model_type',
      width: 120,
      render: (v) => MODEL_OPTIONS.find(o => o.value === v)?.label || v,
    },
    {
      title: '创建时间',
      dataIndex: 'created_at',
      key: 'created_at',
      width: 160,
      render: (v) => dayjs(v).format('YYYY-MM-DD HH:mm:ss'),
      sorter: (a, b) => new Date(a.created_at) - new Date(b.created_at),
    },
  ]

  const taskColumns = [
    {
      title: '任务ID',
      dataIndex: 'id',
      key: 'id',
      render: (id) => <code>{id.slice(0, 8)}...</code>,
    },
    {
      title: '状态',
      dataIndex: 'status',
      key: 'status',
      width: 100,
      render: (status) => {
        const map = {
          PENDING: { color: 'default', label: '等待中' },
          UPLOADED: { color: 'cyan', label: '已上传' },
          PROCESSING: { color: 'blue', label: '处理中' },
          COMPLETED: { color: 'green', label: '已完成' },
          FAILED: { color: 'red', label: '失败' },
        }
        const info = map[status] || map.PENDING
        return <Tag color={info.color}>{info.label}</Tag>
      },
    },
    {
      title: 'BPND',
      dataIndex: 'bpnd',
      key: 'bpnd',
      width: 120,
      render: (v) => v != null ? Number(v).toFixed(4) : '-',
    },
    {
      title: 'R²',
      dataIndex: 'r_squared',
      key: 'r_squared',
      width: 100,
      render: (v) => v != null ? Number(v).toFixed(4) : '-',
    },
    {
      title: '推荐模型',
      dataIndex: 'recommended_model',
      key: 'recommended_model',
      width: 120,
      render: (v) => v || '-',
    },
    {
      title: '创建时间',
      dataIndex: 'created_at',
      key: 'created_at',
      width: 160,
      render: (v) => dayjs(v).format('MM-DD HH:mm:ss'),
    },
    {
      title: '操作',
      key: 'action',
      width: 100,
      render: (_, record) => (
        <Button type="link" size="small" onClick={() => handleViewDetail(record.id)}>
          查看详情
        </Button>
      ),
    },
  ]

  if (viewMode === 'list' && !batchId) {
    return (
      <div>
        <div className="page-header">
          <h1 className="page-title">📊 批量分析</h1>
          <Space>
            <Button icon={<ReloadOutlined />} onClick={loadBatchList}>刷新</Button>
            <Button type="primary" icon={<UploadOutlined />} onClick={() => setViewMode('create')}>
              新建批量任务
            </Button>
          </Space>
        </div>

        {viewMode === 'create' ? (
          <Card bordered={false}>
            <h3 style={{ marginBottom: 16 }}>新建批量分析任务</h3>

            <Form form={form} layout="vertical">
              <Row gutter={24}>
                <Col xs={24} md={12}>
                  <Form.Item
                    label="批量任务名称"
                    name="batch_name"
                  >
                    <Input placeholder="例如：帕金森患者队列分析" />
                  </Form.Item>
                </Col>
                <Col xs={24} md={12}>
                  <Form.Item
                    label="示踪剂类型"
                    name="tracer_type"
                    initialValue="FDOPA"
                  >
                    <Select>
                      {TRACER_OPTIONS.map(opt => (
                        <Option key={opt.value} value={opt.value}>{opt.label}</Option>
                      ))}
                    </Select>
                  </Form.Item>
                </Col>
                <Col xs={24} md={12}>
                  <Form.Item
                    label="动力学模型"
                    name="model_type"
                    initialValue="AUTO"
                  >
                    <Select>
                      {MODEL_OPTIONS.map(opt => (
                        <Option key={opt.value} value={opt.value}>{opt.label}</Option>
                      ))}
                    </Select>
                  </Form.Item>
                </Col>
                <Col xs={24}>
                  <Form.Item
                    name="multi_region"
                    initialValue={true}
                    valuePropName="checked"
                  >
                    <Checkbox>
                      <strong>启用多脑区分析</strong>（生成各脑区参数对比热图）
                    </Checkbox>
                  </Form.Item>
                </Col>
                <Col xs={24}>
                  <Form.Item
                    label="任务描述"
                    name="description"
                  >
                    <TextArea rows={3} placeholder="可选：描述本次批量分析的目的、患者队列信息等" />
                  </Form.Item>
                </Col>
              </Row>

              <Divider />

              <Checkbox
                checked={useSynthetic}
                onChange={(e) => setUseSynthetic(e.target.checked)}
                style={{ marginBottom: 16 }}
              >
                <strong>使用系统生成的测试数据</strong>（无需上传文件，用于演示批量功能）
              </Checkbox>

              {useSynthetic && (
                <Alert
                  type="info"
                  showIcon
                  message="合成数据模式"
                  description={`将生成 ${syntheticCount} 组带有不同程度病变的合成PET数据，用于演示批量分析功能。`}
                  style={{ marginBottom: 16 }}
                />
              )}

              {useSynthetic && (
                <div style={{ marginBottom: 16 }}>
                  <span style={{ marginRight: 12 }}>合成数据数量：</span>
                  <Select value={syntheticCount} onChange={setSyntheticCount} style={{ width: 120 }}>
                    {[2, 3, 5, 10, 15, 20].map(n => (
                      <Option key={n} value={n}>{n} 个</Option>
                    ))}
                  </Select>
                </div>
              )}

              {!useSynthetic && (
                <Dragger
                  multiple
                  accept=".nii,.nii.gz,.hdr"
                  fileList={fileList}
                  onChange={handleFileChange}
                  beforeUpload={() => false}
                  style={{ marginBottom: 16 }}
                >
                  <p className="ant-upload-drag-icon" style={{ fontSize: 48, color: '#1677ff' }}>
                    <InboxOutlined />
                  </p>
                  <p className="ant-upload-text">点击或拖拽多个 NIfTI 文件到此处</p>
                  <p className="ant-upload-hint">
                    支持 .nii, .nii.gz, .hdr 格式，可一次上传多个文件批量分析
                  </p>
                </Dragger>
              )}

              <div style={{ marginTop: 24, display: 'flex', justifyContent: 'space-between' }}>
                <Button onClick={() => setViewMode('list')}>返回列表</Button>
                <Button
                  type="primary"
                  size="large"
                  onClick={handleCreateBatch}
                  loading={submitting}
                  icon={<ExperimentOutlined />}
                >
                  创建批量任务
                </Button>
              </div>
            </Form>
          </Card>
        ) : (
          <Card bordered={false}>
            {loading ? (
              <div style={{ textAlign: 'center', padding: 60 }}>
                <Spin size="large" />
              </div>
            ) : batchList.length > 0 ? (
              <Table
                dataSource={batchList}
                columns={columns}
                rowKey="id"
                pagination={{ pageSize: 10 }}
              />
            ) : (
              <Empty
                description="暂无批量任务"
                image={Empty.PRESENTED_IMAGE_SIMPLE}
              >
                <Button type="primary" icon={<UploadOutlined />} onClick={() => setViewMode('create')}>
                  新建批量任务
                </Button>
              </Empty>
            )}
          </Card>
        )}
      </div>
    )
  }

  if (viewMode === 'detail' || batchId) {
    const statusInfo = STATUS_MAP[batchDetail?.status] || STATUS_MAP.PENDING
    const tasks = batchDetail?.tasks || []

    return (
      <div>
        <div className="sticky-actions">
          <Space>
            <Button icon={<ArrowLeftOutlined />} onClick={() => {
              setViewMode('list')
              navigate('/batch')
            }}>
              返回列表
            </Button>
            <h1 style={{ display: 'inline', fontSize: 20, fontWeight: 600, margin: 0 }}>
              📊 批量分析 - {batchDetail?.name?.slice?.(0, 12) || batchId?.slice?.(0, 8) || ''}
            </h1>
          </Space>
          <Space style={{ float: 'right' }}>
            <Button icon={<ReloadOutlined />} onClick={loadBatchDetail}>刷新</Button>
            {batchDetail?.status === 'PARTIAL' && (
              <Button type="default" onClick={handleRetry}>重试失败任务</Button>
            )}
            {batchDetail?.status === 'FAILED' && (
              <Button type="primary" onClick={handleRetry}>重新运行</Button>
            )}
          </Space>
        </div>

        {!batchDetail ? (
          <div style={{ textAlign: 'center', padding: 60 }}>
            <Spin size="large" />
          </div>
        ) : (
          <>
            <Card bordered={false} style={{ marginBottom: 24 }}>
              <Row gutter={[24, 16]} align="middle">
                <Col xs={24} md={16}>
                  <Descriptions
                    title="批量任务信息"
                    column={{ xs: 1, sm: 2 }}
                    size="small"
                    bordered
                  >
                    <Descriptions.Item label="任务名称">
                      {batchDetail.name || '-'}
                    </Descriptions.Item>
                    <Descriptions.Item label="状态">
                      <Tag color={statusInfo.color}>{statusInfo.label}</Tag>
                    </Descriptions.Item>
                    <Descriptions.Item label="示踪剂">
                      {batchDetail.tracer_display || batchDetail.tracer_type}
                    </Descriptions.Item>
                    <Descriptions.Item label="模型">
                      {MODEL_OPTIONS.find(o => o.value === batchDetail.model_type)?.label || batchDetail.model_type}
                    </Descriptions.Item>
                    <Descriptions.Item label="多脑区分析">
                      {batchDetail.multi_region ? '已启用' : '未启用'}
                    </Descriptions.Item>
                    <Descriptions.Item label="总任务数">
                      {batchDetail.total_tasks || 0}
                    </Descriptions.Item>
                    <Descriptions.Item label="已完成">
                      <span style={{ color: '#52c41a' }}>{batchDetail.completed_tasks || 0}</span>
                    </Descriptions.Item>
                    <Descriptions.Item label="失败">
                      <span style={{ color: '#ff4d4f' }}>{batchDetail.failed_tasks || 0}</span>
                    </Descriptions.Item>
                    <Descriptions.Item label="创建时间">
                      {dayjs(batchDetail.created_at).format('YYYY-MM-DD HH:mm:ss')}
                    </Descriptions.Item>
                  </Descriptions>
                </Col>
                <Col xs={24} md={8}>
                  <div style={{ textAlign: 'center' }}>
                    <Progress
                      type="dashboard"
                      percent={getProgress()}
                      status={batchDetail.status === 'FAILED' ? 'exception'
                        : batchDetail.status === 'COMPLETED' ? 'success' : 'active'}
                      width={120}
                    />
                    <div style={{ marginTop: 8, fontSize: 13, color: 'rgba(0,0,0,0.65)' }}>
                      处理进度
                    </div>
                  </div>
                </Col>
              </Row>
            </Card>

            <Card
              bordered={false}
              style={{ marginBottom: 24 }}
              bodyStyle={{ padding: 0 }}
            >
              <div style={{ padding: '0 24px', borderBottom: '1px solid #f0f0f0' }}>
                <Tabs
                  activeKey={activeTab}
                  onChange={setActiveTab}
                  type="card"
                  items={[
                    { key: 'tasks', label: '📋 任务列表' },
                    { key: 'comparison', label: '📊 参数对比' },
                    { key: 'heatmap', label: '🔥 热图对比' },
                  ]}
                  style={{ marginBottom: 0 }}
                />
              </div>

              <div style={{ padding: 24 }}>
                {activeTab === 'tasks' && (
                  <Table
                    dataSource={tasks}
                    columns={taskColumns}
                    rowKey="id"
                    pagination={{ pageSize: 10 }}
                    loading={!batchDetail}
                  />
                )}

                {activeTab === 'comparison' && (
                  <BatchComparisonSection tasks={tasks} batchDetail={batchDetail} />
                )}

                {activeTab === 'heatmap' && (
                  <BatchHeatmapSection tasks={tasks} batchDetail={batchDetail} />
                )}
              </div>
            </Card>
          </>
        )}
      </div>
    )
  }

  return null
}

function BatchComparisonSection({ tasks = [], batchDetail }) {
  const completedTasks = tasks.filter(t => t.status === 'COMPLETED')

  const bpndData = completedTasks.map((task, idx) => ({
    name: `任务 ${idx + 1} (${task.id.slice(0, 6)})`,
    bpnd: task.bpnd || 0,
    zscore: task.bpnd_zscore,
  }))

  return (
    <div>
      <Row gutter={[16, 16]} style={{ marginBottom: 24 }}>
        <Col xs={24} sm={8}>
          <div className="stat-card">
            <div className="stat-label">完成任务数</div>
            <div className="stat-value">{completedTasks.length}</div>
          </div>
        </Col>
        <Col xs={24} sm={8}>
          <div className="stat-card">
            <div className="stat-label">平均 BPND</div>
            <div className="stat-value">
              {completedTasks.length > 0
                ? (completedTasks.reduce((s, t) => s + (t.bpnd || 0), 0) / completedTasks.length).toFixed(4)
                : '-'}
            </div>
          </div>
        </Col>
        <Col xs={24} sm={8}>
          <div className="stat-card">
            <div className="stat-label">平均 R²</div>
            <div className="stat-value">
              {completedTasks.length > 0
                ? (completedTasks.reduce((s, t) => s + (t.r_squared || 0), 0) / completedTasks.length).toFixed(4)
                : '-'}
            </div>
          </div>
        </Col>
      </Row>

      {completedTasks.length > 0 ? (
        <Card title="BPND 对比图" size="small">
          <div style={{ height: Math.max(300, completedTasks.length * 32) }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={bpndData} layout="vertical" margin={{ left: 20, right: 30 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" />
                <YAxis dataKey="name" type="category" width={140} />
                <RTooltip formatter={(value) => [Number(value).toFixed(4), 'BPND']} />
                <Bar dataKey="bpnd" name="BPND" fill="#1677ff">
                  {bpndData.map((entry, index) => (
                    <Cell
                      key={`cell-${index}`}
                      fill={entry.bpnd > 0.5 ? '#52c41a' : entry.bpnd > 0.3 ? '#faad14' : '#ff4d4f'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      ) : (
        <Empty description="暂无已完成任务" />
      )}
    </div>
  )
}

function BatchHeatmapSection({ tasks = [], batchDetail }) {
  const completedTasks = tasks.filter(t => t.status === 'COMPLETED')

  if (completedTasks.length === 0) {
    return <Empty description="暂无已完成任务" />
  }

  return (
    <div>
      <Alert
        type="info"
        showIcon
        message="多脑区热图对比"
        description="选择不同任务和参数，查看各脑区的参数分布差异。启用多脑区分析后可查看详细热图。"
        style={{ marginBottom: 24 }}
      />

      <Card title="BPND 任务对比" size="small">
        <div style={{ height: Math.max(300, completedTasks.length * 40) }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={completedTasks.map((t, i) => ({
                name: `任务 ${i + 1}`,
                BPND: t.bpnd || 0,
              }))}
              margin={{ top: 10, right: 30, left: 20, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <RTooltip />
              <Legend />
              <Bar dataKey="BPND" fill="#1677ff">
                {completedTasks.map((entry, index) => (
                  <Cell
                    key={`cell-${index}`}
                    fill={(entry.bpnd || 0) > 0.5 ? '#52c41a'
                      : (entry.bpnd || 0) > 0.3 ? '#faad14' : '#ff4d4f'}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <Divider />

      <p style={{ color: 'rgba(0,0,0,0.55)', fontSize: 13 }}>
        💡 提示：点击各任务可查看该任务的详细多脑区分析热图。
      </p>
    </div>
  )
}
