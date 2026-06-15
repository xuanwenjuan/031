import React, { useEffect, useState, useMemo } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Card, Table, Tag, Button, Input, Select, Space, Statistic,
  Row, Col, Popconfirm, message, Tooltip, Badge,
} from 'antd'
import {
  SearchOutlined,
  ReloadOutlined,
  EyeOutlined,
  DownloadOutlined,
  SyncOutlined,
  FileDoneOutlined,
  ClockCircleOutlined,
  ExclamationCircleOutlined,
} from '@ant-design/icons'
import { petApi } from '../services/api.js'
import dayjs from 'dayjs'

const { Option } = Select

const STATUS_COLORS = {
  PENDING: 'default',
  UPLOADED: 'cyan',
  PROCESSING: 'processing',
  COMPLETED: 'success',
  FAILED: 'error',
}

const STATUS_ICONS = {
  PENDING: <ClockCircleOutlined />,
  UPLOADED: <ClockCircleOutlined />,
  PROCESSING: <SyncOutlined spin />,
  COMPLETED: <FileDoneOutlined />,
  FAILED: <ExclamationCircleOutlined />,
}

const STATUS_LABELS = {
  PENDING: '等待中',
  UPLOADED: '已上传',
  PROCESSING: '处理中',
  COMPLETED: '已完成',
  FAILED: '失败',
}

export default function TaskListPage() {
  const navigate = useNavigate()
  const [tasks, setTasks] = useState([])
  const [loading, setLoading] = useState(true)
  const [pagination, setPagination] = useState({ current: 1, pageSize: 10, total: 0 })
  const [filters, setFilters] = useState({ status: '', tracer_type: '', search: '' })
  const [selectedRowKeys, setSelectedRowKeys] = useState([])

  const loadTasks = async (page = 1, pageSize = 10) => {
    setLoading(true)
    try {
      const params = { page, page_size: pageSize }
      if (filters.status) params.status = filters.status
      if (filters.tracer_type) params.tracer_type = filters.tracer_type
      if (filters.search) params.search = filters.search

      const res = await petApi.listTasks(params)
      const data = res.data.results || res.data || []
      setTasks(data)
      setPagination({
        current: page,
        pageSize,
        total: res.data.count || data.length,
      })
    } catch (e) {
      message.error('加载任务列表失败')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadTasks()
    const interval = setInterval(() => {
      const hasProcessing = tasks.some(t => t.status === 'PROCESSING' || t.status === 'PENDING')
      if (hasProcessing) loadTasks(pagination.current, pagination.pageSize)
    }, 5000)
    return () => clearInterval(interval)
  }, [filters])

  const handleTableChange = (p) => {
    loadTasks(p.current, p.pageSize)
  }

  const handleRetry = async (taskId) => {
    try {
      await petApi.retryTask(taskId)
      message.success('任务已重新提交')
      loadTasks(pagination.current, pagination.pageSize)
    } catch (e) {
      message.error(e.response?.data?.error || '重试失败')
    }
  }

  const handleDownload = (task) => {
    petApi.downloadReport(task.id)
  }

  const getBpndStatusColor = (bpnd, zscore) => {
    if (zscore == null) {
      if (bpnd > 2.5) return '#52c41a'
      if (bpnd > 1.8) return '#faad14'
      return '#ff4d4f'
    }
    if (zscore > -1.0) return '#52c41a'
    if (zscore > -2.0) return '#faad14'
    return '#ff4d4f'
  }

  const columns = useMemo(() => [
    {
      title: '任务ID',
      dataIndex: 'id',
      key: 'id',
      width: 120,
      render: (v) => <code style={{ fontSize: 12 }}>{v.slice(0, 10)}...</code>,
      fixed: 'left',
    },
    {
      title: '患者',
      dataIndex: 'patient_name',
      key: 'patient',
      width: 120,
      render: (v, r) => (
        <div>
          <div style={{ fontWeight: 500 }}>{v || '匿名'}</div>
          {r.patient_id_display && r.patient_id_display !== '-' && (
            <div style={{ fontSize: 12, color: 'rgba(0,0,0,0.45)' }}>
              {r.patient_id_display}
            </div>
          )}
        </div>
      ),
    },
    {
      title: '示踪剂',
      dataIndex: 'tracer_display',
      key: 'tracer',
      width: 160,
      filters: [
        { text: 'FDOPA', value: 'FDOPA' },
        { text: 'CFT', value: 'CFT' },
        { text: 'DTBZ', value: 'DTBZ' },
      ],
      onFilter: (value, record) => record.tracer_type === value,
    },
    {
      title: '状态',
      dataIndex: 'status',
      key: 'status',
      width: 110,
      render: (v) => (
        <Badge
          status={STATUS_COLORS[v]}
          text={STATUS_LABELS[v]}
        />
      ),
    },
    {
      title: 'BPND',
      dataIndex: 'bpnd',
      key: 'bpnd',
      width: 120,
      render: (v, r) => {
        if (v == null) return <span style={{ color: '#bfbfbf' }}>-</span>
        const color = getBpndStatusColor(v, r.kinetic_result?.bpnd_zscore)
        return (
          <span style={{ color, fontWeight: 600, fontVariantNumeric: 'tabular-nums' }}>
            {Number(v).toFixed(3)}
          </span>
        )
      },
      sorter: (a, b) => (a.bpnd || 0) - (b.bpnd || 0),
    },
    {
      title: 'R²拟合度',
      dataIndex: 'r_squared',
      key: 'r2',
      width: 110,
      render: (v) => {
        if (v == null) return <span style={{ color: '#bfbfbf' }}>-</span>
        const quality = v >= 0.9 ? '#52c41a' : v >= 0.8 ? '#faad14' : '#ff4d4f'
        return (
          <span style={{ color: quality, fontWeight: 600, fontVariantNumeric: 'tabular-nums' }}>
            {Number(v).toFixed(4)}
          </span>
        )
      },
      sorter: (a, b) => (a.r_squared || 0) - (b.r_squared || 0),
    },
    {
      title: '创建时间',
      dataIndex: 'created_at',
      key: 'created',
      width: 170,
      render: (v) => dayjs(v).format('YYYY-MM-DD HH:mm:ss'),
      sorter: (a, b) => new Date(a.created_at) - new Date(b.created_at),
    },
    {
      title: '完成时间',
      dataIndex: 'completed_at',
      key: 'completed',
      width: 170,
      render: (v, r) => {
        if (!v) {
          if (r.started_at) {
            const elapsed = Math.round((Date.now() - new Date(r.started_at).getTime()) / 1000)
            if (elapsed < 3600) {
              return (
                <span style={{ color: '#1890ff' }}>
                  <SyncOutlined spin /> 处理中 {elapsed}s
                </span>
              )
            }
          }
          return <span style={{ color: '#bfbfbf' }}>-</span>
        }
        return dayjs(v).format('YYYY-MM-DD HH:mm:ss')
      },
    },
    {
      title: '操作',
      key: 'actions',
      width: 180,
      fixed: 'right',
      render: (_, r) => (
        <Space>
          <Button
            type="link"
            size="small"
            icon={<EyeOutlined />}
            onClick={() => navigate(`/tasks/${r.id}`)}
          >
            详情
          </Button>
          {r.status === 'COMPLETED' && (
            <Button
              type="link"
              size="small"
              icon={<DownloadOutlined />}
              onClick={() => handleDownload(r)}
            >
              报告
            </Button>
          )}
          {(r.status === 'FAILED' || r.status === 'COMPLETED') && (
            <Popconfirm
              title="重新运行此任务？"
              description="将删除旧结果并重新执行完整分析流程"
              onConfirm={() => handleRetry(r.id)}
              okText="确认重试"
              cancelText="取消"
            >
              <Button type="link" size="small" icon={<ReloadOutlined />}>
                重试
              </Button>
            </Popconfirm>
          )}
        </Space>
      ),
    },
  ], [navigate])

  const stats = useMemo(() => {
    const total = tasks.length
    const completed = tasks.filter(t => t.status === 'COMPLETED').length
    const processing = tasks.filter(t => t.status === 'PROCESSING' || t.status === 'PENDING').length
    const failed = tasks.filter(t => t.status === 'FAILED').length
    const avgBpnd = completed > 0
      ? tasks.filter(t => t.bpnd != null).reduce((s, t) => s + t.bpnd, 0) /
        Math.max(1, tasks.filter(t => t.bpnd != null).length)
      : 0
    return { total, completed, processing, failed, avgBpnd }
  }, [tasks])

  return (
    <div>
      <div className="page-header">
        <h1 className="page-title">📋 分析任务列表</h1>
        <Space>
          <Button
            onClick={() => loadTasks(pagination.current, pagination.pageSize)}
            icon={<ReloadOutlined />}
          >
            刷新
          </Button>
          <Button type="primary" onClick={() => navigate('/upload')}>
            + 新建任务
          </Button>
        </Space>
      </div>

      <Row gutter={[16, 16]} style={{ marginBottom: 24 }}>
        <Col xs={12} sm={6}>
          <Card size="small"><Statistic title="总任务" value={stats.total} prefix={<ClockCircleOutlined />} /></Card>
        </Col>
        <Col xs={12} sm={6}>
          <Card size="small"><Statistic title="处理中" value={stats.processing} prefix={<SyncOutlined spin />} valueStyle={{ color: '#1890ff' }} /></Card>
        </Col>
        <Col xs={12} sm={6}>
          <Card size="small"><Statistic title="已完成" value={stats.completed} prefix={<FileDoneOutlined />} valueStyle={{ color: '#52c41a' }} /></Card>
        </Col>
        <Col xs={12} sm={6}>
          <Card size="small"><Statistic title="平均BPND" value={stats.avgBpnd.toFixed(3)} precision={3} valueStyle={{ color: '#1677ff' }} /></Card>
        </Col>
      </Row>

      <Card bordered={false}>
        <Space style={{ marginBottom: 16 }} wrap>
          <Input
            allowClear
            placeholder="搜索患者姓名/编号"
            prefix={<SearchOutlined />}
            style={{ width: 240 }}
            onPressEnter={(e) => setFilters(f => ({ ...f, search: e.target.value }))}
            onBlur={(e) => setFilters(f => ({ ...f, search: e.target.value }))}
          />
          <Select
            allowClear
            placeholder="状态筛选"
            style={{ width: 160 }}
            onChange={(v) => setFilters(f => ({ ...f, status: v }))}
          >
            {Object.entries(STATUS_LABELS).map(([k, v]) => (
              <Option key={k} value={k}>{v}</Option>
            ))}
          </Select>
          <Select
            allowClear
            placeholder="示踪剂"
            style={{ width: 200 }}
            onChange={(v) => setFilters(f => ({ ...f, tracer_type: v }))}
          >
            <Option value="FDOPA">18F-FDOPA</Option>
            <Option value="CFT">11C-CFT</Option>
            <Option value="DTBZ">11C-DTBZ</Option>
            <Option value="RACLOPRIDE">11C-Raclopride</Option>
          </Select>
        </Space>

        <Table
          rowKey="id"
          columns={columns}
          dataSource={tasks}
          loading={loading}
          pagination={{
            ...pagination,
            showSizeChanger: true,
            showQuickJumper: true,
            showTotal: (total) => `共 ${total} 条记录`,
            pageSizeOptions: ['10', '20', '50', '100'],
          }}
          onChange={handleTableChange}
          scroll={{ x: 1200 }}
          rowSelection={{
            selectedRowKeys,
            onChange: setSelectedRowKeys,
          }}
        />
      </Card>
    </div>
  )
}
