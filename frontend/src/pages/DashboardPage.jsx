import React, { useEffect, useState } from 'react'
import {
  Row, Col, Card, Statistic, Spin, Alert, Tag, Progress,
} from 'antd'
import {
  FileDoneOutlined,
  SyncOutlined,
  WarningOutlined,
  ClockCircleOutlined,
  ThunderboltOutlined,
  RiseOutlined,
} from '@ant-design/icons'
import { petApi } from '../services/api.js'
import dayjs from 'dayjs'

const STATUS_COLORS = {
  PENDING: 'default',
  UPLOADED: 'cyan',
  PROCESSING: 'blue',
  COMPLETED: 'green',
  FAILED: 'red',
}

const STATUS_LABELS = {
  PENDING: '等待中',
  UPLOADED: '已上传',
  PROCESSING: '处理中',
  COMPLETED: '已完成',
  FAILED: '失败',
}

export default function DashboardPage() {
  const [stats, setStats] = useState(null)
  const [recentTasks, setRecentTasks] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    loadData()
    const interval = setInterval(loadData, 10000)
    return () => clearInterval(interval)
  }, [])

  const loadData = async () => {
    try {
      const [statsRes, tasksRes] = await Promise.all([
        petApi.getTaskStats(),
        petApi.listTasks({ page_size: 5 }),
      ])
      setStats(statsRes.data)
      setRecentTasks(tasksRes.data.results || tasksRes.data || [])
    } catch (e) {
      setError(e.message || '加载数据失败')
    } finally {
      setLoading(false)
    }
  }

  if (loading) {
    return (
      <div style={{ display: 'flex', justifyContent: 'center', padding: 100 }}>
        <Spin size="large" />
      </div>
    )
  }

  if (error) {
    return <Alert type="error" message={error} showIcon />
  }

  const statusDist = stats?.by_status || []
  const getCount = (status) => {
    const item = statusDist.find(s => s.status === status)
    return item?.count || 0
  }

  const total = stats?.total_tasks || 0
  const completed = getCount('COMPLETED')
  const successRate = total > 0 ? (completed / total * 100) : 0

  return (
    <div>
      <div className="page-header">
        <h1 className="page-title">📊 数据概览</h1>
        <span style={{ color: 'rgba(0,0,0,0.45)' }}>
          更新于 {dayjs().format('YYYY-MM-DD HH:mm:ss')}
        </span>
      </div>

      <Row gutter={[16, 16]} style={{ marginBottom: 24 }}>
        <Col xs={24} sm={12} md={6}>
          <Card>
            <Statistic
              title="总任务数"
              value={total}
              prefix={<ClockCircleOutlined />}
              valueStyle={{ color: '#1677ff' }}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} md={6}>
          <Card>
            <Statistic
              title="今日新增"
              value={stats?.tasks_today || 0}
              prefix={<ThunderboltOutlined />}
              valueStyle={{ color: '#722ed1' }}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} md={6}>
          <Card>
            <Statistic
              title="已完成"
              value={completed}
              prefix={<FileDoneOutlined />}
              valueStyle={{ color: '#52c41a' }}
              suffix={<span style={{ fontSize: 14 }}>/ {total}</span>}
            />
            <Progress
              percent={Math.round(successRate)}
              size="small"
              showInfo={false}
              style={{ marginTop: 8 }}
              status={successRate >= 70 ? 'success' : 'active'}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} md={6}>
          <Card>
            <Statistic
              title="处理中"
              value={getCount('PROCESSING')}
              prefix={<SyncOutlined spin />}
              valueStyle={{ color: '#1890ff' }}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} md={6}>
          <Card>
            <Statistic
              title="失败"
              value={getCount('FAILED')}
              prefix={<WarningOutlined />}
              valueStyle={{ color: '#ff4d4f' }}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} md={6}>
          <Card>
            <Statistic
              title="平均BPND"
              value={stats?.average_bpnd != null ? Number(stats.average_bpnd).toFixed(3) : '-'}
              precision={3}
              prefix={<RiseOutlined />}
              valueStyle={{ color: '#eb2f96' }}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} md={6}>
          <Card>
            <Statistic
              title="平均拟合度"
              value={stats?.average_r_squared != null ? Number(stats.average_r_squared).toFixed(4) : '-'}
              precision={4}
              prefix={<RiseOutlined />}
              valueStyle={{ color: '#13c2c2' }}
            />
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]}>
        <Col xs={24} lg={16}>
          <Card title={<span className="card-title">🕐 最近任务</span>} bordered={false}>
            {recentTasks.length === 0 ? (
              <div className="empty-state">
                <div className="empty-icon">📭</div>
                <div className="empty-text">暂无任务数据</div>
                <div className="empty-hint">前往"上传分析"页面创建第一个任务</div>
              </div>
            ) : (
              <div>
                {recentTasks.map((task) => (
                  <div
                    key={task.id}
                    style={{
                      padding: '12px 16px',
                      borderBottom: '1px solid #f0f0f0',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      cursor: 'pointer',
                      transition: 'background 0.2s',
                    }}
                    onMouseEnter={(e) => e.currentTarget.style.background = '#fafafa'}
                    onMouseLeave={(e) => e.currentTarget.style.background = '#fff'}
                  >
                    <div>
                      <div style={{ fontWeight: 500, marginBottom: 4 }}>
                        任务 {task.id.slice(0, 8)}...
                        <Tag
                          color={STATUS_COLORS[task.status]}
                          style={{ marginLeft: 8 }}
                        >
                          {STATUS_LABELS[task.status]}
                        </Tag>
                      </div>
                      <div style={{ fontSize: 12, color: 'rgba(0,0,0,0.45)' }}>
                        {task.patient_name || '匿名患者'} · {task.tracer_display} ·
                        创建于 {dayjs(task.created_at).format('MM-DD HH:mm')}
                      </div>
                    </div>
                    <div style={{ textAlign: 'right' }}>
                      {task.bpnd != null && (
                        <div style={{ fontSize: 18, fontWeight: 600, color: '#1677ff' }}>
                          BPND: {Number(task.bpnd).toFixed(3)}
                        </div>
                      )}
                      {task.r_squared != null && (
                        <div style={{ fontSize: 12, color: 'rgba(0,0,0,0.45)' }}>
                          R²: {Number(task.r_squared).toFixed(4)}
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </Col>

        <Col xs={24} lg={8}>
          <Card title={<span className="card-title">💡 系统信息</span>} bordered={false}>
            <div style={{ lineHeight: 2 }}>
              <p><strong>后端框架：</strong>Django + DRF</p>
              <p><strong>任务队列：</strong>Celery + Redis</p>
              <p><strong>数据库：</strong>PostgreSQL</p>
              <p><strong>动力学模型：</strong>2TCM (两组织房室模型)</p>
              <p><strong>拟合算法：</strong>Levenberg-Marquardt</p>
              <p><strong>计算加速：</strong>PyTorch AutoGrad</p>
              <p><strong>报告格式：</strong>PDF (拟合曲线 + Z-score)</p>
              <p><strong>示踪剂支持：</strong>FDOPA / CFT / DTBZ / Raclopride</p>
            </div>
          </Card>
        </Col>
      </Row>
    </div>
  )
}
