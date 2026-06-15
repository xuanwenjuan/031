import React, { useEffect, useState } from 'react'
import {
  Card, Table, Tag, Button, Input, Space, Statistic, Row, Col,
  Form, Modal, message, Select, InputNumber,
} from 'antd'
import {
  UserOutlined,
  PlusOutlined,
  ReloadOutlined,
  EyeOutlined,
  EditOutlined,
  DeleteOutlined,
  SearchOutlined,
} from '@ant-design/icons'
import { petApi } from '../services/api.js'
import dayjs from 'dayjs'

const { Option } = Select

export default function PatientListPage() {
  const [patients, setPatients] = useState([])
  const [loading, setLoading] = useState(true)
  const [pagination, setPagination] = useState({ current: 1, pageSize: 10, total: 0 })
  const [searchText, setSearchText] = useState('')
  const [modalVisible, setModalVisible] = useState(false)
  const [editingPatient, setEditingPatient] = useState(null)
  const [form] = Form.useForm()

  const loadPatients = async (page = 1, pageSize = 10) => {
    setLoading(true)
    try {
      const params = { page, page_size: pageSize }
      if (searchText) params.search = searchText
      const res = await petApi.listPatients(params)
      const data = res.data.results || res.data || []
      setPatients(data)
      setPagination({
        current: page,
        pageSize,
        total: res.data.count || data.length,
      })
    } catch (e) {
      message.error('加载患者列表失败')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadPatients()
  }, [searchText])

  const openAddModal = () => {
    setEditingPatient(null)
    form.resetFields()
    setModalVisible(true)
  }

  const openEditModal = (patient) => {
    setEditingPatient(patient)
    form.setFieldsValue(patient)
    setModalVisible(true)
  }

  const handleSubmit = async () => {
    try {
      const values = await form.validateFields()
      if (editingPatient) {
        message.success('编辑成功（演示模式）')
      } else {
        await petApi.createPatient(values)
        message.success('添加成功')
      }
      setModalVisible(false)
      loadPatients(pagination.current, pagination.pageSize)
    } catch (e) {
      if (e.errorFields) return
      message.error(e.response?.data?.message || '保存失败')
    }
  }

  const genderColor = { M: 'blue', F: 'pink', U: 'default' }
  const genderLabel = { M: '男', F: '女', U: '未知' }

  const columns = [
    {
      title: '患者编号',
      dataIndex: 'patient_id',
      key: 'patient_id',
      render: (v) => v || <span style={{ color: '#bfbfbf' }}>-</span>,
    },
    {
      title: '姓名',
      dataIndex: 'name',
      key: 'name',
      render: (v) => v || '匿名',
    },
    {
      title: '年龄',
      dataIndex: 'age',
      key: 'age',
      render: (v) => v ? `${v}岁` : '-',
      sorter: (a, b) => (a.age || 0) - (b.age || 0),
    },
    {
      title: '性别',
      dataIndex: 'gender',
      key: 'gender',
      render: (v) => <Tag color={genderColor[v]}>{genderLabel[v]}</Tag>,
      filters: [
        { text: '男', value: 'M' },
        { text: '女', value: 'F' },
      ],
    },
    {
      title: '创建时间',
      dataIndex: 'created_at',
      key: 'created_at',
      render: (v) => dayjs(v).format('YYYY-MM-DD HH:mm'),
      sorter: (a, b) => new Date(a.created_at) - new Date(b.created_at),
    },
    {
      title: '操作',
      key: 'actions',
      render: (_, r) => (
        <Space>
          <Button type="link" size="small" icon={<EditOutlined />} onClick={() => openEditModal(r)}>
            编辑
          </Button>
        </Space>
      ),
    },
  ]

  return (
    <div>
      <div className="page-header">
        <h1 className="page-title">👥 患者信息管理</h1>
        <Space>
          <Input
            allowClear
            placeholder="搜索患者"
            prefix={<SearchOutlined />}
            style={{ width: 240 }}
            onPressEnter={(e) => setSearchText(e.target.value)}
            onBlur={(e) => setSearchText(e.target.value)}
          />
          <Button
            icon={<ReloadOutlined />}
            onClick={() => loadPatients(pagination.current, pagination.pageSize)}
          >
            刷新
          </Button>
          <Button type="primary" icon={<PlusOutlined />} onClick={openAddModal}>
            添加患者
          </Button>
        </Space>
      </div>

      <Row gutter={[16, 16]} style={{ marginBottom: 24 }}>
        <Col xs={12} sm={6}>
          <Card size="small">
            <Statistic
              title="患者总数"
              value={pagination.total}
              prefix={<UserOutlined />}
              valueStyle={{ color: '#1677ff' }}
            />
          </Card>
        </Col>
        <Col xs={12} sm={6}>
          <Card size="small">
            <Statistic
              title="男性"
              value={patients.filter(p => p.gender === 'M').length}
              valueStyle={{ color: '#1890ff' }}
            />
          </Card>
        </Col>
        <Col xs={12} sm={6}>
          <Card size="small">
            <Statistic
              title="女性"
              value={patients.filter(p => p.gender === 'F').length}
              valueStyle={{ color: '#eb2f96' }}
            />
          </Card>
        </Col>
        <Col xs={12} sm={6}>
          <Card size="small">
            <Statistic
              title="平均年龄"
              value={patients.filter(p => p.age).length > 0
                ? Math.round(patients.filter(p => p.age).reduce((s, p) => s + p.age, 0) /
                    patients.filter(p => p.age).length)
                : 0}
              suffix="岁"
              valueStyle={{ color: '#52c41a' }}
            />
          </Card>
        </Col>
      </Row>

      <Card bordered={false}>
        <Table
          rowKey="id"
          columns={columns}
          dataSource={patients}
          loading={loading}
          pagination={{
            ...pagination,
            showSizeChanger: true,
            showTotal: (total) => `共 ${total} 位患者`,
          }}
          onChange={(p) => loadPatients(p.current, p.pageSize)}
        />
      </Card>

      <Modal
        title={editingPatient ? '编辑患者' : '添加患者'}
        open={modalVisible}
        onCancel={() => setModalVisible(false)}
        onOk={handleSubmit}
        okText="保存"
        cancelText="取消"
      >
        <Form form={form} layout="vertical" style={{ marginTop: 16 }}>
          <Form.Item label="患者编号" name="patient_id">
            <Input prefix={<UserOutlined />} placeholder="例如：P20240001" />
          </Form.Item>
          <Form.Item
            label="姓名"
            name="name"
            rules={[{ required: true, message: '请输入姓名' }]}
          >
            <Input placeholder="患者姓名" />
          </Form.Item>
          <Form.Item label="年龄" name="age">
            <InputNumber min={0} max={150} style={{ width: '100%' }} addonAfter="岁" />
          </Form.Item>
          <Form.Item label="性别" name="gender" initialValue="U">
            <Select>
              <Option value="M">男</Option>
              <Option value="F">女</Option>
              <Option value="U">未知/不愿透露</Option>
            </Select>
          </Form.Item>
        </Form>
      </Modal>
    </div>
  )
}
