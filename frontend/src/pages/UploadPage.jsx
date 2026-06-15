import React, { useState, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Card, Form, Input, InputNumber, Select, Button, Steps, message,
  Upload, Row, Col, Divider, Checkbox, Alert, Space,
} from 'antd'
import {
  InboxOutlined,
  UploadOutlined,
  UserOutlined,
  ExperimentOutlined,
  CheckCircleOutlined,
  FileTextOutlined,
  ReloadOutlined,
} from '@ant-design/icons'
import { petApi } from '../services/api.js'

const { Dragger } = Upload
const { Step } = Steps
const { Option } = Select

const TRACER_OPTIONS = [
  { value: 'FDOPA', label: '18F-FDOPA (多巴胺合成示踪剂, 推荐)' },
  { value: 'CFT', label: '11C-CFT (多巴胺转运体示踪剂)' },
  { value: 'DTBZ', label: '11C-DTBZ (囊泡单胺转运体示踪剂)' },
  { value: 'RACLOPRIDE', label: '11C-Raclopride (D2受体示踪剂)' },
  { value: 'OTHER', label: '其他示踪剂' },
]

const MODEL_OPTIONS = [
  { value: 'AUTO', label: '自动选择 (AICc推荐, 推荐)' },
  { value: '2TCM', label: '两组织房室模型 (2TCM) - 需动脉输入' },
  { value: 'SRTM', label: '简化参考组织模型 (SRTM) - 无需动脉采血' },
  { value: 'BOTH', label: '双模型对比分析' },
]

export default function UploadPage() {
  const navigate = useNavigate()
  const [form] = Form.useForm()
  const [currentStep, setCurrentStep] = useState(0)
  const [submitting, setSubmitting] = useState(false)
  const [fileList, setFileList] = useState([])
  const [useSynthetic, setUseSynthetic] = useState(false)
  const [newTaskId, setNewTaskId] = useState(null)
  const fileInputRef = useRef(null)

  const handleFileChange = ({ fileList: newFileList }) => {
    setFileList(newFileList.slice(-1))
  }

  const validateStep1 = async () => {
    if (!useSynthetic && fileList.length === 0) {
      message.warning('请上传NIfTI文件，或勾选"使用测试数据"')
      return false
    }
    return true
  }

  const next = async () => {
    if (currentStep === 0) {
      if (await validateStep1()) {
        setCurrentStep(1)
      }
    } else if (currentStep === 1) {
      try {
        await form.validateFields()
        setCurrentStep(2)
      } catch {
        message.warning('请正确填写必填项')
      }
    } else if (currentStep === 2) {
      handleSubmit()
    }
  }

  const prev = () => setCurrentStep(Math.max(0, currentStep - 1))

  const handleSubmit = async () => {
    setSubmitting(true)
    try {
      const values = form.getFieldsValue()
      const formData = new FormData()

      if (!useSynthetic && fileList.length > 0) {
        formData.append('nifti_file', fileList[0].originFileObj)
      }
      if (useSynthetic) {
        formData.append('generate_synthetic', 'true')
        formData.append('nifti_file', new Blob(['placeholder'], { type: 'application/octet-stream' }), 'placeholder.nii.gz')
      }

      formData.append('tracer_type', values.tracer_type || 'FDOPA')
      formData.append('model_type', values.model_type || 'AUTO')
      formData.append('multi_region', values.multi_region ? 'true' : 'false')
      if (values.patient_id) formData.append('patient_id', values.patient_id)
      if (values.patient_name) formData.append('patient_name', values.patient_name)
      if (values.patient_age != null) formData.append('patient_age', values.patient_age)
      formData.append('patient_gender', values.patient_gender || 'U')

      const res = await petApi.createTask(formData)
      message.success('任务创建成功！正在进入后台处理...')
      setNewTaskId(res.data.task_id)
      setCurrentStep(3)
    } catch (e) {
      console.error(e)
      message.error(e.response?.data?.error || '创建任务失败，请检查输入')
    } finally {
      setSubmitting(false)
    }
  }

  const goToTask = () => {
    if (newTaskId) {
      navigate(`/tasks/${newTaskId}`)
    }
  }

  const reset = () => {
    form.resetFields()
    setFileList([])
    setUseSynthetic(false)
    setCurrentStep(0)
    setNewTaskId(null)
  }

  const uploadProps = {
    accept: '.nii,.nii.gz,.hdr',
    multiple: false,
    fileList,
    onChange: handleFileChange,
    beforeUpload: () => false,
    disabled: useSynthetic,
  }

  return (
    <div>
      <div className="page-header">
        <h1 className="page-title">📤 PET数据分析上传</h1>
        <Button onClick={reset} icon={<ReloadOutlined />}>重置表单</Button>
      </div>

      <Card bordered={false} style={{ marginBottom: 24 }}>
        <Steps current={currentStep} size="default" className="progress-stepper">
          <Step title="上传数据" icon={<InboxOutlined />} />
          <Step title="填写信息" icon={<UserOutlined />} />
          <Step title="确认提交" icon={<ExperimentOutlined />} />
          <Step title="完成" icon={<CheckCircleOutlined />} />
        </Steps>
      </Card>

      {currentStep === 0 && (
        <Card bordered={false}>
          <h3 style={{ marginBottom: 16 }} className="card-title">
            📁 步骤 1：上传 4D NIfTI 动态 PET 扫描文件
          </h3>

          <Checkbox
            checked={useSynthetic}
            onChange={(e) => setUseSynthetic(e.target.checked)}
            style={{ marginBottom: 20 }}
          >
            <strong>使用系统生成的测试数据</strong>（无需上传，用于演示功能）
          </Checkbox>

          {!useSynthetic && (
            <Dragger {...uploadProps}>
              <p className="ant-upload-drag-icon" style={{ fontSize: 48, color: '#1677ff' }}>
                <InboxOutlined />
              </p>
              <p className="ant-upload-text">点击或拖拽 NIfTI 文件到此处上传</p>
              <p className="ant-upload-hint">
                支持 .nii, .nii.gz, .hdr 格式，4D 动态 PET 序列，最大 500MB
              </p>
              <div style={{ marginTop: 16, textAlign: 'left', color: 'rgba(0,0,0,0.65)', fontSize: 12, lineHeight: 1.8 }}>
                <p><strong>📋 文件要求：</strong></p>
                <ul>
                  <li>格式：4D NIfTI（3D空间维度 + 时间帧维度）</li>
                  <li>帧数：建议 10-30 帧动态扫描</li>
                  <li>空间分辨率：各向同性体素优先</li>
                  <li>若为3D图像，系统将自动生成动力学曲线演示</li>
                </ul>
              </div>
            </Dragger>
          )}

          {useSynthetic && (
            <Alert
              type="info"
              showIcon
              message="将使用合成 PET 数据"
              description={
                <div>
                  <p>系统将生成符合 2TCM 模型的合成 4D PET 数据，用于演示以下功能：</p>
                  <ul style={{ marginTop: 8 }}>
                    <li>✅ 纹状体及多脑区 TAC 曲线自动提取</li>
                    <li>✅ 两组织房室模型 (2TCM) 参数拟合</li>
                    <li>✅ 简化参考组织模型 (SRTM) 参数拟合</li>
                    <li>✅ AICc 模型比较与自动推荐</li>
                    <li>✅ Levenberg-Marquardt 非线性最小二乘拟合</li>
                    <li>✅ 多脑区 BPND 对比热图</li>
                    <li>✅ Z-score 分析与 PDF 报告生成</li>
                  </ul>
                </div>
              }
              style={{ padding: 20 }}
            />
          )}

          <div style={{ marginTop: 24, textAlign: 'right' }}>
            <Button type="primary" size="large" onClick={next} icon={<UploadOutlined />}>
              下一步
            </Button>
          </div>
        </Card>
      )}

      {currentStep === 1 && (
        <Card bordered={false}>
          <h3 style={{ marginBottom: 16 }} className="card-title">
            👤 步骤 2：填写患者与检查信息
          </h3>

          <Form form={form} layout="vertical" style={{ maxWidth: 800 }}>
            <Divider orientation="left">患者信息（可选，用于Z-score精确匹配）</Divider>
            <Row gutter={24}>
              <Col xs={24} sm={12}>
                <Form.Item
                  label="患者编号"
                  name="patient_id"
                >
                  <Input placeholder="例如：P20240001" prefix={<UserOutlined />} />
                </Form.Item>
              </Col>
              <Col xs={24} sm={12}>
                <Form.Item
                  label="姓名"
                  name="patient_name"
                >
                  <Input placeholder="患者姓名" />
                </Form.Item>
              </Col>
              <Col xs={24} sm={12}>
                <Form.Item
                  label="年龄"
                  name="patient_age"
                >
                  <InputNumber
                    min={0}
                    max={150}
                    style={{ width: '100%' }}
                    placeholder="岁"
                    addonAfter="岁"
                  />
                </Form.Item>
              </Col>
              <Col xs={24} sm={12}>
                <Form.Item
                  label="性别"
                  name="patient_gender"
                  initialValue="U"
                >
                  <Select>
                    <Option value="M">男</Option>
                    <Option value="F">女</Option>
                    <Option value="U">未知/不愿透露</Option>
                  </Select>
                </Form.Item>
              </Col>
            </Row>

            <Divider orientation="left">检查信息</Divider>
            <Row gutter={24}>
              <Col xs={24} sm={12}>
                <Form.Item
                  label="示踪剂类型"
                  name="tracer_type"
                  initialValue="FDOPA"
                  rules={[{ required: true, message: '请选择示踪剂类型' }]}
                >
                  <Select>
                    {TRACER_OPTIONS.map(opt => (
                      <Option key={opt.value} value={opt.value}>{opt.label}</Option>
                    ))}
                  </Select>
                </Form.Item>
              </Col>
              <Col xs={24} sm={12}>
                <Form.Item
                  label="动力学模型"
                  name="model_type"
                  initialValue="AUTO"
                  rules={[{ required: true, message: '请选择模型' }]}
                  tooltip="自动选择模式会基于AICc准则推荐最优模型"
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
                  initialValue={false}
                  valuePropName="checked"
                >
                  <Checkbox>
                    <strong>启用多脑区分析</strong>
                    （12个脑区并行分析 + 对比热图 + 交互式表格）
                  </Checkbox>
                </Form.Item>
              </Col>
            </Row>

            <Alert
              type="info"
              showIcon
              message="关于Z-score参考数据"
              description="年龄、性别信息越完整，与参考人群的匹配越精确，Z-score分析结果越可靠。系统内置各年龄段FDOPA、CFT等示踪剂的正常参考范围。"
              style={{ marginBottom: 24 }}
            />
          </Form>

          <div style={{ marginTop: 24, display: 'flex', justifyContent: 'space-between' }}>
            <Button size="large" onClick={prev}>上一步</Button>
            <Button type="primary" size="large" onClick={next}>
              下一步
            </Button>
          </div>
        </Card>
      )}

      {currentStep === 2 && (
        <Card bordered={false}>
          <h3 style={{ marginBottom: 16 }} className="card-title">
            ✅ 步骤 3：确认信息并提交分析
          </h3>

          <Row gutter={24}>
            <Col xs={24} md={12}>
              <Card title="数据信息" size="small" style={{ marginBottom: 16 }}>
                <p><strong>数据源：</strong>{useSynthetic ? '系统合成测试数据' : fileList[0]?.name}</p>
                <p><strong>示踪剂：</strong>{form.getFieldValue('tracer_type') || 'FDOPA'}</p>
                <p><strong>分析模型：</strong>{
                  MODEL_OPTIONS.find(o => o.value === (form.getFieldValue('model_type') || 'AUTO'))?.label || '自动选择'
                }</p>
                <p><strong>多脑区分析：</strong>{form.getFieldValue('multi_region') ? '已启用' : '未启用'}</p>
              </Card>
            </Col>
            <Col xs={24} md={12}>
              <Card title="患者信息" size="small">
                <p><strong>患者编号：</strong>{form.getFieldValue('patient_id') || '-'}</p>
                <p><strong>姓名：</strong>{form.getFieldValue('patient_name') || '匿名'}</p>
                <p><strong>年龄/性别：</strong>
                  {form.getFieldValue('patient_age') || '-'}岁 /
                  {({'M':'男','F':'女','U':'未知'})[form.getFieldValue('patient_gender') || 'U']}
                </p>
              </Card>
            </Col>
          </Row>

          <Alert
            type="info"
            showIcon
            message="分析流程"
            description={
              <ol style={{ margin: '8px 0 0 20px' }}>
                <li>读取 NIfTI 数据，自动识别纹状体、小脑及其他脑区</li>
                <li>提取各脑区时间-放射性曲线 (TAC)</li>
                <li>使用 2TCM 和/或 SRTM 模型 + Levenberg-Marquardt 算法拟合参数</li>
                <li>基于 AICc 准则自动推荐最优模型</li>
                <li>计算 BPND、R² 及参考人群 Z-score</li>
                <li>生成多脑区对比热图与交互式参数表格</li>
                <li>生成 PDF 诊断报告（含拟合曲线图、模型对比、参数表）</li>
              </ol>
            }
            style={{ margin: '24px 0' }}
          />

          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <Button size="large" onClick={prev}>上一步</Button>
            <Button
              type="primary"
              size="large"
              onClick={next}
              loading={submitting}
              icon={<ExperimentOutlined />}
            >
              提交并开始分析
            </Button>
          </div>
        </Card>
      )}

      {currentStep === 3 && (
        <Card bordered={false}>
          <div style={{ textAlign: 'center', padding: '40px 20px' }}>
            <CheckCircleOutlined style={{ fontSize: 64, color: '#52c41a', marginBottom: 24 }} />
            <h2 style={{ fontSize: 24, marginBottom: 16, color: '#52c41a' }}>任务提交成功！</h2>
            <p style={{ fontSize: 16, color: 'rgba(0,0,0,0.65)', marginBottom: 32 }}>
              PET数据已提交至分析队列，将在后台自动完成处理。通常耗时 30秒 - 3分钟。
            </p>

            <Space size="large">
              <Button
                type="primary"
                size="large"
                onClick={goToTask}
                icon={<FileTextOutlined />}
              >
                查看任务详情与进度
              </Button>
              <Button size="large" onClick={reset}>
                提交新任务
              </Button>
            </Space>
          </div>
        </Card>
      )}
    </div>
  )
}
