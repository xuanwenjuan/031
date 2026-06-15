import React from 'react'
import { Routes, Route, Navigate, useLocation, useNavigate } from 'react-router-dom'
import { Layout, Menu, theme } from 'antd'
import {
  UploadOutlined,
  UnorderedListOutlined,
  DashboardOutlined,
  FileTextOutlined,
  TeamOutlined,
  BarChartOutlined,
} from '@ant-design/icons'
import DashboardPage from './pages/DashboardPage.jsx'
import UploadPage from './pages/UploadPage.jsx'
import TaskListPage from './pages/TaskListPage.jsx'
import TaskDetailPage from './pages/TaskDetailPage.jsx'
import PatientListPage from './pages/PatientListPage.jsx'
import BatchAnalysisPage from './pages/BatchAnalysisPage.jsx'

const { Header, Content, Sider } = Layout

const MENU_ITEMS = [
  { key: '/dashboard', icon: <DashboardOutlined />, label: '数据概览' },
  { key: '/upload', icon: <UploadOutlined />, label: '上传分析' },
  { key: '/batch', icon: <BarChartOutlined />, label: '批量分析' },
  { key: '/tasks', icon: <UnorderedListOutlined />, label: '任务列表' },
  { key: '/patients', icon: <TeamOutlined />, label: '患者管理' },
]

function App() {
  const location = useLocation()
  const navigate = useNavigate()
  const { token: { colorBgContainer, borderRadiusLG } } = theme.useToken()

  const selectedKey = location.pathname.startsWith('/tasks/')
    ? '/tasks'
    : MENU_ITEMS.find(item => location.pathname.startsWith(item.key))?.key || '/dashboard'

  return (
    <Layout style={{ minHeight: '100vh' }}>
      <Sider
        breakpoint="lg"
        collapsedWidth="0"
        theme="dark"
      >
        <div className="app-logo">
          <span className="app-logo-icon">🧠</span>
          <span>PET诊断系统</span>
        </div>
        <Menu
          theme="dark"
          mode="inline"
          selectedKeys={[selectedKey]}
          items={MENU_ITEMS}
          onClick={({ key }) => navigate(key)}
        />
      </Sider>
      <Layout>
        <Header
          style={{
            padding: '0 24px',
            background: colorBgContainer,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            borderBottom: '1px solid #f0f0f0',
          }}
        >
          <h2 style={{ margin: 0, fontSize: 18, fontWeight: 600 }}>
            帕金森病PET放射性示踪剂动力学辅助诊断系统
          </h2>
          <div style={{ color: 'rgba(0,0,0,0.45)', fontSize: 13 }}>
            <FileTextOutlined /> 2TCM + SRTM 双模型 · AICc 自动选择
          </div>
        </Header>
        <Content style={{ margin: '0', overflow: 'initial' }}>
          <div
            style={{
              padding: 24,
              minHeight: 'calc(100vh - 64px)',
            }}
          >
            <Routes>
              <Route path="/" element={<Navigate to="/dashboard" replace />} />
              <Route path="/dashboard" element={<DashboardPage />} />
              <Route path="/upload" element={<UploadPage />} />
              <Route path="/batch" element={<BatchAnalysisPage />} />
              <Route path="/batch/:batchId" element={<BatchAnalysisPage />} />
              <Route path="/tasks" element={<TaskListPage />} />
              <Route path="/tasks/:taskId" element={<TaskDetailPage />} />
              <Route path="/patients" element={<PatientListPage />} />
              <Route path="*" element={<Navigate to="/dashboard" replace />} />
            </Routes>
          </div>
        </Content>
      </Layout>
    </Layout>
  )
}

export default App
