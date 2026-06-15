import axios from 'axios'

const API_BASE = '/api'

const api = axios.create({
  baseURL: API_BASE,
  timeout: 300000,
  headers: {
    'Content-Type': 'application/json',
  },
})

api.interceptors.request.use(
  (config) => config,
  (error) => Promise.reject(error)
)

api.interceptors.response.use(
  (response) => response,
  (error) => {
    console.error('API Error:', error.response?.data || error.message)
    return Promise.reject(error)
  }
)

export const petApi = {
  health: () => api.get('/health/'),

  listTasks: (params = {}) => api.get('/tasks/', { params }),
  getTask: (taskId) => api.get(`/tasks/${taskId}/`),
  createTask: (formData) => api.post('/tasks/', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  }),
  retryTask: (taskId) => api.post(`/tasks/${taskId}/retry/`),
  getTaskStats: () => api.get('/tasks/stats/'),
  downloadReport: (taskId) => {
    const url = `${API_BASE}/tasks/${taskId}/download-report/`
    window.open(url, '_blank')
  },

  getResult: (resultId) => api.get(`/results/${resultId}/`),
  getDiagnosticSummary: (resultId) => api.get(`/results/${resultId}/diagnostic-summary/`),

  listPatients: (params = {}) => api.get('/patients/', { params }),
  getPatient: (patientId) => api.get(`/patients/${patientId}/`),
  createPatient: (data) => api.post('/patients/', data),

  listReferenceData: (params = {}) => api.get('/reference-data/', { params }),
  initReferenceData: () => api.post('/init-reference/'),

  generateSyntheticPreview: (data = {}) => api.post('/synthetic-preview/', data),

  listBatchTasks: (params = {}) => api.get('/batch-tasks/', { params }),
  getBatchTask: (batchId) => api.get(`/batch-tasks/${batchId}/`),
  createBatchTask: (formData) => api.post('/batch-tasks/', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  }),
  retryBatchTask: (batchId) => api.post(`/batch-tasks/${batchId}/retry/`),

  listRegionResults: (params = {}) => api.get('/region-results/', { params }),
}

export default api
