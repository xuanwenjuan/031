import { create } from 'zustand'

export const useAppStore = create((set) => ({
  taskList: [],
  currentTask: null,
  currentResult: null,
  stats: null,
  isLoading: false,
  error: null,

  setTaskList: (tasks) => set({ taskList: tasks }),
  setCurrentTask: (task) => set({ currentTask: task }),
  setCurrentResult: (result) => set({ currentResult: result }),
  setStats: (stats) => set({ stats }),
  setLoading: (isLoading) => set({ isLoading }),
  setError: (error) => set({ error }),

  reset: () => set({
    currentTask: null,
    currentResult: null,
    error: null,
  }),
}))
