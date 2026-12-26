import { create } from 'zustand'
import { authApi } from '@/api/auth'
import type { User } from '@/types'

interface AuthState {
  user: User | null
  accessToken: string | null
  refreshToken: string | null
  isAuthenticated: boolean
  isLoading: boolean
  login: (username: string, password: string) => Promise<void>
  logout: () => void
  fetchCurrentUser: () => Promise<void>
  initialize: () => Promise<void>
}

export const useAuthStore = create<AuthState>((set, get) => ({
  user: null,
  accessToken: localStorage.getItem('access_token'),
  refreshToken: localStorage.getItem('refresh_token'),
  isAuthenticated: !!localStorage.getItem('access_token'),
  isLoading: true,

  login: async (username: string, password: string) => {
    set({ isLoading: true })
    try {
      const tokens = await authApi.login(username, password)
      localStorage.setItem('access_token', tokens.access_token)
      localStorage.setItem('refresh_token', tokens.refresh_token)

      set({
        accessToken: tokens.access_token,
        refreshToken: tokens.refresh_token,
        isAuthenticated: true,
      })

      await get().fetchCurrentUser()
    } finally {
      set({ isLoading: false })
    }
  },

  logout: () => {
    localStorage.removeItem('access_token')
    localStorage.removeItem('refresh_token')
    set({
      user: null,
      accessToken: null,
      refreshToken: null,
      isAuthenticated: false,
      isLoading: false,
    })
  },

  fetchCurrentUser: async () => {
    try {
      const user = await authApi.getCurrentUser()
      set({ user, isAuthenticated: true })
    } catch {
      get().logout()
    }
  },

  initialize: async () => {
    const token = localStorage.getItem('access_token')
    if (token) {
      set({ isLoading: true })
      try {
        await get().fetchCurrentUser()
      } finally {
        set({ isLoading: false })
      }
    } else {
      set({ isLoading: false })
    }
  },
}))

