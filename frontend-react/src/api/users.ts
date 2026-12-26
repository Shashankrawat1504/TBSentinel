import { apiClient } from './client'
import type {
  User,
  CreateUserPayload,
  UpdateUserPayload,
  ResetPasswordPayload,
} from '@/types'

export const usersApi = {
  getUsers: async (): Promise<User[]> => {
    const response = await apiClient.get<User[]>('/api/v1/users/')
    return response.data
  },

  getUser: async (id: string): Promise<User> => {
    const response = await apiClient.get<User>(`/api/v1/users/${id}`)
    return response.data
  },

  createUser: async (payload: CreateUserPayload): Promise<User> => {
    const response = await apiClient.post<User>('/api/v1/users/', payload)
    return response.data
  },

  updateUser: async (id: string, payload: UpdateUserPayload): Promise<User> => {
    const response = await apiClient.patch<User>(`/api/v1/users/${id}`, payload)
    return response.data
  },

  resetPassword: async (
    id: string,
    payload: ResetPasswordPayload
  ): Promise<User> => {
    const response = await apiClient.post<User>(
      `/api/v1/users/${id}/reset-password`,
      payload
    )
    return response.data
  },
}

