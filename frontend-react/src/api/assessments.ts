import { apiClient } from './client'
import type {
  AssessmentDetail,
  AssessmentListResponse,
  AssessmentStats,
  HealthResponse,
} from '@/types'

export const assessmentsApi = {
  create: async (patientId: string, imageFile: File, notes?: string): Promise<AssessmentDetail> => {
    const formData = new FormData()
    formData.append('patient_id', patientId)
    formData.append('image', imageFile)
    if (notes) {
      formData.append('notes', notes)
    }

    const response = await apiClient.post<AssessmentDetail>(
      '/api/v1/assessments/',
      formData,
      {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      }
    )
    return response.data
  },

  list: async (
    limit = 20,
    offset = 0,
    filters?: {
      patientId?: string
      prediction?: string
      status?: string
      search?: string
      minConfidence?: number
    }
  ): Promise<AssessmentListResponse> => {
    const params = new URLSearchParams({ limit: limit.toString(), offset: offset.toString() })
    if (filters?.patientId) {
      params.append('patient_id', filters.patientId)
    }
    if (filters?.prediction) {
      params.append('prediction', filters.prediction)
    }
    if (filters?.status) {
      params.append('status', filters.status)
    }
    if (filters?.search) {
      params.append('search', filters.search)
    }
    if (filters?.minConfidence !== undefined) {
      params.append('min_confidence', filters.minConfidence.toString())
    }

    const response = await apiClient.get<AssessmentListResponse>(`/api/v1/assessments/?${params.toString()}`)
    return response.data
  },

  getById: async (id: string): Promise<AssessmentDetail> => {
    const response = await apiClient.get<AssessmentDetail>(`/api/v1/assessments/${id}`)
    return response.data
  },

  updateNotes: async (id: string, notes: string): Promise<AssessmentDetail> => {
    const response = await apiClient.patch<AssessmentDetail>(`/api/v1/assessments/${id}/notes`, { notes })
    return response.data
  },

  getImageUrl: async (id: string): Promise<{ url: string; expires_in: string }> => {
    const response = await apiClient.get<{ url: string; expires_in: string }>(`/api/v1/assessments/${id}/image-url`)
    return response.data
  },

  getGradcamUrl: async (id: string): Promise<{ url: string; expires_in: string }> => {
    const response = await apiClient.get<{ url: string; expires_in: string }>(`/api/v1/assessments/${id}/gradcam-url`)
    return response.data
  },

  getHealth: async (): Promise<HealthResponse> => {
    const response = await apiClient.get<HealthResponse>('/health')
    return response.data
  },

  getStats: async (): Promise<AssessmentStats> => {
    const response = await apiClient.get<AssessmentStats>('/api/v1/assessments/stats')
    return response.data
  },
}

