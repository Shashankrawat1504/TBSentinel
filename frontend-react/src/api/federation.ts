import { apiClient } from './client'
import type {
  FederationOverview,
  FederationBenchmarksResponse,
  FederationHistoryResponse,
  SimulationConfig,
  SimulationStatusResponse,
} from '@/types'

export const federationApi = {
  getOverview: async (): Promise<FederationOverview> => {
    const response = await apiClient.get<FederationOverview>('/api/v1/federation/overview')
    return response.data
  },

  getBenchmarks: async (): Promise<FederationBenchmarksResponse> => {
    const response = await apiClient.get<FederationBenchmarksResponse>('/api/v1/federation/benchmarks')
    return response.data
  },

  getHistory: async (): Promise<FederationHistoryResponse> => {
    const response = await apiClient.get<FederationHistoryResponse>('/api/v1/federation/history')
    return response.data
  },

  startSimulation: async (config: SimulationConfig): Promise<{ status: string; message: string }> => {
    const response = await apiClient.post<{ status: string; message: string }>(
      '/api/v1/federation/simulate',
      config
    )
    return response.data
  },

  getStatus: async (): Promise<SimulationStatusResponse> => {
    const response = await apiClient.get<SimulationStatusResponse>('/api/v1/federation/status')
    return response.data
  },
}

