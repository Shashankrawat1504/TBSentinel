export type UserRole = 'admin' | 'clinician' | 'researcher'

export interface User {
  id: string
  username: string
  email: string
  role: UserRole
  full_name: string | null
  is_active: boolean
  must_change_password?: boolean
  created_at: string
}

export interface CreateUserPayload {
  username: string
  email: string
  password: string
  role: UserRole
  full_name?: string | null
}

export interface UpdateUserPayload {
  role?: UserRole
  is_active?: boolean
  full_name?: string | null
}

export interface ResetPasswordPayload {
  new_password: string
}

export interface TokenResponse {
  access_token: string
  refresh_token: string
  token_type: string
  expires_in: number
}

export type AssessmentStatus = 'pending' | 'complete' | 'error'

export interface AssessmentSummary {
  id: string
  patient_id: string
  prediction: string | null
  confidence: number | null
  status: AssessmentStatus
  model_version: string
  created_at: string
  notes?: string | null
  created_by?: string | null
}

export interface AssessmentDetail extends AssessmentSummary {
  probabilities: Record<string, number> | null
  notes: string | null
  image_key: string
  gradcam_key: string | null
  created_by: string
  image_url?: string | null
  gradcam_url?: string | null
  overlay_base64?: string | null
}

export interface AssessmentListResponse {
  items: AssessmentSummary[]
  total: number
  limit: number
}

export interface HealthResponse {
  status: string
  model_loaded: boolean
  checkpoint_path: string | null
  device: string
  task: string | null
  class_names: string[]
  num_classes: number
}


export interface AssessmentStats {
  total_assessments: number
  normal_count: number
  tb_count: number
  pneumonia_count: number
  other_count: number
  avg_confidence: number
  assessments_today: number
  assessments_this_week: number
  status_breakdown: Record<string, number>
  minio_online: boolean
}

export interface HospitalNode {
  id: string
  name: string
  location: string
  role: string
  total_samples: number
  tb_samples: number
  nontb_samples: number
  data_split: string
  connection_status: string
  data_skew_description: string
}

export interface FederationOverview {
  framework: string
  model_architecture: string
  aggregation_server: string
  partition_strategy: string
  total_distributed_samples: number
  validation_strategy: string
  nodes: HospitalNode[]
}

export interface FederationModelBenchmark {
  name: string
  key: string
  strategy: string
  accuracy: number
  macro_f1: number
  auc: number
  sensitivity: number
  specificity: number
  confusion_matrix: number[][]
  rounds: number | null
  samples: number
  source: string
  delta?: {
    accuracy: number
    macro_f1: number
    auc: number
    sensitivity: number
    specificity: number
  }
}

export interface FederationBenchmarksResponse {
  models: FederationModelBenchmark[]
  evaluation_dataset: string
  notes: string
}

export interface RoundConvergenceMetric {
  round: number
  loss: number
  accuracy: number
  macro_f1: number
  auc: number
  sensitivity: number
  specificity: number
}

export interface FederationHistoryResponse {
  fedavg_history: RoundConvergenceMetric[]
  fedprox_history: RoundConvergenceMetric[]
}

export interface SimulationConfig {
  strategy: 'fedavg' | 'fedprox'
  num_rounds: number
  num_clients: number
  local_epochs: number
  proximal_mu: number
  learning_rate: number
  batch_size: number
}

export interface SimulationStatusResponse {
  status: 'idle' | 'running' | 'completed' | 'error'
  strategy: string
  current_round: number
  total_rounds: number
  progress_percentage: number
  active_client: string | null
  latest_metrics: RoundConvergenceMetric | null
  round_history: RoundConvergenceMetric[]
  logs: string[]
  started_at: number | null
  completed_at: number | null
}
