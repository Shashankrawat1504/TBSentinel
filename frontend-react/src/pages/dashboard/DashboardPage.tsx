import React, { useState } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  FilePlus2,
  Activity,
  ShieldAlert,
  CheckCircle2,
  AlertTriangle,
  Gauge,
  RefreshCw,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { MetricCard } from './components/MetricCard'
import { PredictionDistributionChart } from './components/PredictionDistributionChart'
import { SystemHealthCard } from './components/SystemHealthCard'
import { RecentAssessmentsTable } from './components/RecentAssessmentsTable'
import { AssessmentDetailModal } from '@/pages/history/components/AssessmentDetailModal'
import { assessmentsApi } from '@/api/assessments'
import { useAuthStore } from '@/store/authStore'

export const DashboardPage: React.FC = () => {
  const { user } = useAuthStore()
  const [selectedAssessmentId, setSelectedAssessmentId] = useState<string | null>(null)
  const [isDetailOpen, setIsDetailOpen] = useState(false)

  // 1. Fetch Aggregated Statistics
  const {
    data: stats,
    isLoading: isStatsLoading,
    refetch: refetchStats,
    isFetching: isStatsFetching,
  } = useQuery({
    queryKey: ['dashboard-stats'],
    queryFn: assessmentsApi.getStats,
    staleTime: 1000 * 30, // 30s
  })

  // 2. Fetch Recent Assessments
  const {
    data: recentData,
    isLoading: isRecentLoading,
    refetch: refetchRecent,
  } = useQuery({
    queryKey: ['recent-assessments'],
    queryFn: () => assessmentsApi.list(6, 0),
    staleTime: 1000 * 30,
  })

  // 3. Fetch System Health
  const { data: health } = useQuery({
    queryKey: ['system-health'],
    queryFn: assessmentsApi.getHealth,
    staleTime: 1000 * 60,
  })

  const handleInspectAssessment = (id: string) => {
    setSelectedAssessmentId(id)
    setIsDetailOpen(true)
  }

  const handleRefreshAll = () => {
    refetchStats()
    refetchRecent()
  }

  const total = stats?.total_assessments || 0
  const tbCount = stats?.tb_count || 0
  const pneumoniaCount = stats?.pneumonia_count || 0
  const normalCount = stats?.normal_count || 0
  const otherCount = stats?.other_count || 0
  const avgConfidence = stats?.avg_confidence
    ? `${(stats.avg_confidence * 100).toFixed(1)}%`
    : '—'

  return (
    <div className="space-y-8 max-w-7xl mx-auto pb-12">
      {/* Welcome & Status Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-border pb-6">
        <div>
          <div className="flex items-center gap-2.5">
            <h2 className="text-2xl font-bold tracking-tight text-foreground">
              Clinical Workspace
            </h2>
            <Badge variant="outline" className="font-mono text-xs capitalize">
              Role: {user?.role || 'Clinician'}
            </Badge>
          </div>
          <p className="text-xs text-muted-foreground mt-1">
            {user?.role === 'clinician'
              ? `Welcome back, ${user.full_name || user.username}. Displaying your evaluated patient records and diagnostic statistics.`
              : `Welcome back, ${user?.full_name || user?.username}. Institutional repository overview across all connected hospital nodes.`}
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <Button
            variant="outline"
            size="sm"
            onClick={handleRefreshAll}
            disabled={isStatsFetching}
            className="text-xs h-9"
          >
            <RefreshCw className={`size-3.5 mr-1.5 ${isStatsFetching ? 'animate-spin' : ''}`} />
            Refresh
          </Button>

          <Button asChild size="sm" className="bg-cyan-600 hover:bg-cyan-700 text-white text-xs h-9 shadow-xs">
            <Link to="/assessments/new">
              <FilePlus2 className="size-3.5 mr-1.5" />
              New CXR Screening
            </Link>
          </Button>
        </div>
      </div>

      {/* Top Clinical Metric KPIs */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        {/* Total Screenings */}
        <MetricCard
          title="Total Screenings"
          value={isStatsLoading ? '...' : total}
          description="Evaluated radiographs"
          icon={Activity}
          iconColor="text-cyan-600"
          iconBg="bg-cyan-500/10"
          trend={stats ? `${stats.assessments_today} today` : undefined}
        />

        {/* Tuberculosis Detections */}
        <MetricCard
          title="Tuberculosis (TB)"
          value={isStatsLoading ? '...' : tbCount}
          description={total > 0 ? `${Math.round((tbCount / total) * 100)}% of total cases` : 'No cases'}
          icon={ShieldAlert}
          iconColor="text-destructive"
          iconBg="bg-destructive/10"
          badgeText={tbCount > 0 ? 'High Priority' : undefined}
          badgeColor="bg-destructive/15 text-destructive"
        />

        {/* Pneumonia Infiltrates */}
        <MetricCard
          title="Pneumonia Cases"
          value={isStatsLoading ? '...' : pneumoniaCount}
          description={total > 0 ? `${Math.round((pneumoniaCount / total) * 100)}% of total cases` : 'No cases'}
          icon={AlertTriangle}
          iconColor="text-amber-600"
          iconBg="bg-amber-500/10"
        />

        {/* Normal Findings */}
        <MetricCard
          title="Normal Findings"
          value={isStatsLoading ? '...' : normalCount}
          description={total > 0 ? `${Math.round((normalCount / total) * 100)}% of total cases` : 'No cases'}
          icon={CheckCircle2}
          iconColor="text-emerald-600"
          iconBg="bg-emerald-500/10"
        />

        {/* Average Model Confidence */}
        <MetricCard
          title="Mean AI Confidence"
          value={isStatsLoading ? '...' : avgConfidence}
          description="EfficientNet-B3 certainty"
          icon={Gauge}
          iconColor="text-indigo-600"
          iconBg="bg-indigo-500/10"
          badgeText="Softmax"
          badgeColor="bg-indigo-500/15 text-indigo-700 dark:text-indigo-300"
        />
      </div>

      {/* Visual Analytics & System Telemetry Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Left 7 cols: Diagnostic Triage Distribution Donut */}
        <div className="lg:col-span-7">
          <PredictionDistributionChart
            normalCount={normalCount}
            tbCount={tbCount}
            pneumoniaCount={pneumoniaCount}
            otherCount={otherCount}
            total={total}
          />
        </div>

        {/* Right 5 cols: System Health & Infrastructure */}
        <div className="lg:col-span-5">
          <SystemHealthCard
            health={health}
            minioOnline={stats?.minio_online}
          />
        </div>
      </div>

      {/* Recent Screenings Activity Table */}
      <div className="space-y-4">
        <RecentAssessmentsTable
          assessments={recentData?.items || []}
          isLoading={isRecentLoading}
          onSelectAssessment={handleInspectAssessment}
        />
      </div>

      {/* Assessment Inspection Detail Modal */}
      <AssessmentDetailModal
        assessmentId={selectedAssessmentId}
        isOpen={isDetailOpen}
        onClose={() => {
          setIsDetailOpen(false)
          setSelectedAssessmentId(null)
          refetchStats()
          refetchRecent()
        }}
      />
    </div>
  )
}
