import React, { useState } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { format } from 'date-fns'
import {
  History,
  Search,
  RefreshCw,
  FilePlus2,
  FileText,
  ChevronLeft,
  ChevronRight,
  ShieldAlert,
  CheckCircle2,
  AlertTriangle,
  Eye,
  X,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Card, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { AssessmentDetailModal } from './components/AssessmentDetailModal'
import { assessmentsApi } from '@/api/assessments'
import { useAuthStore } from '@/store/authStore'
import type { AssessmentSummary } from '@/types'

const PREDICTION_FILTERS = [
  { label: 'All Diagnoses', value: '' },
  { label: 'Normal', value: 'normal', color: 'text-emerald-600' },
  { label: 'Tuberculosis', value: 'tb', color: 'text-destructive' },
  { label: 'Pneumonia', value: 'pneumonia', color: 'text-amber-600' },
]

export const HistoryPage: React.FC = () => {
  const { user } = useAuthStore()

  // Filtering state
  const [searchTerm, setSearchTerm] = useState('')
  const [predictionFilter, setPredictionFilter] = useState('')
  const [statusFilter, setStatusFilter] = useState('')

  // Pagination state
  const [page, setPage] = useState(0)
  const pageSize = 15

  // Detail Modal state
  const [selectedAssessmentId, setSelectedAssessmentId] = useState<string | null>(null)
  const [isDetailOpen, setIsDetailOpen] = useState(false)

  // Query assessments
  const {
    data,
    isLoading,
    isFetching,
    refetch,
    error,
  } = useQuery({
    queryKey: [
      'assessments',
      page,
      pageSize,
      searchTerm,
      predictionFilter,
      statusFilter,
    ],
    queryFn: () =>
      assessmentsApi.list(pageSize, page * pageSize, {
        search: searchTerm || undefined,
        prediction: predictionFilter || undefined,
        status: statusFilter || undefined,
      }),
    staleTime: 1000 * 30, // 30 seconds
  })

  const assessments = data?.items || []
  const total = data?.total || 0
  const totalPages = Math.ceil(total / pageSize)

  const handleRowClick = (id: string) => {
    setSelectedAssessmentId(id)
    setIsDetailOpen(true)
  }

  const handleClearFilters = () => {
    setSearchTerm('')
    setPredictionFilter('')
    setStatusFilter('')
    setPage(0)
  }

  const hasActiveFilters = !!searchTerm || !!predictionFilter || !!statusFilter

  const renderPredictionBadge = (prediction: string | null) => {
    const p = (prediction || '').toLowerCase()
    if (p.includes('normal')) {
      return (
        <Badge variant="success" className="text-xs font-semibold gap-1 py-0.5">
          <CheckCircle2 className="size-3" />
          <span>Normal</span>
        </Badge>
      )
    }
    if (p.includes('tb') || p.includes('tuberculosis')) {
      return (
        <Badge variant="destructive" className="text-xs font-semibold gap-1 py-0.5">
          <ShieldAlert className="size-3" />
          <span>Tuberculosis</span>
        </Badge>
      )
    }
    if (p.includes('pneumonia')) {
      return (
        <Badge variant="warning" className="text-xs font-semibold gap-1 py-0.5">
          <AlertTriangle className="size-3" />
          <span>Pneumonia</span>
        </Badge>
      )
    }
    return (
      <Badge variant="outline" className="text-xs">
        {prediction || 'Unclassified'}
      </Badge>
    )
  }

  return (
    <div className="space-y-6 max-w-7xl mx-auto pb-12">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-border pb-6">
        <div>
          <div className="flex items-center gap-2">
            <div className="size-8 rounded-lg bg-cyan-600 text-white flex items-center justify-center shadow-sm">
              <History className="size-4" />
            </div>
            <h2 className="text-2xl font-bold tracking-tight text-foreground">
              Patient Assessment Registry
            </h2>
          </div>
          <p className="text-xs text-muted-foreground mt-1">
            {user?.role === 'clinician'
              ? 'Showing clinical evaluations created under your clinician account.'
              : 'Institutional review repository: Access to all hospital node assessments (Admin / Research view).'}
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <Button
            variant="outline"
            size="sm"
            onClick={() => refetch()}
            disabled={isFetching}
            className="text-xs h-9"
          >
            <RefreshCw className={`size-3.5 mr-1.5 ${isFetching ? 'animate-spin' : ''}`} />
            Refresh
          </Button>

          <Button asChild size="sm" className="bg-cyan-600 hover:bg-cyan-700 text-white text-xs h-9">
            <Link to="/assessments/new">
              <FilePlus2 className="size-3.5 mr-1.5" />
              New Screening
            </Link>
          </Button>
        </div>
      </div>

      {/* Search & Filter Toolbar */}
      <Card className="bg-card">
        <CardContent className="p-4 space-y-3">
          <div className="flex flex-col md:flex-row gap-3">
            {/* Search Input */}
            <div className="relative flex-1">
              <Search className="absolute left-3 top-2.5 size-4 text-muted-foreground" />
              <Input
                type="text"
                placeholder="Search by Patient ID or Physician Notes..."
                value={searchTerm}
                onChange={(e) => {
                  setSearchTerm(e.target.value)
                  setPage(0)
                }}
                className="pl-9 h-9 text-xs"
              />
              {searchTerm && (
                <button
                  type="button"
                  onClick={() => setSearchTerm('')}
                  className="absolute right-2.5 top-2.5 text-muted-foreground hover:text-foreground cursor-pointer"
                >
                  <X className="size-3.5" />
                </button>
              )}
            </div>

            {/* Diagnostic Filter Buttons */}
            <div className="flex items-center gap-1.5 overflow-x-auto pb-1 md:pb-0">
              {PREDICTION_FILTERS.map((filter) => (
                <Button
                  key={filter.value}
                  type="button"
                  size="sm"
                  variant={predictionFilter === filter.value ? 'default' : 'outline'}
                  onClick={() => {
                    setPredictionFilter(filter.value)
                    setPage(0)
                  }}
                  className={`text-xs h-9 px-3 ${
                    predictionFilter === filter.value
                      ? 'bg-cyan-600 hover:bg-cyan-700 text-white font-semibold'
                      : 'text-muted-foreground'
                  }`}
                >
                  {filter.label}
                </Button>
              ))}

              {hasActiveFilters && (
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  onClick={handleClearFilters}
                  className="text-xs h-9 text-muted-foreground hover:text-destructive px-2.5"
                >
                  <X className="size-3 mr-1" />
                  Reset
                </Button>
              )}
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Main Table View */}
      <Card className="bg-card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-border bg-muted/30 text-[11px] font-semibold text-muted-foreground uppercase tracking-wider">
                <th className="py-3 px-4">Patient ID</th>
                <th className="py-3 px-4">Diagnostic Result</th>
                <th className="py-3 px-4">Confidence</th>
                <th className="py-3 px-4">Clinical Impression</th>
                <th className="py-3 px-4">Date Recorded</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>

            <tbody className="divide-y divide-border/60 text-xs">
              {isLoading ? (
                <tr>
                  <td colSpan={6} className="py-20 text-center">
                    <div className="flex flex-col items-center justify-center space-y-2">
                      <div className="size-7 rounded-full border-2 border-cyan-600 border-t-transparent animate-spin" />
                      <p className="text-xs text-muted-foreground font-mono">
                        Loading clinical records...
                      </p>
                    </div>
                  </td>
                </tr>
              ) : error ? (
                <tr>
                  <td colSpan={6} className="py-16 text-center">
                    <div className="text-destructive text-xs space-y-1">
                      <p className="font-semibold">Failed to fetch assessment records.</p>
                      <p className="text-muted-foreground">Please check database connectivity or refresh.</p>
                    </div>
                  </td>
                </tr>
              ) : assessments.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-20 text-center">
                    <div className="flex flex-col items-center justify-center space-y-3 max-w-sm mx-auto">
                      <div className="size-10 rounded-full bg-muted flex items-center justify-center text-muted-foreground">
                        <History className="size-5" />
                      </div>
                      <div className="space-y-1">
                        <p className="font-semibold text-foreground text-sm">
                          {hasActiveFilters ? 'No matching assessments found' : 'No records registered yet'}
                        </p>
                        <p className="text-xs text-muted-foreground leading-relaxed">
                          {hasActiveFilters
                            ? 'Try clearing or modifying your search and filter criteria.'
                            : 'Upload a patient chest X-ray to perform the first automated screening.'}
                        </p>
                      </div>
                      {hasActiveFilters ? (
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={handleClearFilters}
                          className="text-xs mt-2"
                        >
                          Clear Filters
                        </Button>
                      ) : (
                        <Button asChild size="sm" className="bg-cyan-600 hover:bg-cyan-700 text-white text-xs mt-2">
                          <Link to="/assessments/new">
                            <FilePlus2 className="size-3.5 mr-1.5" />
                            Start First Screening
                          </Link>
                        </Button>
                      )}
                    </div>
                  </td>
                </tr>
              ) : (
                assessments.map((item: AssessmentSummary) => {
                  const confidencePercent = item.confidence
                    ? (item.confidence * 100).toFixed(1)
                    : null

                  const formattedDate = item.created_at
                    ? format(new Date(item.created_at), 'MMM dd, yyyy • HH:mm')
                    : '—'

                  return (
                    <tr
                      key={item.id}
                      onClick={() => handleRowClick(item.id)}
                      className="hover:bg-muted/40 transition-colors cursor-pointer group"
                    >
                      {/* Patient ID */}
                      <td className="py-3 px-4 font-mono font-semibold text-foreground">
                        <div className="flex items-center gap-2">
                          <span className="size-2 rounded-full bg-cyan-600" />
                          <span>{item.patient_id}</span>
                        </div>
                      </td>

                      {/* Prediction Badge */}
                      <td className="py-3 px-4">
                        {renderPredictionBadge(item.prediction)}
                      </td>

                      {/* Confidence */}
                      <td className="py-3 px-4 font-mono">
                        {confidencePercent ? (
                          <div className="flex items-center gap-2">
                            <span className="font-semibold text-foreground">
                              {confidencePercent}%
                            </span>
                            <div className="w-16 h-1.5 bg-muted rounded-full overflow-hidden">
                              <div
                                className="h-full bg-cyan-600 rounded-full"
                                style={{ width: `${confidencePercent}%` }}
                              />
                            </div>
                          </div>
                        ) : (
                          <span className="text-muted-foreground">—</span>
                        )}
                      </td>

                      {/* Clinical Notes Snippet */}
                      <td className="py-3 px-4 max-w-[240px]">
                        {item.notes ? (
                          <p className="truncate text-muted-foreground text-xs flex items-center gap-1.5">
                            <FileText className="size-3 shrink-0 text-cyan-600" />
                            <span>{item.notes}</span>
                          </p>
                        ) : (
                          <span className="text-muted-foreground/50 text-[11px] italic">
                            No notes added
                          </span>
                        )}
                      </td>

                      {/* Date */}
                      <td className="py-3 px-4 text-muted-foreground font-mono text-[11px] whitespace-nowrap">
                        {formattedDate}
                      </td>

                      {/* Action */}
                      <td className="py-3 px-4 text-right">
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={(e) => {
                            e.stopPropagation()
                            handleRowClick(item.id)
                          }}
                          className="text-xs h-7 px-2.5 opacity-80 group-hover:opacity-100 group-hover:bg-cyan-500/10 group-hover:text-cyan-700 dark:group-hover:text-cyan-400"
                        >
                          <Eye className="size-3.5 mr-1" />
                          Inspect
                        </Button>
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination Footer */}
        {total > 0 && (
          <div className="p-4 border-t border-border flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-muted-foreground">
            <div>
              Showing <span className="font-medium text-foreground">{page * pageSize + 1}</span> to{' '}
              <span className="font-medium text-foreground">
                {Math.min((page + 1) * pageSize, total)}
              </span>{' '}
              of <span className="font-medium text-foreground">{total}</span> total records
            </div>

            <div className="flex items-center gap-2">
              <Button
                variant="outline"
                size="sm"
                onClick={() => setPage((p) => Math.max(0, p - 1))}
                disabled={page === 0}
                className="h-8 text-xs"
              >
                <ChevronLeft className="size-3.5 mr-1" />
                Previous
              </Button>

              <span className="px-2 font-mono text-xs text-foreground">
                Page {page + 1} of {Math.max(1, totalPages)}
              </span>

              <Button
                variant="outline"
                size="sm"
                onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                disabled={page >= totalPages - 1}
                className="h-8 text-xs"
              >
                Next
                <ChevronRight className="size-3.5 ml-1" />
              </Button>
            </div>
          </div>
        )}
      </Card>

      {/* Assessment Inspection Detail Modal */}
      <AssessmentDetailModal
        assessmentId={selectedAssessmentId}
        isOpen={isDetailOpen}
        onClose={() => {
          setIsDetailOpen(false)
          setSelectedAssessmentId(null)
          refetch() // Refresh registry table to reflect any notes updated in modal
        }}
      />
    </div>
  )
}
