import React from 'react'
import { Link } from 'react-router-dom'
import { format } from 'date-fns'
import {
  History,
  ArrowRight,
  Eye,
  ShieldAlert,
  CheckCircle2,
  AlertTriangle,
  FileText,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { AssessmentSummary } from '@/types'

interface RecentAssessmentsTableProps {
  assessments: AssessmentSummary[]
  isLoading: boolean
  onSelectAssessment: (id: string) => void
}

export const RecentAssessmentsTable: React.FC<RecentAssessmentsTableProps> = ({
  assessments,
  isLoading,
  onSelectAssessment,
}) => {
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
    <Card className="bg-card">
      <CardHeader className="pb-3 border-b border-border/60 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <History className="size-4 text-cyan-600" />
            <CardTitle className="text-sm font-semibold">
              Recent Clinical Screenings
            </CardTitle>
          </div>
          <CardDescription className="text-xs">
            Most recently evaluated chest radiographs in your scope.
          </CardDescription>
        </div>

        <Button asChild variant="ghost" size="sm" className="text-xs text-cyan-600 hover:text-cyan-700 h-8 gap-1">
          <Link to="/history">
            <span>View All in History</span>
            <ArrowRight className="size-3.5" />
          </Link>
        </Button>
      </CardHeader>

      <CardContent className="p-0">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-border bg-muted/20 text-[11px] font-semibold text-muted-foreground uppercase tracking-wider">
                <th className="py-2.5 px-4">Patient ID</th>
                <th className="py-2.5 px-4">Screening Result</th>
                <th className="py-2.5 px-4">Confidence</th>
                <th className="py-2.5 px-4">Clinical Impression</th>
                <th className="py-2.5 px-4">Timestamp</th>
                <th className="py-2.5 px-4 text-right">Action</th>
              </tr>
            </thead>

            <tbody className="divide-y divide-border/60">
              {isLoading ? (
                <tr>
                  <td colSpan={6} className="py-12 text-center text-muted-foreground font-mono">
                    <div className="flex items-center justify-center gap-2">
                      <div className="size-4 border-2 border-cyan-600 border-t-transparent rounded-full animate-spin" />
                      <span>Loading recent evaluations...</span>
                    </div>
                  </td>
                </tr>
              ) : assessments.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-12 text-center text-muted-foreground">
                    <p className="font-semibold text-foreground text-xs">No recent screenings available</p>
                    <p className="text-[11px] mt-0.5">Upload a chest radiograph to start evaluation.</p>
                  </td>
                </tr>
              ) : (
                assessments.slice(0, 6).map((item) => {
                  const confidencePercent = item.confidence
                    ? (item.confidence * 100).toFixed(1)
                    : null

                  const formattedDate = item.created_at
                    ? format(new Date(item.created_at), 'MMM dd, HH:mm')
                    : '—'

                  return (
                    <tr
                      key={item.id}
                      onClick={() => onSelectAssessment(item.id)}
                      className="hover:bg-muted/40 transition-colors cursor-pointer group"
                    >
                      <td className="py-3 px-4 font-mono font-semibold text-foreground">
                        {item.patient_id}
                      </td>

                      <td className="py-3 px-4">
                        {renderPredictionBadge(item.prediction)}
                      </td>

                      <td className="py-3 px-4 font-mono">
                        {confidencePercent ? (
                          <div className="flex items-center gap-2">
                            <span className="font-medium text-foreground">
                              {confidencePercent}%
                            </span>
                            <div className="w-12 h-1.5 bg-muted rounded-full overflow-hidden hidden sm:block">
                              <div
                                className="h-full bg-cyan-600 rounded-full"
                                style={{ width: `${confidencePercent}%` }}
                              />
                            </div>
                          </div>
                        ) : (
                          '—'
                        )}
                      </td>

                      <td className="py-3 px-4 max-w-[200px]">
                        {item.notes ? (
                          <span className="truncate flex items-center gap-1 text-muted-foreground">
                            <FileText className="size-3 text-cyan-600 shrink-0" />
                            <span className="truncate">{item.notes}</span>
                          </span>
                        ) : (
                          <span className="text-muted-foreground/40 italic">No notes</span>
                        )}
                      </td>

                      <td className="py-3 px-4 text-muted-foreground font-mono text-[11px] whitespace-nowrap">
                        {formattedDate}
                      </td>

                      <td className="py-3 px-4 text-right">
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={(e) => {
                            e.stopPropagation()
                            onSelectAssessment(item.id)
                          }}
                          className="h-7 px-2 text-xs opacity-80 group-hover:opacity-100 group-hover:text-cyan-600"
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
      </CardContent>
    </Card>
  )
}

