import React from 'react'
import { useQuery } from '@tanstack/react-query'
import { format } from 'date-fns'
import {
  Calendar,
  Layers,
  AlertCircle,
} from 'lucide-react'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { GradCamViewer } from '@/pages/assessments/components/GradCamViewer'
import { ProbabilityChart } from '@/pages/assessments/components/ProbabilityChart'
import { ClinicalInterpretationCard } from '@/pages/assessments/components/ClinicalInterpretationCard'
import { assessmentsApi } from '@/api/assessments'

interface AssessmentDetailModalProps {
  assessmentId: string | null
  isOpen: boolean
  onClose: () => void
}

export const AssessmentDetailModal: React.FC<AssessmentDetailModalProps> = ({
  assessmentId,
  isOpen,
  onClose,
}) => {
  const { data: assessment, isLoading, error } = useQuery({
    queryKey: ['assessment', assessmentId],
    queryFn: () => assessmentsApi.getById(assessmentId!),
    enabled: !!assessmentId && isOpen,
  })

  const formattedDate = assessment?.created_at
    ? format(new Date(assessment.created_at), 'MMMM dd, yyyy • HH:mm:ss')
    : ''

  const displayGradCamOverlay = assessment?.overlay_base64
    ? `data:image/png;base64,${assessment.overlay_base64}`
    : assessment?.gradcam_url || null

  return (
    <Dialog open={isOpen} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-w-5xl max-h-[92vh] overflow-y-auto p-6 bg-card border-border sm:rounded-xl">
        <DialogHeader className="border-b border-border/80 pb-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pr-6">
            <div className="space-y-1">
              <div className="flex items-center gap-2.5">
                <div className="size-8 rounded-lg bg-cyan-600 text-white flex items-center justify-center font-bold text-sm">
                  CXR
                </div>
                <DialogTitle className="text-xl font-bold tracking-tight text-foreground">
                  Patient Assessment Review
                </DialogTitle>
                {assessment && (
                  <Badge variant="outline" className="font-mono text-xs">
                    {assessment.patient_id}
                  </Badge>
                )}
              </div>
              <DialogDescription className="text-xs text-muted-foreground flex flex-wrap items-center gap-x-4 gap-y-1 pt-0.5">
                {formattedDate && (
                  <span className="flex items-center gap-1">
                    <Calendar className="size-3 text-cyan-600" />
                    <span>{formattedDate}</span>
                  </span>
                )}
                {assessment && (
                  <span className="flex items-center gap-1 font-mono">
                    <Layers className="size-3 text-cyan-600" />
                    <span>Model: {assessment.model_version}</span>
                  </span>
                )}
              </DialogDescription>
            </div>

            <div className="flex items-center gap-2 self-start sm:self-auto">
              <Badge
                variant={
                  assessment?.status === 'complete'
                    ? 'success'
                    : assessment?.status === 'error'
                    ? 'destructive'
                    : 'warning'
                }
                className="capitalize text-xs font-semibold"
              >
                {assessment?.status || 'Loading...'}
              </Badge>
            </div>
          </div>
        </DialogHeader>

        {isLoading && (
          <div className="py-24 flex flex-col items-center justify-center space-y-3">
            <div className="size-8 rounded-full border-2 border-cyan-600 border-t-transparent animate-spin" />
            <p className="text-xs text-muted-foreground font-mono animate-pulse">
              Retrieving radiograph & Grad-CAM telemetry from MinIO & PostgreSQL...
            </p>
          </div>
        )}

        {error && (
          <div className="py-16 text-center space-y-3">
            <div className="size-10 rounded-full bg-destructive/10 text-destructive flex items-center justify-center mx-auto">
              <AlertCircle className="size-5" />
            </div>
            <p className="text-sm font-semibold text-foreground">
              Failed to load assessment details
            </p>
            <p className="text-xs text-muted-foreground max-w-sm mx-auto">
              The record or associated image object could not be retrieved from object storage.
            </p>
            <Button variant="outline" size="sm" onClick={onClose} className="mt-2 text-xs">
              Close Window
            </Button>
          </div>
        )}

        {assessment && (
          <div className="space-y-6 pt-2">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* Left Column: Visual Saliency & Heatmap (7 cols) */}
              <div className="lg:col-span-7 space-y-4">
                <GradCamViewer
                  originalImageUrl={assessment.image_url || null}
                  gradcamOverlayUrl={displayGradCamOverlay}
                  predictedClass={assessment.prediction}
                />
              </div>

              {/* Right Column: Protocols, Notes, Probability (5 cols) */}
              <div className="lg:col-span-5 space-y-4">
                <ClinicalInterpretationCard
                  assessmentId={assessment.id}
                  prediction={assessment.prediction}
                  confidence={assessment.confidence}
                  initialNotes={assessment.notes}
                  modelVersion={assessment.model_version}
                  patientId={assessment.patient_id}
                />

                <ProbabilityChart
                  probabilities={assessment.probabilities}
                  predictedClass={assessment.prediction}
                />
              </div>
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  )
}
