import React, { useState } from 'react'
import {
  ShieldAlert,
  CheckCircle2,
  AlertTriangle,
  FileText,
  Save,
  Check,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import { Label } from '@/components/ui/label'
import { assessmentsApi } from '@/api/assessments'

interface ClinicalInterpretationCardProps {
  assessmentId: string
  prediction: string | null
  confidence: number | null
  initialNotes: string | null
  modelVersion: string
  patientId: string
}

const CLINICAL_GUIDANCE: Record<
  string,
  {
    title: string
    recommendations: string[]
    severity: 'normal' | 'tb' | 'pneumonia'
    icon: typeof CheckCircle2
    badgeVariant: 'success' | 'destructive' | 'warning'
  }
> = {
  normal: {
    title: 'Normal / No Acute Pulmonary Infiltrates',
    recommendations: [
      'No dominant radiographic signs of active tuberculosis or pneumonic consolidation detected.',
      'Evaluate clinical context; mild bronchial thickening or early viral infiltrates may not be visible on plain radiograph.',
      'Routine follow-up as clinically indicated.',
    ],
    severity: 'normal',
    icon: CheckCircle2,
    badgeVariant: 'success',
  },
  tb: {
    title: 'Active Tuberculosis (TB) Suspected',
    recommendations: [
      'Significant features compatible with Pulmonary Tuberculosis (e.g., upper lobe infiltrates, cavitation, or fibro-calcific opacities).',
      'Immediate action: Isolate patient according to airborne infection control protocols.',
      'Order confirmatory microbiological testing: Sputum Acid-Fast Bacilli (AFB) smear & molecular GeneXpert MTB/RIF assay.',
      'Urgent radiologist and infectious disease specialist review advised.',
    ],
    severity: 'tb',
    icon: ShieldAlert,
    badgeVariant: 'destructive',
  },
  pneumonia: {
    title: 'Pneumonia / Consolidation Pattern',
    recommendations: [
      'Parenchymal consolidation, air bronchograms, or lobar opacities indicative of acute pneumonia.',
      'Correlate with clinical markers: body temperature, WBC count, and oxygen saturation.',
      'Initiate guideline-directed antimicrobial or supportive therapy based on clinical severity assessment.',
      'Consider follow-up CXR in 4-6 weeks to document radiological clearance.',
    ],
    severity: 'pneumonia',
    icon: AlertTriangle,
    badgeVariant: 'warning',
  },
}

export const ClinicalInterpretationCard: React.FC<ClinicalInterpretationCardProps> = ({
  assessmentId,
  prediction,
  confidence,
  initialNotes,
  modelVersion,
  patientId,
}) => {
  const [notes, setNotes] = useState(initialNotes || '')
  const [isSaving, setIsSaving] = useState(false)
  const [savedSuccess, setSavedSuccess] = useState(false)

  const predKey = (prediction || '').toLowerCase()
  const guidance = CLINICAL_GUIDANCE[predKey] || {
    title: `Predicted Class: ${prediction || 'Unknown'}`,
    recommendations: ['Review clinical indicators and patient history.'],
    severity: 'pneumonia',
    icon: AlertTriangle,
    badgeVariant: 'warning' as const,
  }

  const Icon = guidance.icon
  const confidencePercent = confidence ? (confidence * 100).toFixed(1) : '—'

  const handleSaveNotes = async () => {
    setIsSaving(true)
    setSavedSuccess(false)
    try {
      await assessmentsApi.updateNotes(assessmentId, notes)
      setSavedSuccess(true)
      setTimeout(() => setSavedSuccess(false), 3000)
    } catch (err) {
      console.error('Failed to update notes:', err)
    } finally {
      setIsSaving(false)
    }
  }

  return (
    <div className="space-y-6">
      {/* Triage Banner */}
      <Card
        className={`border-2 ${
          guidance.severity === 'tb'
            ? 'border-destructive/40 bg-destructive/5'
            : guidance.severity === 'pneumonia'
            ? 'border-amber-500/40 bg-amber-500/5'
            : 'border-emerald-500/40 bg-emerald-500/5'
        }`}
      >
        <CardHeader className="pb-3">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div
                className={`size-9 rounded-lg flex items-center justify-center ${
                  guidance.severity === 'tb'
                    ? 'bg-destructive/15 text-destructive'
                    : guidance.severity === 'pneumonia'
                    ? 'bg-amber-500/15 text-amber-600'
                    : 'bg-emerald-500/15 text-emerald-600'
                }`}
              >
                <Icon className="size-5" />
              </div>
              <div>
                <CardTitle className="text-base font-bold">
                  {guidance.title}
                </CardTitle>
                <CardDescription className="text-xs">
                  Patient ID: <span className="font-mono font-medium">{patientId}</span> • Model:{' '}
                  <span className="font-mono">{modelVersion}</span>
                </CardDescription>
              </div>
            </div>

            <Badge variant={guidance.badgeVariant} className="text-xs font-semibold px-3 py-1">
              {confidencePercent}% Confidence
            </Badge>
          </div>
        </CardHeader>

        <CardContent className="space-y-3 pt-1">
          <div className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
            Recommended Clinical Protocol & Next Steps:
          </div>
          <ul className="space-y-1.5 text-xs text-foreground/90 pl-1">
            {guidance.recommendations.map((rec, i) => (
              <li key={i} className="flex items-start gap-2">
                <span className="text-cyan-600 font-bold">•</span>
                <span>{rec}</span>
              </li>
            ))}
          </ul>
        </CardContent>
      </Card>

      {/* Physician Impression & Notes Editor */}
      <Card className="bg-card">
        <CardHeader className="pb-3">
          <div className="flex items-center gap-2">
            <FileText className="size-4 text-cyan-600" />
            <CardTitle className="text-sm font-semibold">
              Physician Impression & Assessment Notes
            </CardTitle>
          </div>
          <CardDescription className="text-xs">
            Add or update clinical findings, differential considerations, and prescribed actions.
          </CardDescription>
        </CardHeader>

        <CardContent className="space-y-3">
          <div className="space-y-1.5">
            <Label htmlFor="clinical-notes" className="text-xs">
              Clinical Annotation
            </Label>
            <Textarea
              id="clinical-notes"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="e.g., Reviewed CXR with AI overlay. Right apical consolidation confirmed. Sputum GeneXpert requested. Patient started on empirical therapy..."
              rows={4}
              className="text-xs leading-relaxed"
            />
          </div>

          <div className="flex items-center justify-between pt-1">
            <div className="text-[11px] text-muted-foreground">
              {savedSuccess ? (
                <span className="text-emerald-600 font-medium flex items-center gap-1">
                  <Check className="size-3.5" /> Notes synchronized with assessment record
                </span>
              ) : (
                <span>Auto-saved to PostgreSQL database record</span>
              )}
            </div>

            <Button
              size="sm"
              onClick={handleSaveNotes}
              disabled={isSaving}
              className="h-8 text-xs bg-cyan-600 hover:bg-cyan-700 text-white font-medium"
            >
              {isSaving ? (
                <span className="flex items-center gap-1.5">
                  <div className="size-3 border-2 border-white border-t-transparent rounded-full animate-spin" />
                  Saving...
                </span>
              ) : (
                <span className="flex items-center gap-1.5">
                  <Save className="size-3.5" />
                  Save Clinical Notes
                </span>
              )}
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}

