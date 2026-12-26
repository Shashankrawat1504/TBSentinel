import React, { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  FilePlus2,
  RefreshCw,
  Sparkles,
  AlertCircle,
  History,
  CheckCircle2,
  Dice5,
  RotateCcw,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Badge } from '@/components/ui/badge'
import { Textarea } from '@/components/ui/textarea'
import { ImageDropzone } from './components/ImageDropzone'
import { ProbabilityChart } from './components/ProbabilityChart'
import { GradCamViewer } from './components/GradCamViewer'
import { ClinicalInterpretationCard } from './components/ClinicalInterpretationCard'
import { assessmentsApi } from '@/api/assessments'
import type { AssessmentDetail } from '@/types'

export const NewAssessmentPage: React.FC = () => {
  const [patientId, setPatientId] = useState('')
  const [initialNotes, setInitialNotes] = useState('')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)

  // Submission state
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [submissionStep, setSubmissionStep] = useState<string>('')
  const [error, setError] = useState<string | null>(null)

  // Completed assessment
  const [assessment, setAssessment] = useState<AssessmentDetail | null>(null)
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null)

  const generateRandomPatientId = () => {
    const year = new Date().getFullYear()
    const num = Math.floor(1000 + Math.random() * 9000)
    setPatientId(`PT-${year}-${num}`)
  }

  const handleFileChange = (file: File | null) => {
    setSelectedFile(file)
    setError(null)
    if (file) {
      setLocalPreviewUrl(URL.createObjectURL(file))
    } else {
      setLocalPreviewUrl(null)
    }
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!selectedFile) {
      setError('Please select or drop a chest X-ray image.')
      return
    }
    if (!patientId.trim()) {
      setError('Please provide a de-identified patient ID.')
      return
    }

    setError(null)
    setIsSubmitting(true)

    try {
      setSubmissionStep('Uploading radiography and running EfficientNet-B3 inference...')

      const data = await assessmentsApi.create(
        patientId.trim(),
        selectedFile,
        initialNotes.trim() || undefined
      )

      setSubmissionStep('Finalizing Grad-CAM heatmap visualization...')
      setAssessment(data)
    } catch (err: unknown) {
      console.error('Assessment submission failed:', err)
      if (err && typeof err === 'object' && 'response' in err) {
        const axiosErr = err as { response?: { data?: { detail?: string } } }
        setError(axiosErr.response?.data?.detail || 'Inference engine failed to process image.')
      } else {
        setError('Network error: Unable to communicate with TBSentinel backend.')
      }
    } finally {
      setIsSubmitting(false)
      setSubmissionStep('')
    }
  }

  const handleReset = () => {
    setAssessment(null)
    setSelectedFile(null)
    setLocalPreviewUrl(null)
    setPatientId('')
    setInitialNotes('')
    setError(null)
  }

  // Active image and Grad-CAM URLs
  const displayRawImage = assessment?.image_url || localPreviewUrl
  const displayGradCamOverlay = assessment?.overlay_base64
    ? `data:image/png;base64,${assessment.overlay_base64}`
    : assessment?.gradcam_url || null

  return (
    <div className="space-y-8 max-w-7xl mx-auto pb-12">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-border pb-6">
        <div>
          <div className="flex items-center gap-2">
            <div className="size-8 rounded-lg bg-cyan-600 text-white flex items-center justify-center shadow-sm">
              <FilePlus2 className="size-4" />
            </div>
            <h2 className="text-2xl font-bold tracking-tight text-foreground">
              New CXR Screening Assessment
            </h2>
          </div>
          <p className="text-xs text-muted-foreground mt-1 max-w-2xl">
            Upload posteroanterior (PA) or anteroposterior (AP) chest radiographs for automated multi-class triage (Normal, TB, Pneumonia) and visual Grad-CAM activation mapping.
          </p>
        </div>

        {assessment && (
          <div className="flex items-center gap-3">
            <Button
              variant="outline"
              size="sm"
              onClick={handleReset}
              className="text-xs h-9"
            >
              <RotateCcw className="size-3.5 mr-1.5" />
              New Patient
            </Button>
            <Button asChild size="sm" className="bg-cyan-600 hover:bg-cyan-700 text-white text-xs h-9">
              <Link to="/history">
                <History className="size-3.5 mr-1.5" />
                View in Records
              </Link>
            </Button>
          </div>
        )}
      </div>

      {/* Main Flow: Split Intake vs Results */}
      {!assessment ? (
        <form onSubmit={handleSubmit}>
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            {/* Left Column: Image Upload (7 cols) */}
            <div className="lg:col-span-7 space-y-4">
              <Card className="bg-card">
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm font-semibold">
                    1. Radiograph Intake
                  </CardTitle>
                  <CardDescription className="text-xs">
                    Drop chest X-ray DICOM export, JPEG, or PNG radiograph.
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <ImageDropzone
                    onFileSelect={handleFileChange}
                    disabled={isSubmitting}
                    selectedFile={selectedFile}
                  />
                </CardContent>
              </Card>
            </div>

            {/* Right Column: Patient Information & Execution (5 cols) */}
            <div className="lg:col-span-5 space-y-5">
              <Card className="bg-card">
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm font-semibold">
                    2. Patient & Clinical Context
                  </CardTitle>
                  <CardDescription className="text-xs">
                    De-identified identifier for clinical record tracking.
                  </CardDescription>
                </CardHeader>

                <CardContent className="space-y-4">
                  {error && (
                    <div className="p-3 rounded-lg bg-destructive/10 border border-destructive/20 text-destructive text-xs flex items-center gap-2">
                      <AlertCircle className="size-4 shrink-0" />
                      <span>{error}</span>
                    </div>
                  )}

                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <Label htmlFor="patient-id" className="text-xs font-semibold">
                        De-identified Patient ID <span className="text-destructive">*</span>
                      </Label>
                      <button
                        type="button"
                        onClick={generateRandomPatientId}
                        disabled={isSubmitting}
                        className="text-[11px] text-cyan-600 hover:text-cyan-700 flex items-center gap-1 font-medium transition-colors cursor-pointer"
                      >
                        <Dice5 className="size-3" />
                        Generate ID
                      </button>
                    </div>
                    <Input
                      id="patient-id"
                      type="text"
                      placeholder="e.g. PT-2026-0812"
                      value={patientId}
                      onChange={(e) => setPatientId(e.target.value)}
                      disabled={isSubmitting}
                      className="font-mono text-xs h-9"
                      required
                    />
                    <p className="text-[10px] text-muted-foreground">
                      Do not input identifying patient data (HIPAA / GDPR privacy compliance).
                    </p>
                  </div>

                  <div className="space-y-1.5">
                    <Label htmlFor="initial-notes" className="text-xs font-semibold">
                      Clinical Indication (Optional)
                    </Label>
                    <Textarea
                      id="initial-notes"
                      placeholder="e.g. Chronic productive cough, hemoptysis, unexplained weight loss, night sweats..."
                      value={initialNotes}
                      onChange={(e) => setInitialNotes(e.target.value)}
                      disabled={isSubmitting}
                      rows={3}
                      className="text-xs leading-relaxed"
                    />
                  </div>

                  <div className="pt-2">
                    <Button
                      type="submit"
                      disabled={isSubmitting || !selectedFile || !patientId.trim()}
                      className="w-full h-11 bg-cyan-600 hover:bg-cyan-700 text-white font-semibold shadow-md transition-all text-xs"
                    >
                      {isSubmitting ? (
                        <div className="flex items-center gap-2">
                          <RefreshCw className="size-4 animate-spin" />
                          <span>{submissionStep || 'Running Clinical AI Pipeline...'}</span>
                        </div>
                      ) : (
                        <div className="flex items-center gap-2">
                          <Sparkles className="size-4" />
                          <span>Run Diagnostic Screening & Explainability</span>
                        </div>
                      )}
                    </Button>
                  </div>
                </CardContent>
              </Card>

              {/* Research Protocol Notice */}
              <div className="rounded-xl border border-border/60 bg-muted/20 p-4 text-[11px] text-muted-foreground space-y-1 leading-relaxed">
                <div className="flex items-center gap-1.5 font-semibold text-foreground">
                  <CheckCircle2 className="size-3.5 text-cyan-600" />
                  <span>Pipeline Execution Flow:</span>
                </div>
                <p>
                  1. Image payload is evaluated against the <code>tb_efficientnet_b3</code> deep convolutional backbone.
                </p>
                <p>
                  2. Gradient activations are extracted from top-level feature maps via Grad-CAM with Turbo colormap rendering.
                </p>
                <p>
                  3. Assessment record, probabilities, and presigned links are securely synchronized with PostgreSQL and MinIO.
                </p>
              </div>
            </div>
          </div>
        </form>
      ) : (
        /* Completed Assessment Results View */
        <div className="space-y-8 animate-in fade-in-50 duration-300">
          {/* Status banner */}
          <div className="p-3.5 rounded-xl border border-emerald-500/30 bg-emerald-500/10 text-emerald-800 dark:text-emerald-300 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-3 shadow-xs">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="size-4 shrink-0 text-emerald-600" />
              <span>
                Assessment completed successfully for Patient <strong>{assessment.patient_id}</strong>. Record ID:{' '}
                <code className="font-mono text-[11px]">{assessment.id}</code>
              </span>
            </div>
            <Badge variant="outline" className="text-[11px] bg-background/80 self-start sm:self-auto font-mono">
              Status: Complete
            </Badge>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            {/* Left Column: Visual Explainability (7 cols) */}
            <div className="lg:col-span-7 space-y-6">
              <GradCamViewer
                originalImageUrl={displayRawImage}
                gradcamOverlayUrl={displayGradCamOverlay}
                predictedClass={assessment.prediction}
              />
            </div>

            {/* Right Column: Probabilities & Clinical Protocol (5 cols) */}
            <div className="lg:col-span-5 space-y-6">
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
    </div>
  )
}
