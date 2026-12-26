import React, { useState } from 'react'
import {
  Maximize2,
  Download,
  Layers,
  Columns,
  Image as ImageIcon,
  Info,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'

interface GradCamViewerProps {
  originalImageUrl: string | null
  gradcamOverlayUrl: string | null
  predictedClass?: string | null
}

export const GradCamViewer: React.FC<GradCamViewerProps> = ({
  originalImageUrl,
  gradcamOverlayUrl,
  predictedClass,
}) => {
  const [viewMode, setViewMode] = useState<'overlay' | 'compare' | 'raw'>('overlay')
  const [isZoomed, setIsZoomed] = useState(false)

  const activeOverlay = gradcamOverlayUrl

  const handleDownload = () => {
    if (!activeOverlay) return
    const link = document.createElement('a')
    link.href = activeOverlay
    link.download = `tbsentinel-gradcam-${predictedClass || 'cxr'}.png`
    link.click()
  }

  return (
    <Card className="bg-card overflow-hidden">
      <CardHeader className="pb-3 border-b border-border/60">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <CardTitle className="text-sm font-semibold">
                Explainable AI (Grad-CAM Saliency)
              </CardTitle>
              <Badge variant="outline" className="text-[10px]">
                Target: {predictedClass?.toUpperCase() || 'TOP CLASS'}
              </Badge>
            </div>
            <CardDescription className="text-xs mt-0.5">
              Gradient-weighted Class Activation Mapping showing anatomical focus areas.
            </CardDescription>
          </div>

          <div className="flex items-center gap-2">
            <Tabs
              value={viewMode}
              onValueChange={(val) => setViewMode(val as 'overlay' | 'compare' | 'raw')}
            >
              <TabsList className="h-8">
                <TabsTrigger value="overlay" className="text-xs gap-1.5 px-2.5">
                  <Layers className="size-3.5" />
                  <span>Overlay</span>
                </TabsTrigger>
                <TabsTrigger value="compare" className="text-xs gap-1.5 px-2.5">
                  <Columns className="size-3.5" />
                  <span>Side-by-Side</span>
                </TabsTrigger>
                <TabsTrigger value="raw" className="text-xs gap-1.5 px-2.5">
                  <ImageIcon className="size-3.5" />
                  <span>Original</span>
                </TabsTrigger>
              </TabsList>
            </Tabs>

            {activeOverlay && (
              <Button
                variant="outline"
                size="icon"
                onClick={handleDownload}
                title="Download Heatmap"
                className="size-8"
              >
                <Download className="size-3.5" />
              </Button>
            )}

            <Button
              variant="outline"
              size="icon"
              onClick={() => setIsZoomed(!isZoomed)}
              title="Expand view"
              className="size-8"
            >
              <Maximize2 className="size-3.5" />
            </Button>
          </div>
        </div>
      </CardHeader>

      <CardContent className="p-4 space-y-4">
        {/* Main Display Canvas */}
        <div className="relative rounded-lg overflow-hidden border border-border/80 bg-slate-950 flex items-center justify-center min-h-[340px] max-h-[500px]">
          {viewMode === 'overlay' && (
            <div className="relative w-full h-full flex items-center justify-center p-2">
              {activeOverlay ? (
                <img
                  src={activeOverlay}
                  alt="Grad-CAM Overlay"
                  className="max-h-[460px] max-w-full object-contain rounded shadow-lg"
                />
              ) : originalImageUrl ? (
                <div className="relative">
                  <img
                    src={originalImageUrl}
                    alt="Original CXR"
                    className="max-h-[460px] max-w-full object-contain rounded"
                  />
                  <div className="absolute inset-0 bg-black/50 flex items-center justify-center">
                    <p className="text-xs text-white">Grad-CAM processing or unavailable</p>
                  </div>
                </div>
              ) : (
                <p className="text-xs text-muted-foreground">No image available</p>
              )}
            </div>
          )}

          {viewMode === 'raw' && (
            <div className="w-full h-full flex items-center justify-center p-2">
              {originalImageUrl ? (
                <img
                  src={originalImageUrl}
                  alt="Original Chest Radiograph"
                  className="max-h-[460px] max-w-full object-contain rounded shadow-lg"
                />
              ) : (
                <p className="text-xs text-muted-foreground">Original radiograph not available</p>
              )}
            </div>
          )}

          {viewMode === 'compare' && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 w-full h-full p-2">
              <div className="flex flex-col items-center justify-center bg-black/40 rounded p-2 border border-border/30">
                <span className="text-[11px] text-slate-300 font-mono mb-1.5">Original CXR</span>
                {originalImageUrl ? (
                  <img
                    src={originalImageUrl}
                    alt="Raw CXR"
                    className="max-h-[380px] max-w-full object-contain rounded"
                  />
                ) : (
                  <span className="text-xs text-muted-foreground">Unavailable</span>
                )}
              </div>

              <div className="flex flex-col items-center justify-center bg-black/40 rounded p-2 border border-border/30">
                <span className="text-[11px] text-cyan-300 font-mono mb-1.5">
                  Grad-CAM Attention ({predictedClass?.toUpperCase() || 'MODEL'})
                </span>
                {activeOverlay ? (
                  <img
                    src={activeOverlay}
                    alt="Grad-CAM Overlay"
                    className="max-h-[380px] max-w-full object-contain rounded"
                  />
                ) : (
                  <span className="text-xs text-muted-foreground">Heatmap unavailable</span>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Explainability Colormap & Clinical Legend */}
        <div className="rounded-lg bg-muted/40 border border-border/60 p-3 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="flex items-center gap-1.5 font-medium text-foreground">
              <Info className="size-3.5 text-cyan-600" />
              Turbo Saliency Colormap Legend:
            </span>
            <div className="flex items-center gap-2 font-mono text-[10px]">
              <span className="text-blue-500">Low Activation</span>
              <div className="w-24 h-2.5 rounded-full bg-gradient-to-r from-blue-600 via-green-500 via-yellow-400 to-red-600 shadow-inner" />
              <span className="text-red-500 font-bold">High Attention</span>
            </div>
          </div>
          <p className="text-[11px] text-muted-foreground leading-relaxed">
            Highlighted zones represent convolutional feature map activations that most strongly influenced the <strong>{predictedClass || 'diagnostic'}</strong> classification. Use this to verify whether the model is focusing on parenchymal infiltrates, cavitary lesions, or consolidation versus extraneous medical artifacts.
          </p>
        </div>
      </CardContent>

      {/* Expanded Modal */}
      {isZoomed && (
        <div
          className="fixed inset-0 z-50 bg-black/85 backdrop-blur-sm flex items-center justify-center p-6 cursor-zoom-out"
          onClick={() => setIsZoomed(false)}
        >
          <div className="max-w-4xl max-h-[90vh] bg-slate-900 border border-slate-800 rounded-xl p-4 shadow-2xl overflow-hidden flex flex-col items-center">
            <div className="w-full flex justify-between items-center mb-3 text-white text-xs">
              <span className="font-semibold">Grad-CAM Diagnostic Inspection Mode</span>
              <Button
                variant="ghost"
                size="sm"
                className="text-white hover:bg-white/20 h-7"
                onClick={() => setIsZoomed(false)}
              >
                Close (ESC)
              </Button>
            </div>
            <img
              src={viewMode === 'raw' && originalImageUrl ? originalImageUrl : (activeOverlay || originalImageUrl || '')}
              alt="High-resolution Inspection"
              className="max-h-[80vh] object-contain rounded"
            />
          </div>
        </div>
      )}
    </Card>
  )
}

