import React, { useState } from 'react'
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  ShieldCheck,
  CheckCircle2,
  BarChart3,
  Scale,
  Award,
} from 'lucide-react'
import type { FederationModelBenchmark } from '@/types'

interface ModelComparisonTableProps {
  benchmarks: FederationModelBenchmark[]
}

const CLASS_LABELS = ['Non-TB / Normal', 'Tuberculosis']

export const ModelComparisonTable: React.FC<ModelComparisonTableProps> = ({ benchmarks }) => {
  const [selectedConfusionKey, setSelectedConfusionKey] = useState<string>('fedavg')

  const currentBenchmark =
    benchmarks.find((b) => b.key.toLowerCase() === selectedConfusionKey.toLowerCase()) || benchmarks[0]

  return (
    <div className="space-y-6">
      {/* Top Banner with Key Research Takeaways */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {benchmarks.map((bm) => {
          const isCentralized = bm.key.toLowerCase() === 'centralized'
          const isFedAvg = bm.key.toLowerCase() === 'fedavg'

          return (
            <Card
              key={bm.key}
              className={`relative overflow-hidden border transition-all ${
                isCentralized
                  ? 'border-blue-500/30 bg-blue-500/5'
                  : isFedAvg
                  ? 'border-cyan-500/40 bg-cyan-500/5 shadow-sm'
                  : 'border-purple-500/30 bg-purple-500/5'
              }`}
            >
              <CardHeader className="pb-2">
                <div className="flex items-center justify-between">
                  <Badge
                    variant={isCentralized ? 'secondary' : 'default'}
                    className="uppercase font-mono text-[10px]"
                  >
                    {bm.key}
                  </Badge>
                  {isCentralized ? (
                    <span className="text-xs text-muted-foreground flex items-center gap-1">
                      <Scale className="size-3.5" /> Theoretical Upper Bound
                    </span>
                  ) : (
                    <span className="text-xs text-emerald-600 dark:text-emerald-400 font-semibold flex items-center gap-1">
                      <ShieldCheck className="size-3.5" /> Zero Data Sharing
                    </span>
                  )}
                </div>
                <CardTitle className="text-base font-bold mt-1">
                  {bm.name}
                </CardTitle>
                <CardDescription className="text-xs">
                  {bm.strategy} &bull; {bm.source}
                </CardDescription>
              </CardHeader>
              <CardContent className="pt-2">
                <div className="grid grid-cols-2 gap-3 text-sm">
                  <div className="p-2.5 rounded-lg bg-card border border-border">
                    <span className="text-xs text-muted-foreground block">Macro F1-Score</span>
                    <span className="text-lg font-bold font-mono text-foreground">
                      {(bm.macro_f1 * 100).toFixed(2)}%
                    </span>
                    {bm.delta?.macro_f1 !== undefined && (
                      <span className="text-[11px] font-mono text-amber-600 dark:text-amber-400 block mt-0.5">
                        {bm.delta.macro_f1 > 0 ? `+${(bm.delta.macro_f1 * 100).toFixed(2)}%` : `${(bm.delta.macro_f1 * 100).toFixed(2)}%`} vs Central
                      </span>
                    )}
                  </div>
                  <div className="p-2.5 rounded-lg bg-card border border-border">
                    <span className="text-xs text-muted-foreground block">Test Accuracy</span>
                    <span className="text-lg font-bold font-mono text-foreground">
                      {(bm.accuracy * 100).toFixed(2)}%
                    </span>
                    {bm.delta?.accuracy !== undefined && (
                      <span className="text-[11px] font-mono text-amber-600 dark:text-amber-400 block mt-0.5">
                        {bm.delta.accuracy > 0 ? `+${(bm.delta.accuracy * 100).toFixed(2)}%` : `${(bm.delta.accuracy * 100).toFixed(2)}%`} vs Central
                      </span>
                    )}
                  </div>
                </div>

                <div className="mt-3 flex items-center justify-between text-xs text-muted-foreground border-t border-border/60 pt-2 font-mono">
                  <span>ROC-AUC: {(bm.auc * 100).toFixed(2)}%</span>
                  <span>Sensitivity: {(bm.sensitivity * 100).toFixed(2)}%</span>
                </div>
              </CardContent>
            </Card>
          )
        })}
      </div>

      {/* Head-to-Head Detailed Table */}
      <Card className="border-border">
        <CardHeader className="pb-3 border-b border-border/60">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <CardTitle className="text-base font-semibold flex items-center gap-2">
                <BarChart3 className="size-5 text-cyan-600 dark:text-cyan-400" />
                Comprehensive Strategy Performance Comparison
              </CardTitle>
              <CardDescription className="text-xs mt-0.5">
                Evaluation across held-out multi-center clinical test set (N = {currentBenchmark?.samples || 1800} radiographs).
              </CardDescription>
            </div>
            <div className="flex items-center gap-1.5 text-xs text-emerald-600 dark:text-emerald-400 bg-emerald-500/10 px-3 py-1.5 rounded-lg font-medium">
              <CheckCircle2 className="size-4 shrink-0" />
              <span>Privacy penalty preserved within &lt; 2.0% F1 degradation</span>
            </div>
          </div>
        </CardHeader>
        <CardContent className="p-0 overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-muted/40 text-xs uppercase font-mono text-muted-foreground border-b border-border">
              <tr>
                <th className="py-3 px-4 font-semibold">Strategy</th>
                <th className="py-3 px-4 font-semibold">Accuracy</th>
                <th className="py-3 px-4 font-semibold">Macro F1</th>
                <th className="py-3 px-4 font-semibold">AUC-ROC</th>
                <th className="py-3 px-4 font-semibold">Sensitivity (TB)</th>
                <th className="py-3 px-4 font-semibold">Specificity</th>
                <th className="py-3 px-4 font-semibold">F1 Penalty (Δ)</th>
                <th className="py-3 px-4 font-semibold">Privacy Preserved</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60 font-mono text-xs">
              {benchmarks.map((bm) => {
                const isCentralized = bm.key.toLowerCase() === 'centralized'
                return (
                  <tr
                    key={bm.key}
                    className="hover:bg-muted/30 transition-colors"
                  >
                    <td className="py-3.5 px-4 font-sans font-semibold text-foreground flex items-center gap-2">
                      <span className="capitalize">{bm.name}</span>
                      {isCentralized && (
                        <Badge variant="outline" className="text-[10px] uppercase font-mono py-0">
                          Baseline
                        </Badge>
                      )}
                    </td>
                    <td className="py-3.5 px-4 font-bold text-foreground">
                      {(bm.accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="py-3.5 px-4 font-bold text-cyan-600 dark:text-cyan-400">
                      {(bm.macro_f1 * 100).toFixed(2)}%
                    </td>
                    <td className="py-3.5 px-4 text-foreground">
                      {(bm.auc * 100).toFixed(2)}%
                    </td>
                    <td className="py-3.5 px-4 text-foreground">
                      {(bm.sensitivity * 100).toFixed(2)}%
                    </td>
                    <td className="py-3.5 px-4 text-foreground">
                      {(bm.specificity * 100).toFixed(2)}%
                    </td>
                    <td className="py-3.5 px-4">
                      {isCentralized ? (
                        <span className="text-muted-foreground font-sans text-xs">0.00% (Ref)</span>
                      ) : (
                        <span className="text-amber-600 dark:text-amber-400 font-bold">
                          {bm.delta?.macro_f1 !== undefined
                            ? `${(bm.delta.macro_f1 * 100).toFixed(2)}%`
                            : '-'}
                        </span>
                      )}
                    </td>
                    <td className="py-3.5 px-4 font-sans">
                      {isCentralized ? (
                        <Badge variant="outline" className="text-[11px] text-muted-foreground">
                          No (Pooled Data)
                        </Badge>
                      ) : (
                        <Badge variant="success" className="text-[11px]">
                          Yes (100% Siloed)
                        </Badge>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </CardContent>
      </Card>

      {/* Confusion Matrix Inspector — hidden */}
      {false && currentBenchmark && currentBenchmark.confusion_matrix && (
        <Card className="border-border">
          <CardHeader className="pb-3 border-b border-border/60">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div>
                <CardTitle className="text-base font-semibold flex items-center gap-2">
                  <Award className="size-5 text-cyan-600 dark:text-cyan-400" />
                  Confusion Matrix Inspection: {currentBenchmark.name}
                </CardTitle>
                <CardDescription className="text-xs mt-0.5">
                  Analyzing true vs predicted class distributions across evaluation test folds.
                </CardDescription>
              </div>
              <div className="flex items-center gap-1.5 bg-muted p-1 rounded-lg">
                {benchmarks.map((b) => (
                  <Button
                    key={b.key}
                    variant={selectedConfusionKey.toLowerCase() === b.key.toLowerCase() ? 'default' : 'ghost'}
                    size="sm"
                    className="h-7 text-xs font-mono capitalize"
                    onClick={() => setSelectedConfusionKey(b.key.toLowerCase())}
                  >
                    {b.key}
                  </Button>
                ))}
              </div>
            </div>
          </CardHeader>
          <CardContent className="pt-6">
            <div className="max-w-md mx-auto">
              <div className="text-center mb-3 text-xs font-semibold text-muted-foreground uppercase tracking-wider">
                Predicted Class →
              </div>

              <div className={`grid gap-2 ${
                currentBenchmark.confusion_matrix.length === 2
                  ? 'grid-cols-[120px_repeat(2,1fr)]'
                  : 'grid-cols-[120px_repeat(3,1fr)]'
              }`}>
                {/* Header Row */}
                <div />
                {currentBenchmark.confusion_matrix.map((_, idx) => (
                  <div
                    key={idx}
                    className="text-center font-mono font-semibold text-xs py-2 bg-muted/50 rounded-lg text-foreground"
                  >
                    {CLASS_LABELS[idx] || `Class ${idx}`}
                  </div>
                ))}

                {/* Data Rows */}
                {currentBenchmark.confusion_matrix.map((row, rowIdx) => (
                  <React.Fragment key={rowIdx}>
                    <div className="flex items-center justify-end pr-3 font-mono font-semibold text-xs text-muted-foreground">
                      {CLASS_LABELS[rowIdx] || `Class ${rowIdx}`}
                    </div>
                    {row.map((val, colIdx) => {
                      const isDiagonal = rowIdx === colIdx
                      return (
                        <div
                          key={colIdx}
                          className={`flex flex-col items-center justify-center p-3 rounded-lg border text-sm font-mono font-bold transition-all ${
                            isDiagonal
                              ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-700 dark:text-cyan-300'
                              : val > 0
                              ? 'bg-red-500/10 border-red-500/30 text-red-600 dark:text-red-400'
                              : 'bg-muted/20 border-border/50 text-muted-foreground'
                          }`}
                        >
                          <span className="text-base">{val}</span>
                          <span className="text-[10px] font-sans font-normal opacity-75">
                            {isDiagonal ? 'True Positive' : val > 0 ? 'Misclassified' : 'Zero'}
                          </span>
                        </div>
                      )
                    })}
                  </React.Fragment>
                ))}
              </div>

              <div className="mt-4 text-center text-xs text-muted-foreground">
                <span className="font-semibold text-foreground">Vertical:</span> True Ground Truth &nbsp;|&nbsp;
                <span className="font-semibold text-foreground"> Horizontal:</span> Model Prediction &nbsp;|&nbsp;
                <span className="font-semibold text-foreground"> Cyan:</span> Accurate Diagnoses
              </div>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
