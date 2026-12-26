import React, { useState } from 'react'
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts'
import { TrendingUp, Layers } from 'lucide-react'
import type { RoundConvergenceMetric } from '@/types'

interface ConvergenceChartsProps {
  fedavgHistory: RoundConvergenceMetric[]
  fedproxHistory: RoundConvergenceMetric[]
}

type MetricKey = 'macro_f1' | 'accuracy' | 'loss' | 'auc'

export const ConvergenceCharts: React.FC<ConvergenceChartsProps> = ({
  fedavgHistory,
  fedproxHistory,
}) => {
  const [selectedMetric, setSelectedMetric] = useState<MetricKey>('macro_f1')

  // Merge histories by round
  const maxRounds = Math.max(fedavgHistory.length, fedproxHistory.length)
  const chartData = Array.from({ length: maxRounds }, (_, i) => {
    const round = i + 1
    const avg = fedavgHistory.find((r) => r.round === round)
    const prox = fedproxHistory.find((r) => r.round === round)

    return {
      round: `Round ${round}`,
      roundNum: round,
      fedavg_loss: avg ? Number(avg.loss.toFixed(4)) : null,
      fedavg_acc: avg ? Number((avg.accuracy * 100).toFixed(2)) : null,
      fedavg_f1: avg ? Number((avg.macro_f1 * 100).toFixed(2)) : null,
      fedavg_auc: avg ? Number((avg.auc * 100).toFixed(2)) : null,
      fedprox_loss: prox ? Number(prox.loss.toFixed(4)) : null,
      fedprox_acc: prox ? Number((prox.accuracy * 100).toFixed(2)) : null,
      fedprox_f1: prox ? Number((prox.macro_f1 * 100).toFixed(2)) : null,
      fedprox_auc: prox ? Number((prox.auc * 100).toFixed(2)) : null,
    }
  })

  const metricConfigs = {
    macro_f1: {
      label: 'Macro F1-Score',
      unit: '%',
      avgKey: 'fedavg_f1',
      proxKey: 'fedprox_f1',
      domain: [85, 100],
      desc: 'Balanced class performance considering severe Dirichlet non-IID label skew.',
    },
    accuracy: {
      label: 'Validation Accuracy',
      unit: '%',
      avgKey: 'fedavg_acc',
      proxKey: 'fedprox_acc',
      domain: [90, 100],
      desc: 'Overall classification accuracy across normal, TB, and pneumonia.',
    },
    loss: {
      label: 'Aggregated Global Loss',
      unit: '',
      avgKey: 'fedavg_loss',
      proxKey: 'fedprox_loss',
      domain: [0, 0.5],
      desc: 'Cross-entropy convergence curve across synchronous communication rounds.',
    },
    auc: {
      label: 'ROC-AUC',
      unit: '%',
      avgKey: 'fedavg_auc',
      proxKey: 'fedprox_auc',
      domain: [92, 100],
      desc: 'Area Under ROC Curve showing true positive vs false positive trade-off.',
    },
  }

  const currentConfig = metricConfigs[selectedMetric]

  return (
    <Card className="border-border">
      <CardHeader className="pb-3 border-b border-border/60">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <CardTitle className="text-base font-semibold flex items-center gap-2">
              <TrendingUp className="size-5 text-cyan-600 dark:text-cyan-400" />
              Multi-Round Convergence Trajectory
            </CardTitle>
            <CardDescription className="text-xs mt-0.5">
              {currentConfig.desc}
            </CardDescription>
          </div>
          <div className="flex items-center gap-1.5 bg-muted p-1 rounded-lg">
            {(['macro_f1', 'accuracy', 'loss', 'auc'] as MetricKey[]).map((metric) => (
              <Button
                key={metric}
                variant={selectedMetric === metric ? 'default' : 'ghost'}
                size="sm"
                className="h-7 text-xs font-medium"
                onClick={() => setSelectedMetric(metric)}
              >
                {metricConfigs[metric].label}
              </Button>
            ))}
          </div>
        </div>
      </CardHeader>
      <CardContent className="pt-6">
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 10, right: 30, left: 10, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" className="stroke-border/40" />
              <XAxis
                dataKey="round"
                className="text-xs font-mono text-muted-foreground"
                stroke="currentColor"
              />
              <YAxis
                className="text-xs font-mono text-muted-foreground"
                stroke="currentColor"
                unit={currentConfig.unit}
                domain={currentConfig.domain as [number, number]}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: 'rgba(15, 23, 42, 0.95)',
                  border: '1px solid rgba(255, 255, 255, 0.1)',
                  borderRadius: '8px',
                  color: '#fff',
                  fontSize: '12px',
                  fontFamily: 'monospace',
                }}
              />
              <Legend
                verticalAlign="top"
                height={36}
                wrapperStyle={{ fontSize: '12px', fontWeight: 500 }}
              />
              <Line
                type="monotone"
                dataKey={currentConfig.avgKey}
                name="FedAvg (Standard Weighting)"
                stroke="#06b6d4"
                strokeWidth={2.5}
                dot={{ r: 4, fill: '#06b6d4', strokeWidth: 1 }}
                activeDot={{ r: 6 }}
              />
              <Line
                type="monotone"
                dataKey={currentConfig.proxKey}
                name="FedProx (μ=0.01 Proximal Term)"
                stroke="#a855f7"
                strokeWidth={2.5}
                strokeDasharray="4 4"
                dot={{ r: 4, fill: '#a855f7', strokeWidth: 1 }}
                activeDot={{ r: 6 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Footnote on Convergence dynamics */}
        <div className="mt-4 p-3 rounded-lg bg-muted/30 border border-border/60 flex items-center justify-between text-xs text-muted-foreground">
          <span className="flex items-center gap-1.5">
            <Layers className="size-4 text-cyan-600" />
            <span className="font-semibold text-foreground">Convergence Note:</span> FedAvg stabilizes rapidly by Round 3; FedProx provides bounded drift against high local variance.
          </span>
          <Badge variant="outline" className="font-mono text-[10px]">
            5 Synchronous Rounds
          </Badge>
        </div>
      </CardContent>
    </Card>
  )
}
