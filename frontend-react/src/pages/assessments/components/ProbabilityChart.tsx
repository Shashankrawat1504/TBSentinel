import React from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'

interface ProbabilityChartProps {
  probabilities: Record<string, number> | null
  predictedClass?: string | null
}

const CLASS_CONFIG: Record<
  string,
  { label: string; color: string; badgeVariant: 'success' | 'destructive' | 'warning' }
> = {
  normal: {
    label: 'Normal (Healthy)',
    color: '#10B981', // Emerald
    badgeVariant: 'success',
  },
  tb: {
    label: 'Tuberculosis (TB)',
    color: '#EF4444', // Red
    badgeVariant: 'destructive',
  },
  pneumonia: {
    label: 'Pneumonia',
    color: '#F59E0B', // Amber
    badgeVariant: 'warning',
  },
}

export const ProbabilityChart: React.FC<ProbabilityChartProps> = ({
  probabilities,
  predictedClass,
}) => {
  if (!probabilities || Object.keys(probabilities).length === 0) {
    return (
      <Card>
        <CardContent className="p-6 text-center text-xs text-muted-foreground">
          No probability distribution available.
        </CardContent>
      </Card>
    )
  }

  // Format data for Recharts
  const chartData = Object.entries(probabilities).map(([rawKey, value]) => {
    const key = rawKey.toLowerCase()
    const config = CLASS_CONFIG[key] || {
      label: rawKey,
      color: '#0E7490',
      badgeVariant: 'info' as const,
    }
    const percent = Math.round(value * 1000) / 10 // e.g. 96.4%
    const isWinner = key === (predictedClass || '').toLowerCase()

    return {
      rawKey,
      name: config.label,
      probability: percent,
      color: config.color,
      isWinner,
    }
  })

  // Sort: highest probability first
  chartData.sort((a, b) => b.probability - a.probability)

  return (
    <Card className="bg-card">
      <CardHeader className="pb-3">
        <div className="flex items-center justify-between">
          <CardTitle className="text-sm font-semibold">
            Class Probability Distribution
          </CardTitle>
          <Badge variant="outline" className="text-[10px] font-mono">
            Softmax Normalized
          </Badge>
        </div>
        <CardDescription className="text-xs">
          Multi-class posterior probability scores computed by the EfficientNet-B3 classifier.
        </CardDescription>
      </CardHeader>

      <CardContent className="space-y-4">
        {/* Recharts Bar Representation */}
        <div className="h-44 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{ top: 5, right: 30, left: 20, bottom: 5 }}
            >
              <XAxis
                type="number"
                domain={[0, 100]}
                unit="%"
                tick={{ fontSize: 11, fill: '#64748B' }}
                axisLine={false}
                tickLine={false}
              />
              <YAxis
                type="category"
                dataKey="name"
                tick={{ fontSize: 12, fill: '#334155', fontWeight: 500 }}
                width={130}
                axisLine={false}
                tickLine={false}
              />
              <Tooltip
                formatter={(val) => [`${val}%`, 'Confidence']}
                contentStyle={{
                  backgroundColor: 'rgba(15, 23, 42, 0.95)',
                  borderRadius: '8px',
                  color: '#fff',
                  fontSize: '12px',
                  border: 'none',
                }}
              />
              <Bar dataKey="probability" radius={[0, 4, 4, 0]} barSize={20}>
                {chartData.map((entry, index) => (
                  <Cell
                    key={`cell-${index}`}
                    fill={entry.color}
                    opacity={entry.isWinner ? 1 : 0.65}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Detailed Breakdown List */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 pt-2 border-t border-border/60">
          {chartData.map((item) => (
            <div
              key={item.rawKey}
              className={`p-2.5 rounded-lg border text-xs transition-colors ${
                item.isWinner
                  ? 'border-cyan-500/40 bg-cyan-500/5 dark:bg-cyan-950/20 shadow-xs'
                  : 'border-border/60 bg-muted/20'
              }`}
            >
              <div className="flex items-center justify-between mb-1">
                <span className="font-medium text-foreground truncate max-w-[100px]">
                  {item.rawKey.toUpperCase()}
                </span>
                {item.isWinner && (
                  <span className="text-[10px] font-semibold text-cyan-600 dark:text-cyan-400">
                    PREDICTED
                  </span>
                )}
              </div>
              <div className="flex items-baseline justify-between">
                <span className="text-lg font-bold tracking-tight text-foreground">
                  {item.probability.toFixed(1)}%
                </span>
                <span className="text-[10px] text-muted-foreground font-mono">
                  {(item.probability / 100).toFixed(4)}
                </span>
              </div>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  )
}

