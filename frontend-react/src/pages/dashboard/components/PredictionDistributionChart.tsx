import React from 'react'
import {
  PieChart,
  Pie,
  Cell,
  ResponsiveContainer,
  Tooltip,
} from 'recharts'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { ShieldAlert, CheckCircle2, AlertTriangle, PieChart as PieChartIcon } from 'lucide-react'

interface PredictionDistributionChartProps {
  normalCount: number
  tbCount: number
  pneumoniaCount: number
  otherCount?: number
  total: number
}

const COLORS = {
  normal: '#10B981', // Emerald
  tb: '#EF4444', // Red
  pneumonia: '#F59E0B', // Amber
  other: '#64748B', // Slate
}

export const PredictionDistributionChart: React.FC<PredictionDistributionChartProps> = ({
  normalCount,
  tbCount,
  pneumoniaCount,
  otherCount = 0,
  total,
}) => {
  const chartData = [
    { name: 'Normal', count: normalCount, color: COLORS.normal, key: 'normal' },
    { name: 'Tuberculosis (TB)', count: tbCount, color: COLORS.tb, key: 'tb' },
    { name: 'Pneumonia', count: pneumoniaCount, color: COLORS.pneumonia, key: 'pneumonia' },
    ...(otherCount > 0 ? [{ name: 'Other', count: otherCount, color: COLORS.other, key: 'other' }] : []),
  ].filter((d) => d.count > 0)

  return (
    <Card className="bg-card h-full flex flex-col">
      <CardHeader className="pb-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <PieChartIcon className="size-4 text-cyan-600" />
            <CardTitle className="text-sm font-semibold">
              Diagnostic Triage Distribution
            </CardTitle>
          </div>
          <Badge variant="outline" className="text-[10px] font-mono">
            {total} Total Screened
          </Badge>
        </div>
        <CardDescription className="text-xs">
          Ratio of normal findings vs infectious pulmonary pathology.
        </CardDescription>
      </CardHeader>

      <CardContent className="flex-1 flex flex-col justify-between pt-2">
        {total === 0 ? (
          <div className="h-56 flex flex-col items-center justify-center text-center text-xs text-muted-foreground space-y-2">
            <div className="size-10 rounded-full bg-muted flex items-center justify-center text-muted-foreground/60">
              <PieChartIcon className="size-5" />
            </div>
            <p>No screening data available yet.</p>
          </div>
        ) : (
          <>
            {/* Donut Chart */}
            <div className="h-52 w-full relative">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={chartData}
                    cx="50%"
                    cy="50%"
                    innerRadius={54}
                    outerRadius={80}
                    paddingAngle={3}
                    dataKey="count"
                  >
                    {chartData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(val, name) => [
                      `${val} cases (${Math.round(((val as number) / total) * 100)}%)`,
                      name,
                    ]}
                    contentStyle={{
                      backgroundColor: 'rgba(15, 23, 42, 0.95)',
                      borderRadius: '8px',
                      color: '#fff',
                      fontSize: '12px',
                      border: 'none',
                    }}
                  />
                </PieChart>
              </ResponsiveContainer>

              {/* Centered Total Overlay */}
              <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
                <span className="text-2xl font-bold tracking-tight text-foreground leading-none">
                  {total}
                </span>
                <span className="text-[10px] uppercase font-mono text-muted-foreground mt-0.5">
                  Patients
                </span>
              </div>
            </div>

            {/* Legend & Breakdown Badges */}
            <div className="grid grid-cols-3 gap-2 pt-3 border-t border-border/60">
              <div className="p-2 rounded-lg bg-emerald-500/5 border border-emerald-500/20 text-center">
                <div className="flex items-center justify-center gap-1 text-[11px] font-semibold text-emerald-700 dark:text-emerald-400">
                  <CheckCircle2 className="size-3" />
                  <span>Normal</span>
                </div>
                <div className="text-lg font-bold text-foreground mt-0.5">
                  {normalCount}
                </div>
                <div className="text-[10px] text-muted-foreground font-mono">
                  {total > 0 ? `${Math.round((normalCount / total) * 100)}%` : '0%'}
                </div>
              </div>

              <div className="p-2 rounded-lg bg-destructive/5 border border-destructive/20 text-center">
                <div className="flex items-center justify-center gap-1 text-[11px] font-semibold text-destructive">
                  <ShieldAlert className="size-3" />
                  <span>TB</span>
                </div>
                <div className="text-lg font-bold text-foreground mt-0.5">
                  {tbCount}
                </div>
                <div className="text-[10px] text-muted-foreground font-mono">
                  {total > 0 ? `${Math.round((tbCount / total) * 100)}%` : '0%'}
                </div>
              </div>

              <div className="p-2 rounded-lg bg-amber-500/5 border border-amber-500/20 text-center">
                <div className="flex items-center justify-center gap-1 text-[11px] font-semibold text-amber-700 dark:text-amber-400">
                  <AlertTriangle className="size-3" />
                  <span>Pneumonia</span>
                </div>
                <div className="text-lg font-bold text-foreground mt-0.5">
                  {pneumoniaCount}
                </div>
                <div className="text-[10px] text-muted-foreground font-mono">
                  {total > 0 ? `${Math.round((pneumoniaCount / total) * 100)}%` : '0%'}
                </div>
              </div>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  )
}

