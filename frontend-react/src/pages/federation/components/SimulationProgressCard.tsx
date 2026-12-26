import React, { useRef, useEffect } from 'react'
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Progress } from '@/components/ui/progress'
import {
  CheckCircle2,
  Terminal,
  Server,
  Cpu,
} from 'lucide-react'
import type { SimulationStatusResponse } from '@/types'

interface SimulationProgressCardProps {
  status: SimulationStatusResponse | null
}

export const SimulationProgressCard: React.FC<SimulationProgressCardProps> = ({ status }) => {
  const terminalRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (terminalRef.current) {
      terminalRef.current.scrollTop = terminalRef.current.scrollHeight
    }
  }, [status?.logs])

  if (!status || status.status === 'idle') {
    return (
      <Card className="border-dashed border-2 border-border bg-card/40">
        <CardContent className="py-12 flex flex-col items-center justify-center text-center">
          <div className="size-12 rounded-full bg-muted flex items-center justify-center mb-3">
            <Cpu className="size-6 text-muted-foreground" />
          </div>
          <h4 className="font-semibold text-base text-foreground">Flower Federated Engine Standby</h4>
          <p className="text-xs text-muted-foreground max-w-sm mt-1">
            Configure hyperparameters and click “Launch FL Simulation” to execute training rounds and observe decentralized aggregation in real time.
          </p>
        </CardContent>
      </Card>
    )
  }

  const isRunning = status.status === 'running'
  const isCompleted = status.status === 'completed'
  const isError = status.status === 'error'

  return (
    <Card className="border-border shadow-sm">
      <CardHeader className="pb-3 border-b border-border/60">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className={`size-3 rounded-full ${
              isRunning ? 'bg-cyan-500 animate-ping' : isCompleted ? 'bg-emerald-500' : 'bg-red-500'
            }`} />
            <div>
              <CardTitle className="text-base font-semibold flex items-center gap-2">
                Simulation Execution: {status.strategy.toUpperCase()}
                <Badge
                  variant={isCompleted ? 'success' : isRunning ? 'default' : 'destructive'}
                  className="font-mono text-[10px] uppercase ml-1"
                >
                  {status.status}
                </Badge>
              </CardTitle>
              <CardDescription className="text-xs">
                Round {status.current_round} of {status.total_rounds} &bull; Federated ClientApp-to-ServerApp Orchestration
              </CardDescription>
            </div>
          </div>

          {status.active_client && isRunning && (
            <div className="flex items-center gap-2 bg-cyan-500/10 border border-cyan-500/20 px-3 py-1.5 rounded-lg text-xs text-cyan-700 dark:text-cyan-400">
              <Server className="size-4 animate-pulse" />
              <span>Active Training Node: <strong>{status.active_client}</strong></span>
            </div>
          )}
        </div>
      </CardHeader>

      <CardContent className="pt-5 space-y-5">
        {/* Progress Bar & Status */}
        <div className="space-y-2">
          <div className="flex justify-between text-xs">
            <span className="font-medium text-foreground">Federated Pipeline Progress</span>
            <span className="font-mono font-bold text-cyan-600 dark:text-cyan-400">
              {status.progress_percentage}%
            </span>
          </div>
          <Progress value={status.progress_percentage} className="h-2" />
        </div>

        {/* Live Metrics Flashcards */}
        {status.latest_metrics && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="p-3 rounded-lg bg-card border border-border">
              <span className="text-[11px] text-muted-foreground block">Round {status.latest_metrics.round} Accuracy</span>
              <span className="text-lg font-bold font-mono text-foreground">
                {(status.latest_metrics.accuracy * 100).toFixed(2)}%
              </span>
            </div>
            <div className="p-3 rounded-lg bg-card border border-border">
              <span className="text-[11px] text-muted-foreground block">Macro F1-Score</span>
              <span className="text-lg font-bold font-mono text-cyan-600 dark:text-cyan-400">
                {(status.latest_metrics.macro_f1 * 100).toFixed(2)}%
              </span>
            </div>
            <div className="p-3 rounded-lg bg-card border border-border">
              <span className="text-[11px] text-muted-foreground block">Validation Loss</span>
              <span className="text-lg font-bold font-mono text-foreground">
                {status.latest_metrics.loss.toFixed(4)}
              </span>
            </div>
            <div className="p-3 rounded-lg bg-card border border-border">
              <span className="text-[11px] text-muted-foreground block">ROC-AUC</span>
              <span className="text-lg font-bold font-mono text-purple-600 dark:text-purple-400">
                {(status.latest_metrics.auc * 100).toFixed(2)}%
              </span>
            </div>
          </div>
        )}

        {/* Completed Banner */}
        {isCompleted && (
          <div className="p-4 rounded-xl bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-between text-sm text-emerald-800 dark:text-emerald-300">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="size-5 shrink-0" />
              <div>
                <span className="font-semibold">Federated Run Complete!</span>
                <p className="text-xs text-muted-foreground mt-0.5">
                  Parameters synchronized across all hospital clients with zero raw image exposure.
                </p>
              </div>
            </div>
            <Badge variant="outline" className="font-mono text-xs border-emerald-500/40">
              Weights Serialized
            </Badge>
          </div>
        )}

        {/* Error Banner */}
        {isError && (
          <div className="p-4 rounded-xl bg-red-500/10 border border-red-500/30 flex items-center justify-between text-sm text-red-800 dark:text-red-300">
            <span className="font-semibold">Simulation encountered an error. Check console logs below.</span>
          </div>
        )}

        {/* Console Logs Terminal */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs text-muted-foreground px-1">
            <span className="flex items-center gap-1.5 font-medium">
              <Terminal className="size-3.5" />
              Flower Simulation Runtime Output
            </span>
            <span className="font-mono text-[10px]">{status.logs.length} log lines</span>
          </div>
          <div
            ref={terminalRef}
            className="h-44 w-full bg-slate-950 text-slate-100 rounded-lg p-3 font-mono text-xs overflow-y-auto border border-slate-800 leading-relaxed shadow-inner"
          >
            {status.logs.map((log, index) => {
              const isAgg = log.includes('aggregated') || log.includes('Aggregating')
              const isRound = log.includes('Round')
              const isSuccess = log.includes('completed') || log.includes('Finished')
              return (
                <div
                  key={index}
                  className={`py-0.5 ${
                    isSuccess
                      ? 'text-emerald-400 font-semibold'
                      : isAgg
                      ? 'text-cyan-300'
                      : isRound
                      ? 'text-amber-300'
                      : 'text-slate-300'
                  }`}
                >
                  {log}
                </div>
              )
            })}
          </div>
        </div>
      </CardContent>
    </Card>
  )
}
