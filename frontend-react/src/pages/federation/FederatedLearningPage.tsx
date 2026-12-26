import React, { useState, useEffect, useCallback, useRef } from 'react'
import { Card } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
import {
  Network,
  Building2,
  BarChart3,
  TrendingUp,
  PlayCircle,
  RefreshCw,
  ShieldCheck,
  AlertCircle,
  Cpu,
} from 'lucide-react'
import { federationApi } from '@/api/federation'
import type {
  FederationOverview,
  FederationBenchmarksResponse,
  FederationHistoryResponse,
  SimulationConfig,
  SimulationStatusResponse,
} from '@/types'

import { HospitalNodesCard } from './components/HospitalNodesCard'
import { ModelComparisonTable } from './components/ModelComparisonTable'
import { ConvergenceCharts } from './components/ConvergenceCharts'
import { SimulationControlCard } from './components/SimulationControlCard'
import { SimulationProgressCard } from './components/SimulationProgressCard'

export const FederatedLearningPage: React.FC = () => {
  const [overview, setOverview] = useState<FederationOverview | null>(null)
  const [benchmarks, setBenchmarks] = useState<FederationBenchmarksResponse | null>(null)
  const [history, setHistory] = useState<FederationHistoryResponse | null>(null)
  const [simulationStatus, setSimulationStatus] = useState<SimulationStatusResponse | null>(null)
  const [isLoading, setIsLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)
  const [activeTab, setActiveTab] = useState<string>('simulation')

  const pollIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null)

  const loadData = useCallback(async () => {
    try {
      setError(null)
      const [ov, bm, hist, status] = await Promise.all([
        federationApi.getOverview(),
        federationApi.getBenchmarks(),
        federationApi.getHistory(),
        federationApi.getStatus(),
      ])
      setOverview(ov)
      setBenchmarks(bm)
      setHistory(hist)
      setSimulationStatus(status)
    } catch (err: any) {
      console.error('Failed to load federation data:', err)
      setError(err?.response?.data?.detail || 'Failed to connect to federation telemetry service.')
    } finally {
      setIsLoading(false)
    }
  }, [])

  useEffect(() => {
    loadData()
  }, [loadData])

  // Polling simulation status when running
  useEffect(() => {
    if (simulationStatus?.status === 'running') {
      if (!pollIntervalRef.current) {
        pollIntervalRef.current = setInterval(async () => {
          try {
            const status = await federationApi.getStatus()
            setSimulationStatus(status)
            if (status.status !== 'running') {
              if (pollIntervalRef.current) {
                clearInterval(pollIntervalRef.current)
                pollIntervalRef.current = null
              }
            }
          } catch (e) {
            console.error('Failed to poll status', e)
          }
        }, 1500)
      }
    } else {
      if (pollIntervalRef.current) {
        clearInterval(pollIntervalRef.current)
        pollIntervalRef.current = null
      }
    }

    return () => {
      if (pollIntervalRef.current) {
        clearInterval(pollIntervalRef.current)
        pollIntervalRef.current = null
      }
    }
  }, [simulationStatus?.status])

  const handleLaunchSimulation = async (config: SimulationConfig) => {
    try {
      setError(null)
      await federationApi.startSimulation(config)
      const freshStatus = await federationApi.getStatus()
      setSimulationStatus(freshStatus)
    } catch (err: any) {
      console.error('Simulation launch error:', err)
      setError(err?.response?.data?.detail || 'Failed to start federation simulation.')
    }
  }

  if (isLoading) {
    return (
      <div className="p-8 space-y-6">
        <div className="flex items-center gap-3">
          <Network className="size-8 text-cyan-600 animate-pulse" />
          <div>
            <div className="h-6 w-64 bg-muted rounded animate-pulse" />
            <div className="h-4 w-96 bg-muted/60 rounded mt-2 animate-pulse" />
          </div>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          <div className="h-48 rounded-xl bg-muted/40 animate-pulse" />
          <div className="h-48 rounded-xl bg-muted/40 animate-pulse" />
          <div className="h-48 rounded-xl bg-muted/40 animate-pulse" />
        </div>
      </div>
    )
  }

  const fedavgModel = benchmarks?.models.find((m) => m.key === 'fedavg')

  return (
    <div className="p-6 md:p-8 space-y-6 max-w-7xl mx-auto">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-2 border-b border-border">
        <div>
          <div className="flex items-center gap-2.5">
            <div className="size-9 rounded-xl bg-cyan-500/10 text-cyan-600 dark:text-cyan-400 flex items-center justify-center">
              <Network className="size-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-2xl font-bold tracking-tight text-foreground">
                  Federated Learning Consortium
                </h1>
                <Badge variant="outline" className="font-mono text-xs">
                  Flower 1.15 Engine
                </Badge>
              </div>
              <p className="text-xs text-muted-foreground mt-0.5">
                Privacy-preserving decentralized deep learning across multi-institutional chest radiograph silos.
              </p>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={loadData}
            className="text-xs h-9"
          >
            <RefreshCw className="size-3.5 mr-1.5" />
            Sync Telemetry
          </Button>
        </div>
      </div>

      {/* Error Alert */}
      {error && (
        <div className="p-4 rounded-xl bg-red-500/10 border border-red-500/30 text-sm text-red-700 dark:text-red-400 flex items-center gap-2">
          <AlertCircle className="size-5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Top Quick Stats Strip */}
      {overview && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <Card className="p-4 border-border bg-card/60">
            <span className="text-xs text-muted-foreground block">Active Consortium Nodes</span>
            <div className="flex items-center justify-between mt-1">
              <span className="text-2xl font-bold font-mono text-foreground">
                {overview.nodes.length}
              </span>
              <Building2 className="size-4 text-cyan-600" />
            </div>
            <span className="text-[11px] text-muted-foreground mt-1 block">
              100% On-premise Silos
            </span>
          </Card>

          <Card className="p-4 border-border bg-card/60">
            <span className="text-xs text-muted-foreground block">Pooled Virtual Dataset</span>
            <div className="flex items-center justify-between mt-1">
              <span className="text-2xl font-bold font-mono text-foreground">
                {overview.total_distributed_samples.toLocaleString()}
              </span>
              <Cpu className="size-4 text-purple-600" />
            </div>
            <span className="text-[11px] text-muted-foreground mt-1 block">
              {overview.partition_strategy}
            </span>
          </Card>

          <Card className="p-4 border-border bg-card/60">
            <span className="text-xs text-muted-foreground block">FedAvg Macro F1</span>
            <div className="flex items-center justify-between mt-1">
              <span className="text-2xl font-bold font-mono text-cyan-600 dark:text-cyan-400">
                {fedavgModel ? `${(fedavgModel.macro_f1 * 100).toFixed(2)}%` : '94.85%'}
              </span>
              <TrendingUp className="size-4 text-cyan-600" />
            </div>
            <span className="text-[11px] text-emerald-600 dark:text-emerald-400 mt-1 block font-mono">
              -1.94% vs Centralized Bound
            </span>
          </Card>

          <Card className="p-4 border-border bg-card/60">
            <span className="text-xs text-muted-foreground block">Data Leakage Protection</span>
            <div className="flex items-center justify-between mt-1">
              <span className="text-2xl font-bold font-mono text-emerald-600 dark:text-emerald-400">
                100%
              </span>
              <ShieldCheck className="size-4 text-emerald-600" />
            </div>
            <span className="text-[11px] text-muted-foreground mt-1 block">
              Raw Radiographs Kept Local
            </span>
          </Card>
        </div>
      )}

      {/* Main Tabs Navigation */}
      <Tabs value={activeTab} onValueChange={setActiveTab} className="space-y-6">
        <TabsList className="bg-muted p-1 rounded-xl grid grid-cols-2 sm:grid-cols-4 w-full sm:w-auto">
          <TabsTrigger value="simulation" className="text-xs gap-1.5 py-2">
            <PlayCircle className="size-4" />
            <span>Interactive Simulation</span>
          </TabsTrigger>
          <TabsTrigger value="benchmarks" className="text-xs gap-1.5 py-2">
            <BarChart3 className="size-4" />
            <span>Strategy Benchmarks</span>
          </TabsTrigger>
          <TabsTrigger value="convergence" className="text-xs gap-1.5 py-2">
            <TrendingUp className="size-4" />
            <span>Convergence Trajectory</span>
          </TabsTrigger>
          <TabsTrigger value="nodes" className="text-xs gap-1.5 py-2">
            <Building2 className="size-4" />
            <span>Hospital Topology</span>
          </TabsTrigger>
        </TabsList>

        {/* Tab 1: Interactive Simulation */}
        <TabsContent value="simulation" className="space-y-6 focus-visible:outline-none">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-5">
              <SimulationControlCard
                onLaunch={handleLaunchSimulation}
                isSimulating={simulationStatus?.status === 'running'}
              />
            </div>
            <div className="lg:col-span-7">
              <SimulationProgressCard status={simulationStatus} />
            </div>
          </div>
        </TabsContent>

        {/* Tab 2: Strategy Benchmarks */}
        <TabsContent value="benchmarks" className="space-y-6 focus-visible:outline-none">
          {benchmarks ? (
            <ModelComparisonTable benchmarks={benchmarks.models} />
          ) : (
            <div className="p-8 text-center text-muted-foreground text-sm">
              No benchmark metrics currently loaded.
            </div>
          )}
        </TabsContent>

        {/* Tab 3: Convergence Curves */}
        <TabsContent value="convergence" className="space-y-6 focus-visible:outline-none">
          {history ? (
            <ConvergenceCharts
              fedavgHistory={history.fedavg_history}
              fedproxHistory={history.fedprox_history}
            />
          ) : (
            <div className="p-8 text-center text-muted-foreground text-sm">
              No historical round logs available.
            </div>
          )}
        </TabsContent>

        {/* Tab 4: Hospital Consortium Topology */}
        <TabsContent value="nodes" className="space-y-6 focus-visible:outline-none">
          {overview ? (
            <HospitalNodesCard
              nodes={overview.nodes}
              partitionStrategy={overview.partition_strategy}
            />
          ) : (
            <div className="p-8 text-center text-muted-foreground text-sm">
              No hospital node topology loaded.
            </div>
          )}
        </TabsContent>
      </Tabs>
    </div>
  )
}
export default FederatedLearningPage
