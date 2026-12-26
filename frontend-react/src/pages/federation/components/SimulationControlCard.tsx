import React, { useState } from 'react'
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Badge } from '@/components/ui/badge'
import { Play, RotateCcw, Sliders, Cpu, Shield } from 'lucide-react'
import type { SimulationConfig } from '@/types'

interface SimulationControlCardProps {
  onLaunch: (config: SimulationConfig) => Promise<void>
  isSimulating: boolean
}

export const SimulationControlCard: React.FC<SimulationControlCardProps> = ({
  onLaunch,
  isSimulating,
}) => {
  const [strategy, setStrategy] = useState<'fedavg' | 'fedprox'>('fedavg')
  const [numRounds, setNumRounds] = useState<number>(5)
  const [numClients, setNumClients] = useState<number>(3)
  const [localEpochs, setLocalEpochs] = useState<number>(1)
  const [proximalMu, setProximalMu] = useState<number>(0.01)
  const [learningRate, setLearningRate] = useState<number>(0.0003)
  const [batchSize, setBatchSize] = useState<number>(32)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    await onLaunch({
      strategy,
      num_rounds: Number(numRounds),
      num_clients: Number(numClients),
      local_epochs: Number(localEpochs),
      proximal_mu: Number(proximalMu),
      learning_rate: Number(learningRate),
      batch_size: Number(batchSize),
    })
  }

  const handleResetPresets = () => {
    setStrategy('fedavg')
    setNumRounds(5)
    setNumClients(3)
    setLocalEpochs(1)
    setProximalMu(0.01)
    setLearningRate(0.0003)
    setBatchSize(32)
  }

  return (
    <Card className="border-border">
      <CardHeader className="pb-3 border-b border-border/60">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Sliders className="size-5 text-cyan-600 dark:text-cyan-400" />
            <div>
              <CardTitle className="text-base font-semibold">
                Federation Simulation Controls
              </CardTitle>
              <CardDescription className="text-xs">
                Configure hyperparameters for Flower-powered decentralized training across hospital silos.
              </CardDescription>
            </div>
          </div>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={handleResetPresets}
            disabled={isSimulating}
            className="text-xs text-muted-foreground h-8"
          >
            <RotateCcw className="size-3.5 mr-1" />
            Reset Defaults
          </Button>
        </div>
      </CardHeader>

      <CardContent className="pt-5">
        <form onSubmit={handleSubmit} className="space-y-5">
          {/* Strategy Picker */}
          <div>
            <Label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-2 block">
              Federated Aggregation Strategy
            </Label>
            <div className="grid grid-cols-2 gap-3">
              <div
                onClick={() => !isSimulating && setStrategy('fedavg')}
                className={`p-3.5 rounded-xl border cursor-pointer transition-all ${
                  strategy === 'fedavg'
                    ? 'border-cyan-500 bg-cyan-500/10 ring-1 ring-cyan-500'
                    : 'border-border bg-card hover:bg-muted/30'
                } ${isSimulating ? 'opacity-50 cursor-not-allowed' : ''}`}
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="font-semibold text-sm text-foreground">FedAvg</span>
                  <Badge variant={strategy === 'fedavg' ? 'default' : 'outline'} className="text-[10px]">
                    Standard
                  </Badge>
                </div>
                <p className="text-xs text-muted-foreground">
                  Federated Averaging. Weighted by sample count across participating nodes.
                </p>
              </div>

              <div
                onClick={() => !isSimulating && setStrategy('fedprox')}
                className={`p-3.5 rounded-xl border cursor-pointer transition-all ${
                  strategy === 'fedprox'
                    ? 'border-purple-500 bg-purple-500/10 ring-1 ring-purple-500'
                    : 'border-border bg-card hover:bg-muted/30'
                } ${isSimulating ? 'opacity-50 cursor-not-allowed' : ''}`}
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="font-semibold text-sm text-foreground">FedProx</span>
                  <Badge variant={strategy === 'fedprox' ? 'secondary' : 'outline'} className="text-[10px]">
                    Proximal Term (μ)
                  </Badge>
                </div>
                <p className="text-xs text-muted-foreground">
                  Adds local $L_2$ regularization to bound gradient drift from heterogeneous data skews.
                </p>
              </div>
            </div>
          </div>

          {/* Hyperparameter Grid */}
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-4">
            <div className="space-y-1.5">
              <Label className="text-xs font-medium">Training Rounds</Label>
              <Input
                type="number"
                min={1}
                max={10}
                value={numRounds}
                onChange={(e) => setNumRounds(Number(e.target.value))}
                disabled={isSimulating}
                className="font-mono text-sm h-9"
              />
              <span className="text-[10px] text-muted-foreground">Global coordination cycles (1-10)</span>
            </div>

            <div className="space-y-1.5">
              <Label className="text-xs font-medium">Hospital Clients</Label>
              <Input
                type="number"
                min={2}
                max={5}
                value={numClients}
                onChange={(e) => setNumClients(Number(e.target.value))}
                disabled={isSimulating}
                className="font-mono text-sm h-9"
              />
              <span className="text-[10px] text-muted-foreground">Simulated remote hospitals</span>
            </div>

            <div className="space-y-1.5">
              <Label className="text-xs font-medium">Local Epochs</Label>
              <Input
                type="number"
                min={1}
                max={5}
                value={localEpochs}
                onChange={(e) => setLocalEpochs(Number(e.target.value))}
                disabled={isSimulating}
                className="font-mono text-sm h-9"
              />
              <span className="text-[10px] text-muted-foreground">Epochs per round per client</span>
            </div>

            <div className="space-y-1.5">
              <Label className="text-xs font-medium">Learning Rate (η)</Label>
              <Input
                type="number"
                step={0.0001}
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                disabled={isSimulating}
                className="font-mono text-sm h-9"
              />
              <span className="text-[10px] text-muted-foreground">AdamW optimizer rate</span>
            </div>

            <div className="space-y-1.5">
              <Label className="text-xs font-medium">Batch Size</Label>
              <Input
                type="number"
                step={8}
                min={8}
                max={64}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                disabled={isSimulating}
                className="font-mono text-sm h-9"
              />
              <span className="text-[10px] text-muted-foreground">Local mini-batch dimension</span>
            </div>

            <div className="space-y-1.5">
              <Label className="text-xs font-medium">
                Proximal Term ($\mu$)
                {strategy !== 'fedprox' && <span className="text-muted-foreground text-[10px] ml-1">(FedProx only)</span>}
              </Label>
              <Input
                type="number"
                step={0.005}
                min={0.001}
                max={0.5}
                value={proximalMu}
                onChange={(e) => setProximalMu(Number(e.target.value))}
                disabled={isSimulating || strategy !== 'fedprox'}
                className="font-mono text-sm h-9"
              />
              <span className="text-[10px] text-muted-foreground">Drift penalty weight</span>
            </div>
          </div>

          {/* Action button */}
          <div className="pt-2 flex items-center justify-between border-t border-border/60">
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <Shield className="size-4 text-emerald-600" />
              <span>Simulated over Flower Engine using pre-split clinical folds</span>
            </div>

            <Button
              type="submit"
              disabled={isSimulating}
              className="gap-2 bg-cyan-600 hover:bg-cyan-700 text-white min-w-[200px]"
            >
              {isSimulating ? (
                <>
                  <Cpu className="size-4 animate-spin" />
                  Running Simulation...
                </>
              ) : (
                <>
                  <Play className="size-4 fill-white" />
                  Launch FL Simulation
                </>
              )}
            </Button>
          </div>
        </form>
      </CardContent>
    </Card>
  )
}
