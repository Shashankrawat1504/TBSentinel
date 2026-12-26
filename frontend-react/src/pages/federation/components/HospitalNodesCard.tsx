import React from 'react'
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Building2, Database, ShieldCheck, Cpu } from 'lucide-react'
import type { HospitalNode } from '@/types'

interface HospitalNodesCardProps {
  nodes: HospitalNode[]
  partitionStrategy?: string
}

export const HospitalNodesCard: React.FC<HospitalNodesCardProps> = ({
  nodes,
  partitionStrategy = 'Dirichlet Non-IID (α = 0.3)',
}) => {
  const totalSamples = nodes.reduce((acc, n) => acc + n.total_samples, 0)

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 p-4 rounded-xl border border-border bg-card/60 backdrop-blur">
        <div>
          <h3 className="text-base font-semibold text-foreground flex items-center gap-2">
            <Building2 className="size-5 text-cyan-600 dark:text-cyan-400" />
            Federated Hospital Consortium Topology
          </h3>
          <p className="text-sm text-muted-foreground mt-0.5">
            Decentralized clinical institutions training collaboratively without sharing raw patient radiographs.
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <Badge variant="outline" className="font-mono text-xs">
            {partitionStrategy}
          </Badge>
          <Badge variant="secondary" className="font-mono text-xs">
            {nodes.length} Connected Nodes
          </Badge>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {nodes.map((node) => {
          const samplePct = totalSamples > 0 ? Math.round((node.total_samples / totalSamples) * 100) : 0
          const tbPct = node.total_samples > 0 ? Math.round((node.tb_samples / node.total_samples) * 100) : 0
          const nonTbPct = node.total_samples > 0 ? Math.round((node.nontb_samples / node.total_samples) * 100) : 0

          return (
            <Card key={node.id} className="relative overflow-hidden flex flex-col justify-between border-border hover:border-cyan-500/40 transition-all shadow-sm">
              <div className="h-1.5 w-full bg-gradient-to-r from-cyan-500 to-blue-600" />
              <CardHeader className="pb-3">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <div className="size-8 rounded-lg bg-cyan-500/10 text-cyan-600 dark:text-cyan-400 flex items-center justify-center font-bold text-xs font-mono">
                      {node.id}
                    </div>
                    <div>
                      <CardTitle className="text-sm font-semibold leading-tight">
                        {node.name}
                      </CardTitle>
                      <CardDescription className="text-xs mt-0.5">
                        {node.location} &bull; {node.role}
                      </CardDescription>
                    </div>
                  </div>
                  <Badge
                    variant={node.connection_status.toLowerCase() === 'online' ? 'success' : 'outline'}
                    className="text-[10px] uppercase font-mono tracking-wider"
                  >
                    {node.connection_status}
                  </Badge>
                </div>
              </CardHeader>

              <CardContent className="space-y-4 flex-1">
                {/* Cohort size info */}
                <div className="p-3 rounded-lg bg-muted/40 border border-border/60">
                  <div className="flex items-center justify-between text-xs mb-1">
                    <span className="text-muted-foreground flex items-center gap-1.5">
                      <Database className="size-3.5" />
                      Local Dataset Volume
                    </span>
                    <span className="font-semibold text-foreground font-mono">
                      {node.total_samples.toLocaleString()} CXRs ({samplePct}%)
                    </span>
                  </div>
                  <div className="w-full bg-muted rounded-full h-1.5 overflow-hidden flex">
                    <div className="bg-red-500 h-full" style={{ width: `${tbPct}%` }} title={`TB: ${tbPct}%`} />
                    <div className="bg-emerald-500 h-full" style={{ width: `${nonTbPct}%` }} title={`Non-TB / Normal: ${nonTbPct}%`} />
                  </div>
                </div>

                {/* Class breakdown */}
                <div className="grid grid-cols-2 gap-2 text-center text-xs">
                  <div className="p-2.5 rounded bg-red-500/10 border border-red-500/20 text-red-700 dark:text-red-400">
                    <div className="font-mono font-bold text-base">{node.tb_samples}</div>
                    <div className="text-[10px] text-muted-foreground">Tuberculosis ({tbPct}%)</div>
                  </div>
                  <div className="p-2.5 rounded bg-emerald-500/10 border border-emerald-500/20 text-emerald-700 dark:text-emerald-400">
                    <div className="font-mono font-bold text-base">{node.nontb_samples}</div>
                    <div className="text-[10px] text-muted-foreground">Non-TB / Normal ({nonTbPct}%)</div>
                  </div>
                </div>

                {/* Skew description */}
                <div className="text-xs text-muted-foreground bg-muted/20 p-2.5 rounded-lg border border-border/40 leading-relaxed">
                  <span className="font-semibold text-foreground">Data Profile: </span>
                  {node.data_skew_description}
                </div>

                {/* Privacy & Hardware badge */}
                <div className="pt-2 flex items-center justify-between text-[11px] text-muted-foreground border-t border-border/60">
                  <span className="flex items-center gap-1">
                    <ShieldCheck className="size-3.5 text-emerald-600 dark:text-emerald-400" />
                    HIPAA Silo
                  </span>
                  <span className="flex items-center gap-1 font-mono">
                    <Cpu className="size-3.5" />
                    {node.data_split}
                  </span>
                </div>
              </CardContent>
            </Card>
          )
        })}
      </div>
    </div>
  )
}
