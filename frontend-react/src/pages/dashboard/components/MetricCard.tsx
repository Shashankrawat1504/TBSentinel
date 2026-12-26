import React from 'react'
import { LucideIcon } from 'lucide-react'
import { Card, CardContent } from '@/components/ui/card'
import { cn } from '@/lib/utils'

interface MetricCardProps {
  title: string
  value: string | number
  description?: string
  icon: LucideIcon
  iconColor?: string
  iconBg?: string
  badgeText?: string
  badgeColor?: string
  trend?: string
}

export const MetricCard: React.FC<MetricCardProps> = ({
  title,
  value,
  description,
  icon: Icon,
  iconColor = 'text-cyan-600',
  iconBg = 'bg-cyan-500/10',
  badgeText,
  badgeColor = 'bg-cyan-500/15 text-cyan-700 dark:text-cyan-300',
  trend,
}) => {
  return (
    <Card className="bg-card shadow-xs hover:shadow-sm transition-shadow">
      <CardContent className="p-5">
        <div className="flex items-center justify-between">
          <span className="text-xs font-medium text-muted-foreground">{title}</span>
          <div className={cn('size-8 rounded-lg flex items-center justify-center', iconBg, iconColor)}>
            <Icon className="size-4" />
          </div>
        </div>

        <div className="mt-3 flex items-baseline justify-between">
          <div className="text-2xl font-bold tracking-tight text-foreground">
            {value}
          </div>
          {badgeText && (
            <span className={cn('text-[10px] font-semibold px-2 py-0.5 rounded-full', badgeColor)}>
              {badgeText}
            </span>
          )}
        </div>

        {(description || trend) && (
          <div className="mt-1.5 flex items-center justify-between text-[11px] text-muted-foreground">
            {description && <span className="truncate">{description}</span>}
            {trend && <span className="font-mono text-[10px]">{trend}</span>}
          </div>
        )}
      </CardContent>
    </Card>
  )
}

