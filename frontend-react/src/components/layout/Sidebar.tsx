import React from 'react'
import { NavLink } from 'react-router-dom'
import {
  LayoutDashboard,
  FilePlus2,
  History,
  Users,
  Network,
  Activity,
  ShieldAlert,
} from 'lucide-react'
import { useAuthStore } from '@/store/authStore'
import { cn } from '@/lib/utils'
import { Badge } from '@/components/ui/badge'

interface SidebarProps {
  systemHealthy?: boolean
}

export const Sidebar: React.FC<SidebarProps> = ({ systemHealthy = true }) => {
  const { user } = useAuthStore()

  const navItems = [
    {
      title: 'Dashboard',
      icon: LayoutDashboard,
      to: '/',
    },
    {
      title: 'New Assessment',
      icon: FilePlus2,
      to: '/assessments/new',
    },
    {
      title: 'Patient History',
      icon: History,
      to: '/history',
    },
    ...(user?.role === 'admin' || user?.role === 'researcher'
      ? [
          {
            title: 'Federated Learning',
            icon: Network,
            to: '/federation',
          },
        ]
      : []),
    ...(user?.role === 'admin'
      ? [
          {
            title: 'User Management',
            icon: Users,
            to: '/users',
          },
        ]
      : []),
  ]

  return (
    <aside className="w-64 border-r border-border bg-card/60 backdrop-blur flex flex-col h-screen fixed left-0 top-0 z-30 select-none">
      {/* Brand Header */}
      <div className="h-16 px-6 border-b border-border flex items-center gap-3">
        <div className="size-8 rounded-lg bg-cyan-600 text-white flex items-center justify-center font-bold text-lg shadow-sm">
          TB
        </div>
        <div>
          <span className="font-semibold text-base tracking-tight text-foreground block leading-none">
            TBSentinel
          </span>
          <span className="text-[11px] text-muted-foreground font-mono">
            Clinical AI Platform
          </span>
        </div>
      </div>

      {/* Navigation */}
      <div className="flex-1 py-6 px-3 space-y-1 overflow-y-auto">
        <div className="px-3 mb-2 text-[11px] font-semibold text-muted-foreground uppercase tracking-wider">
          Workspace
        </div>
        {navItems.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.to === '/'}
            className={({ isActive }) =>
              cn(
                'flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all group',
                isActive
                  ? 'bg-cyan-500/10 text-cyan-700 dark:text-cyan-400 font-semibold'
                  : 'text-muted-foreground hover:bg-accent hover:text-foreground'
              )
            }
          >
            <item.icon className="size-4 shrink-0 transition-transform group-hover:scale-105" />
            <span>{item.title}</span>
          </NavLink>
        ))}
      </div>

      {/* System Health Status Indicator */}
      <div className="p-4 border-t border-border bg-muted/30">
        <div className="flex items-center justify-between text-xs">
          <span className="flex items-center gap-1.5 text-muted-foreground">
            <Activity className="size-3.5 text-cyan-600 animate-pulse" />
            Inference Model
          </span>
          {systemHealthy ? (
            <Badge variant="success" className="text-[10px] px-1.5 py-0 h-4">
              Online
            </Badge>
          ) : (
            <Badge variant="destructive" className="text-[10px] px-1.5 py-0 h-4">
              Offline
            </Badge>
          )}
        </div>

        <div className="mt-3 flex items-start gap-1.5 text-[10px] text-muted-foreground/80 leading-relaxed border-t border-border/50 pt-2">
          <ShieldAlert className="size-3 shrink-0 text-amber-500 mt-0.5" />
          <span>Research prototype. Not for primary clinical diagnosis.</span>
        </div>
      </div>
    </aside>
  )
}

