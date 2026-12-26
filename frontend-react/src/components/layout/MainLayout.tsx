import React, { useState } from 'react'
import { Outlet } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, X } from 'lucide-react'
import { Sidebar } from './Sidebar'
import { Navbar } from './Navbar'
import { assessmentsApi } from '@/api/assessments'
import { useAuthStore } from '@/store/authStore'

export const MainLayout: React.FC = () => {
  const { user } = useAuthStore()
  const [bannerDismissed, setBannerDismissed] = useState(
    () => sessionStorage.getItem('security_banner_dismissed') === 'true'
  )

  const dismissBanner = () => {
    sessionStorage.setItem('security_banner_dismissed', 'true')
    setBannerDismissed(true)
  }

  // Periodically check inference API health
  const { data: health } = useQuery({
    queryKey: ['system-health'],
    queryFn: assessmentsApi.getHealth,
    refetchInterval: 30000, // Every 30 seconds
    retry: 1,
  })

  const isHealthy = health?.status === 'healthy' && health?.model_loaded

  return (
    <div className="min-h-screen bg-background text-foreground flex">
      {/* Fixed Sidebar */}
      <Sidebar systemHealthy={isHealthy} />

      {/* Main Content Area */}
      <div className="flex-1 ml-64 flex flex-col min-w-0">
        {!bannerDismissed && user?.role === 'admin' && (
          <div className="bg-amber-500/10 border-b border-amber-500/20 text-amber-900 dark:text-amber-300 px-6 py-2 text-xs flex items-center justify-between z-30">
            <div className="flex items-center gap-2">
              <AlertTriangle className="size-4 shrink-0 text-amber-600" />
              <span>
                <strong>Security Advisory:</strong> Ensure all default passwords and <code>SECRET_KEY</code> are rotated before deploying to non-isolated environments.
              </span>
            </div>
            <button
              onClick={dismissBanner}
              className="text-amber-800 dark:text-amber-400 hover:text-foreground text-xs p-1"
            >
              <X className="size-3.5" />
            </button>
          </div>
        )}
        <Navbar />
        <main className="flex-1 p-8 overflow-y-auto">
          <Outlet />
        </main>
      </div>
    </div>
  )
}

