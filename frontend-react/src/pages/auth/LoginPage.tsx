import React, { useState } from 'react'
import { useNavigate, useLocation } from 'react-router-dom'
import { AlertCircle, Lock, User, ArrowRight } from 'lucide-react'
import { useAuthStore } from '@/store/authStore'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from '@/components/ui/card'

export const LoginPage: React.FC = () => {
  const [username, setUsername] = useState('admin')
  const [password, setPassword] = useState('tbsentinel2026')
  const [error, setError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)

  const { login } = useAuthStore()
  const navigate = useNavigate()
  const location = useLocation()

  const from = (location.state as { from?: { pathname: string } })?.from?.pathname || '/'

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)
    setSubmitting(true)

    try {
      await login(username, password)
      const currentUser = useAuthStore.getState().user
      if (currentUser?.must_change_password) {
        navigate('/force-change-password', { replace: true })
      } else {
        navigate(from, { replace: true })
      }
    } catch (err: unknown) {
      if (err && typeof err === 'object' && 'response' in err) {
        const axiosErr = err as { response?: { data?: { detail?: string } } }
        setError(axiosErr.response?.data?.detail || 'Invalid username or password')
      } else {
        setError('Network error: Unable to reach TBSentinel API')
      }
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="min-h-screen w-full flex items-center justify-center bg-slate-50 dark:bg-slate-950 p-4 relative overflow-hidden">
      {/* Background medical grid pattern */}
      <div className="absolute inset-0 bg-[linear-gradient(to_right,#80808012_1px,transparent_1px),linear-gradient(to_bottom,#80808012_1px,transparent_1px)] bg-[size:24px_24px] pointer-events-none" />

      <Card className="w-full max-w-md shadow-xl border-border bg-card/95 backdrop-blur z-10">
        <CardHeader className="space-y-2 text-center pb-6">
          <div className="mx-auto size-12 rounded-xl bg-cyan-600 text-white flex items-center justify-center font-bold text-xl shadow-md">
            TB
          </div>
          <CardTitle className="text-2xl font-bold tracking-tight text-foreground">
            TBSentinel
          </CardTitle>
          <CardDescription className="text-xs text-muted-foreground max-w-xs mx-auto">
            Federated Multimodal Clinical Decision Support for Chest X-Ray Screening
          </CardDescription>
        </CardHeader>

        <form onSubmit={handleSubmit}>
          <CardContent className="space-y-4">
            {error && (
              <div className="p-3 rounded-lg bg-destructive/10 border border-destructive/20 text-destructive text-xs flex items-center gap-2">
                <AlertCircle className="size-4 shrink-0" />
                <span>{error}</span>
              </div>
            )}

            <div className="space-y-1.5">
              <Label htmlFor="username" className="text-xs font-semibold">
                Username
              </Label>
              <div className="relative">
                <User className="absolute left-3 top-2.5 size-4 text-muted-foreground" />
                <Input
                  id="username"
                  type="text"
                  placeholder="admin"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  className="pl-9 h-10 text-sm"
                  required
                  autoFocus
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="password" className="text-xs font-semibold">
                Password
              </Label>
              <div className="relative">
                <Lock className="absolute left-3 top-2.5 size-4 text-muted-foreground" />
                <Input
                  id="password"
                  type="password"
                  placeholder="••••••••••••"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="pl-9 h-10 text-sm"
                  required
                />
              </div>
            </div>

            <div className="pt-2">
              <div className="rounded-lg bg-amber-500/10 border border-amber-500/20 p-3 text-[11px] text-amber-900 dark:text-amber-200 space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-amber-800 dark:text-amber-400">Development Credentials:</span>
                  <span className="text-[10px] font-mono text-amber-700 dark:text-amber-300">Default Sandbox</span>
                </div>
                <div className="flex justify-between font-mono text-[10px] text-foreground">
                  <span>admin / tbsentinel2026</span>
                  <span className="text-amber-600 font-sans">Full Admin</span>
                </div>
                <p className="text-[10px] text-muted-foreground leading-normal">
                  ⚠️ First-run notice: Signing in with default credentials will require setting a secure replacement password immediately.
                </p>
              </div>
            </div>
          </CardContent>

          <CardFooter className="pt-2">
            <Button
              type="submit"
              disabled={submitting}
              className="w-full h-10 font-semibold bg-cyan-600 hover:bg-cyan-700 text-white"
            >
              {submitting ? (
                <div className="flex items-center gap-2">
                  <div className="size-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                  <span>Signing in...</span>
                </div>
              ) : (
                <div className="flex items-center gap-2">
                  <span>Sign In to Clinical Workspace</span>
                  <ArrowRight className="size-4" />
                </div>
              )}
            </Button>
          </CardFooter>
        </form>
      </Card>
    </div>
  )
}

