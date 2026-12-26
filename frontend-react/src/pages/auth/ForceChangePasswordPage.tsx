import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  ShieldAlert,
  KeyRound,
  Eye,
  EyeOff,
  AlertCircle,
  Loader2,
  CheckCircle2,
  LogOut,
  Lock,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'
import { useAuthStore } from '@/store/authStore'
import { authApi } from '@/api/auth'

export const ForceChangePasswordPage: React.FC = () => {
  const { user, fetchCurrentUser, logout } = useAuthStore()
  const navigate = useNavigate()

  const [currentPassword, setCurrentPassword] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [showCurrent, setShowCurrent] = useState(false)
  const [showNew, setShowNew] = useState(false)

  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [isSuccess, setIsSuccess] = useState(false)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setErrorMessage(null)

    if (!currentPassword) {
      setErrorMessage('Please enter your current password.')
      return
    }

    if (newPassword.length < 10) {
      setErrorMessage('New password must be at least 10 characters long.')
      return
    }

    if (newPassword === 'tbsentinel2026') {
      setErrorMessage('You cannot reuse the default development password. Please select a unique, secure password.')
      return
    }

    if (newPassword === currentPassword) {
      setErrorMessage('New password must be different from your current password.')
      return
    }

    if (newPassword !== confirmPassword) {
      setErrorMessage('New passwords do not match. Please verify confirmation.')
      return
    }

    setIsSubmitting(true)
    try {
      await authApi.changePassword(currentPassword, newPassword)
      await fetchCurrentUser()
      setIsSuccess(true)
      setTimeout(() => {
        navigate('/', { replace: true })
      }, 1200)
    } catch (err: any) {
      const detail =
        err?.response?.data?.detail ||
        (Array.isArray(err?.response?.data?.detail)
          ? err.response.data.detail[0]?.msg
          : null) ||
        'Failed to update password. Please check your credentials.'
      setErrorMessage(detail)
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <div className="min-h-screen w-full flex items-center justify-center bg-slate-50 dark:bg-slate-950 p-4 relative overflow-hidden">
      <div className="absolute inset-0 bg-[linear-gradient(to_right,#80808012_1px,transparent_1px),linear-gradient(to_bottom,#80808012_1px,transparent_1px)] bg-[size:24px_24px] pointer-events-none" />

      <Card className="w-full max-w-md shadow-2xl border-amber-500/30 bg-card/95 backdrop-blur z-10">
        <CardHeader className="space-y-2 text-center pb-4">
          <div className="mx-auto size-12 rounded-xl bg-amber-500/10 text-amber-600 flex items-center justify-center font-bold shadow-sm">
            <ShieldAlert className="size-6" />
          </div>
          <CardTitle className="text-xl font-bold tracking-tight text-foreground">
            Mandatory Password Change
          </CardTitle>
          <CardDescription className="text-xs text-muted-foreground max-w-xs mx-auto">
            Account security requirement for <strong>@{user?.username}</strong>
          </CardDescription>
        </CardHeader>

        {isSuccess ? (
          <CardContent className="py-8 flex flex-col items-center justify-center text-center space-y-3">
            <div className="size-12 rounded-full bg-emerald-500/10 text-emerald-600 flex items-center justify-center animate-bounce">
              <CheckCircle2 className="size-6" />
            </div>
            <div>
              <h4 className="text-base font-semibold text-foreground">
                Password Successfully Updated
              </h4>
              <p className="text-xs text-muted-foreground mt-1">
                Redirecting to clinical dashboard...
              </p>
            </div>
          </CardContent>
        ) : (
          <form onSubmit={handleSubmit}>
            <CardContent className="space-y-4">
              <div className="p-3 rounded-lg bg-amber-500/10 border border-amber-500/20 text-amber-800 dark:text-amber-300 text-xs flex items-start gap-2.5">
                <Lock className="size-4 shrink-0 mt-0.5 text-amber-600" />
                <div className="space-y-1">
                  <span className="font-semibold block">First-Run Security Lock</span>
                  <span className="leading-relaxed block">
                    This account is currently configured with default development credentials. For institutional security and clinical data protection, you must choose a new password before accessing TBSentinel.
                  </span>
                </div>
              </div>

              {errorMessage && (
                <div className="p-3 rounded-lg bg-destructive/10 border border-destructive/20 text-destructive text-xs flex items-start gap-2">
                  <AlertCircle className="size-4 shrink-0 mt-0.5" />
                  <span>{errorMessage}</span>
                </div>
              )}

              {/* Current Password */}
              <div className="space-y-1.5">
                <Label htmlFor="current-pw" className="text-xs">
                  Current Password
                </Label>
                <div className="relative">
                  <Input
                    id="current-pw"
                    type={showCurrent ? 'text' : 'password'}
                    placeholder="Enter current password (e.g. tbsentinel2026)"
                    value={currentPassword}
                    onChange={(e) => setCurrentPassword(e.target.value)}
                    disabled={isSubmitting}
                    className="h-9 text-xs pr-8 font-mono"
                    required
                  />
                  <button
                    type="button"
                    onClick={() => setShowCurrent(!showCurrent)}
                    tabIndex={-1}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                  >
                    {showCurrent ? <EyeOff className="size-3.5" /> : <Eye className="size-3.5" />}
                  </button>
                </div>
              </div>

              {/* New Password */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <Label htmlFor="new-pw" className="text-xs">
                    New Password
                  </Label>
                  <span className="text-[10px] text-muted-foreground font-mono">
                    Min. 10 chars
                  </span>
                </div>
                <div className="relative">
                  <Input
                    id="new-pw"
                    type={showNew ? 'text' : 'password'}
                    placeholder="Create a strong password..."
                    value={newPassword}
                    onChange={(e) => setNewPassword(e.target.value)}
                    disabled={isSubmitting}
                    className="h-9 text-xs pr-8 font-mono"
                    required
                  />
                  <button
                    type="button"
                    onClick={() => setShowNew(!showNew)}
                    tabIndex={-1}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                  >
                    {showNew ? <EyeOff className="size-3.5" /> : <Eye className="size-3.5" />}
                  </button>
                </div>
              </div>

              {/* Confirm Password */}
              <div className="space-y-1.5">
                <Label htmlFor="confirm-pw" className="text-xs">
                  Confirm New Password
                </Label>
                <Input
                  id="confirm-pw"
                  type="password"
                  placeholder="Repeat new password..."
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  disabled={isSubmitting}
                  className="h-9 text-xs font-mono"
                  required
                />
              </div>
            </CardContent>

            <CardFooter className="flex flex-col gap-2 pt-2">
              <Button
                type="submit"
                disabled={isSubmitting}
                className="w-full h-9 text-xs font-medium bg-cyan-600 hover:bg-cyan-700 text-white gap-2 shadow-sm"
              >
                {isSubmitting ? (
                  <>
                    <Loader2 className="size-4 animate-spin" />
                    Updating Password...
                  </>
                ) : (
                  <>
                    <KeyRound className="size-4" />
                    Save New Password & Continue
                  </>
                )}
              </Button>

              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={() => logout()}
                disabled={isSubmitting}
                className="w-full text-xs text-muted-foreground hover:text-foreground gap-1.5"
              >
                <LogOut className="size-3.5" />
                Sign Out
              </Button>
            </CardFooter>
          </form>
        )}
      </Card>
    </div>
  )
}

