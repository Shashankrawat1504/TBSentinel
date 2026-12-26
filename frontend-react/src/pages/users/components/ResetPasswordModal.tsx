import React, { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { KeyRound, AlertCircle, Eye, EyeOff, Loader2, CheckCircle2 } from 'lucide-react'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { usersApi } from '@/api/users'
import type { User } from '@/types'

interface ResetPasswordModalProps {
  user: User | null
  isOpen: boolean
  onClose: () => void
}

export const ResetPasswordModal: React.FC<ResetPasswordModalProps> = ({
  user,
  isOpen,
  onClose,
}) => {
  const [newPassword, setNewPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [isSuccess, setIsSuccess] = useState(false)

  const resetState = () => {
    setNewPassword('')
    setShowPassword(false)
    setErrorMessage(null)
    setIsSuccess(false)
  }

  const handleOpenChange = (open: boolean) => {
    if (!open) {
      resetState()
      onClose()
    }
  }

  const resetMutation = useMutation({
    mutationFn: (data: { id: string; newPassword: string }) =>
      usersApi.resetPassword(data.id, { new_password: data.newPassword }),
    onSuccess: () => {
      setIsSuccess(true)
      setTimeout(() => {
        resetState()
        onClose()
      }, 1500)
    },
    onError: (err: any) => {
      const detail =
        err?.response?.data?.detail ||
        'Failed to reset password. Please verify requirements.'
      setErrorMessage(detail)
    },
  })

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (!user) return
    setErrorMessage(null)

    if (newPassword.length < 10) {
      setErrorMessage('Password must be at least 10 characters long.')
      return
    }

    resetMutation.mutate({
      id: user.id,
      newPassword,
    })
  }

  if (!user) return null

  return (
    <Dialog open={isOpen} onOpenChange={handleOpenChange}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <div className="flex items-center gap-2">
            <div className="size-8 rounded-md bg-amber-600/10 text-amber-600 flex items-center justify-center">
              <KeyRound className="size-4" />
            </div>
            <div>
              <DialogTitle className="text-base font-semibold">
                Reset Account Password
              </DialogTitle>
              <DialogDescription className="text-xs">
                Set a new password for @{user.username} ({user.email})
              </DialogDescription>
            </div>
          </div>
        </DialogHeader>

        {isSuccess ? (
          <div className="py-6 flex flex-col items-center justify-center text-center space-y-2">
            <div className="size-10 rounded-full bg-emerald-500/10 text-emerald-600 flex items-center justify-center">
              <CheckCircle2 className="size-6" />
            </div>
            <p className="text-sm font-medium text-foreground">
              Password Successfully Reset!
            </p>
            <p className="text-xs text-muted-foreground">
              The user can now sign in using their updated password.
            </p>
          </div>
        ) : (
          <form onSubmit={handleSubmit} className="space-y-4 py-2">
            {errorMessage && (
              <div className="p-3 rounded-lg bg-destructive/10 border border-destructive/20 text-destructive text-xs flex items-start gap-2">
                <AlertCircle className="size-4 shrink-0 mt-0.5" />
                <span>{errorMessage}</span>
              </div>
            )}

            <div className="p-3 rounded-lg bg-muted/40 border border-border text-xs text-muted-foreground space-y-1">
              <span className="font-semibold text-foreground block">
                Security Notice
              </span>
              <span>
                Resetting this password immediately overwrites existing credentials. The user should be instructed to change it upon their next sign-in.
              </span>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <Label htmlFor="admin-new-password" className="text-xs">
                  New Password <span className="text-destructive">*</span>
                </Label>
                <span className="text-[10px] text-muted-foreground font-mono">
                  Min. 10 chars
                </span>
              </div>
              <div className="relative">
                <Input
                  id="admin-new-password"
                  type={showPassword ? 'text' : 'password'}
                  placeholder="Enter new password..."
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  disabled={resetMutation.isPending}
                  className="h-8 text-xs pr-8 font-mono"
                  required
                />
                <button
                  type="button"
                  onClick={() => setShowPassword(!showPassword)}
                  tabIndex={-1}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground transition-colors"
                >
                  {showPassword ? (
                    <EyeOff className="size-3.5" />
                  ) : (
                    <Eye className="size-3.5" />
                  )}
                </button>
              </div>
            </div>

            <DialogFooter className="pt-2 gap-2 sm:gap-0">
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={onClose}
                disabled={resetMutation.isPending}
                className="h-8 text-xs"
              >
                Cancel
              </Button>
              <Button
                type="submit"
                size="sm"
                disabled={resetMutation.isPending}
                className="h-8 text-xs bg-amber-600 hover:bg-amber-700 text-white gap-1.5"
              >
                {resetMutation.isPending ? (
                  <>
                    <Loader2 className="size-3.5 animate-spin" />
                    Updating...
                  </>
                ) : (
                  'Reset Password'
                )}
              </Button>
            </DialogFooter>
          </form>
        )}
      </DialogContent>
    </Dialog>
  )
}

