import React, { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { UserPlus, AlertCircle, Eye, EyeOff, Loader2 } from 'lucide-react'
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
import type { UserRole } from '@/types'

interface CreateUserModalProps {
  isOpen: boolean
  onClose: () => void
}

export const CreateUserModal: React.FC<CreateUserModalProps> = ({
  isOpen,
  onClose,
}) => {
  const queryClient = useQueryClient()

  const [username, setUsername] = useState('')
  const [email, setEmail] = useState('')
  const [fullName, setFullName] = useState('')
  const [role, setRole] = useState<UserRole>('clinician')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  const resetForm = () => {
    setUsername('')
    setEmail('')
    setFullName('')
    setRole('clinician')
    setPassword('')
    setShowPassword(false)
    setErrorMessage(null)
  }

  const handleOpenChange = (open: boolean) => {
    if (!open) {
      resetForm()
      onClose()
    }
  }

  const createMutation = useMutation({
    mutationFn: usersApi.createUser,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['users'] })
      resetForm()
      onClose()
    },
    onError: (err: any) => {
      const detail =
        err?.response?.data?.detail ||
        (Array.isArray(err?.response?.data?.detail)
          ? err.response.data.detail[0]?.msg
          : null) ||
        'Failed to provision user account. Please verify input data.'
      setErrorMessage(detail)
    },
  })

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    setErrorMessage(null)

    if (!username.trim()) {
      setErrorMessage('Username is required.')
      return
    }

    if (!email.trim() || !email.includes('@')) {
      setErrorMessage('Please provide a valid email address.')
      return
    }

    if (password.length < 10) {
      setErrorMessage('Password must be at least 10 characters long.')
      return
    }

    createMutation.mutate({
      username: username.trim(),
      email: email.trim(),
      full_name: fullName.trim() || null,
      role,
      password,
    })
  }

  return (
    <Dialog open={isOpen} onOpenChange={handleOpenChange}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <div className="flex items-center gap-2">
            <div className="size-8 rounded-md bg-cyan-600/10 text-cyan-600 flex items-center justify-center">
              <UserPlus className="size-4" />
            </div>
            <div>
              <DialogTitle className="text-base font-semibold">
                Provision New User
              </DialogTitle>
              <DialogDescription className="text-xs">
                Create a clinician, researcher, or institutional admin account.
              </DialogDescription>
            </div>
          </div>
        </DialogHeader>

        <form onSubmit={handleSubmit} className="space-y-4 py-2">
          {errorMessage && (
            <div className="p-3 rounded-lg bg-destructive/10 border border-destructive/20 text-destructive text-xs flex items-start gap-2">
              <AlertCircle className="size-4 shrink-0 mt-0.5" />
              <span>{errorMessage}</span>
            </div>
          )}

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <Label htmlFor="new-username" className="text-xs">
                Username <span className="text-destructive">*</span>
              </Label>
              <Input
                id="new-username"
                placeholder="e.g. dr_patel"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                disabled={createMutation.isPending}
                className="h-8 text-xs font-mono"
                required
              />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="new-role" className="text-xs">
                Role <span className="text-destructive">*</span>
              </Label>
              <select
                id="new-role"
                value={role}
                onChange={(e) => setRole(e.target.value as UserRole)}
                disabled={createMutation.isPending}
                className="w-full h-8 px-2.5 rounded-md border border-input bg-background text-xs text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              >
                <option value="clinician">Clinician (Default)</option>
                <option value="researcher">Researcher</option>
                <option value="admin">Administrator</option>
              </select>
            </div>
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="new-email" className="text-xs">
              Email Address <span className="text-destructive">*</span>
            </Label>
            <Input
              id="new-email"
              type="email"
              placeholder="e.g. doctor@hospital.org"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              disabled={createMutation.isPending}
              className="h-8 text-xs"
              required
            />
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="new-fullname" className="text-xs">
              Full Name
            </Label>
            <Input
              id="new-fullname"
              placeholder="e.g. Dr. Priya Patel, MD"
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              disabled={createMutation.isPending}
              className="h-8 text-xs"
            />
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <Label htmlFor="new-password" className="text-xs">
                Initial Password <span className="text-destructive">*</span>
              </Label>
              <span className="text-[10px] text-muted-foreground font-mono">
                Min. 10 chars
              </span>
            </div>
            <div className="relative">
              <Input
                id="new-password"
                type={showPassword ? 'text' : 'password'}
                placeholder="••••••••••••"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                disabled={createMutation.isPending}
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
              disabled={createMutation.isPending}
              className="h-8 text-xs"
            >
              Cancel
            </Button>
            <Button
              type="submit"
              size="sm"
              disabled={createMutation.isPending}
              className="h-8 text-xs bg-cyan-600 hover:bg-cyan-700 text-white gap-1.5"
            >
              {createMutation.isPending ? (
                <>
                  <Loader2 className="size-3.5 animate-spin" />
                  Provisioning...
                </>
              ) : (
                'Create Account'
              )}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

