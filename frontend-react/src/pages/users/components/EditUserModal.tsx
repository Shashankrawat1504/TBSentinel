import React, { useState, useEffect } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { UserCheck, AlertCircle, Loader2, ShieldAlert } from 'lucide-react'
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
import { useAuthStore } from '@/store/authStore'
import type { User, UserRole } from '@/types'

interface EditUserModalProps {
  user: User | null
  isOpen: boolean
  onClose: () => void
}

export const EditUserModal: React.FC<EditUserModalProps> = ({
  user,
  isOpen,
  onClose,
}) => {
  const queryClient = useQueryClient()
  const { user: currentUser } = useAuthStore()

  const [fullName, setFullName] = useState('')
  const [role, setRole] = useState<UserRole>('clinician')
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  const isSelf = currentUser?.id === user?.id

  useEffect(() => {
    if (user) {
      setFullName(user.full_name || '')
      setRole(user.role)
      setErrorMessage(null)
    }
  }, [user])

  const updateMutation = useMutation({
    mutationFn: (data: { id: string; fullName: string; role: UserRole }) =>
      usersApi.updateUser(data.id, {
        full_name: data.fullName.trim() || null,
        role: data.role,
      }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['users'] })
      onClose()
    },
    onError: (err: any) => {
      const detail =
        err?.response?.data?.detail ||
        'Failed to update user profile. Please try again.'
      setErrorMessage(detail)
    },
  })

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (!user) return
    setErrorMessage(null)

    updateMutation.mutate({
      id: user.id,
      fullName,
      role,
    })
  }

  if (!user) return null

  return (
    <Dialog open={isOpen} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <div className="flex items-center gap-2">
            <div className="size-8 rounded-md bg-blue-600/10 text-blue-600 flex items-center justify-center">
              <UserCheck className="size-4" />
            </div>
            <div>
              <DialogTitle className="text-base font-semibold">
                Edit User Account
              </DialogTitle>
              <DialogDescription className="text-xs">
                Update account details and clinical permissions for @{user.username}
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

          {isSelf && (
            <div className="p-2.5 rounded-lg bg-amber-500/10 border border-amber-500/20 text-amber-700 dark:text-amber-400 text-xs flex items-center gap-2">
              <ShieldAlert className="size-4 shrink-0" />
              <span>
                You are editing your own administrator profile. Role revocation is disabled.
              </span>
            </div>
          )}

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <Label className="text-xs text-muted-foreground">Username</Label>
              <Input
                value={user.username}
                disabled
                className="h-8 text-xs font-mono bg-muted/40 cursor-not-allowed"
              />
            </div>
            <div className="space-y-1.5">
              <Label className="text-xs text-muted-foreground">Email</Label>
              <Input
                value={user.email}
                disabled
                className="h-8 text-xs bg-muted/40 cursor-not-allowed truncate"
              />
            </div>
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="edit-fullname" className="text-xs">
              Full Name
            </Label>
            <Input
              id="edit-fullname"
              placeholder="e.g. Dr. Priya Patel, MD"
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              disabled={updateMutation.isPending}
              className="h-8 text-xs"
            />
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="edit-role" className="text-xs">
              System Role
            </Label>
            <select
              id="edit-role"
              value={role}
              onChange={(e) => setRole(e.target.value as UserRole)}
              disabled={isSelf || updateMutation.isPending}
              className="w-full h-8 px-2.5 rounded-md border border-input bg-background text-xs text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <option value="clinician">Clinician (CXR screening & notes)</option>
              <option value="researcher">Researcher (All data & model statistics)</option>
              <option value="admin">Administrator (Full institutional control)</option>
            </select>
          </div>

          <DialogFooter className="pt-2 gap-2 sm:gap-0">
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={onClose}
              disabled={updateMutation.isPending}
              className="h-8 text-xs"
            >
              Cancel
            </Button>
            <Button
              type="submit"
              size="sm"
              disabled={updateMutation.isPending}
              className="h-8 text-xs bg-cyan-600 hover:bg-cyan-700 text-white gap-1.5"
            >
              {updateMutation.isPending ? (
                <>
                  <Loader2 className="size-3.5 animate-spin" />
                  Saving...
                </>
              ) : (
                'Save Changes'
              )}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

