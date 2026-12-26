import React from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, UserX, UserCheck, Loader2 } from 'lucide-react'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { usersApi } from '@/api/users'
import { useAuthStore } from '@/store/authStore'
import type { User } from '@/types'

interface ConfirmStatusModalProps {
  user: User | null
  isOpen: boolean
  onClose: () => void
}

export const ConfirmStatusModal: React.FC<ConfirmStatusModalProps> = ({
  user,
  isOpen,
  onClose,
}) => {
  const queryClient = useQueryClient()
  const { user: currentUser } = useAuthStore()

  const isSelf = currentUser?.id === user?.id
  const isDeactivating = user?.is_active ?? true

  const toggleMutation = useMutation({
    mutationFn: (data: { id: string; isActive: boolean }) =>
      usersApi.updateUser(data.id, { is_active: data.isActive }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['users'] })
      onClose()
    },
  })

  if (!user) return null

  const handleConfirm = () => {
    toggleMutation.mutate({
      id: user.id,
      isActive: !isDeactivating,
    })
  }

  return (
    <Dialog open={isOpen} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <div className="flex items-center gap-2">
            <div
              className={`size-8 rounded-md flex items-center justify-center ${
                isDeactivating
                  ? 'bg-destructive/10 text-destructive'
                  : 'bg-emerald-600/10 text-emerald-600'
              }`}
            >
              {isDeactivating ? (
                <UserX className="size-4" />
              ) : (
                <UserCheck className="size-4" />
              )}
            </div>
            <div>
              <DialogTitle className="text-base font-semibold">
                {isDeactivating ? 'Deactivate User Account' : 'Reactivate User Account'}
              </DialogTitle>
              <DialogDescription className="text-xs">
                Account status control for @{user.username}
              </DialogDescription>
            </div>
          </div>
        </DialogHeader>

        <div className="py-2 space-y-3">
          {isSelf && isDeactivating ? (
            <div className="p-3 rounded-lg bg-destructive/10 border border-destructive/20 text-destructive text-xs flex items-start gap-2">
              <AlertTriangle className="size-4 shrink-0 mt-0.5" />
              <span>
                Safety Lock: You cannot deactivate your own active administrator account.
              </span>
            </div>
          ) : (
            <p className="text-xs text-muted-foreground leading-relaxed">
              {isDeactivating ? (
                <>
                  Are you sure you want to deactivate{' '}
                  <strong className="text-foreground">
                    {user.full_name || user.username}
                  </strong>
                  ? They will be immediately blocked from logging into TBSentinel, and all active sessions will be revoked.
                </>
              ) : (
                <>
                  Are you sure you want to restore access for{' '}
                  <strong className="text-foreground">
                    {user.full_name || user.username}
                  </strong>
                  ? They will regain permission to sign in and access TBSentinel according to their assigned role ({user.role}).
                </>
              )}
            </p>
          )}

          <div className="p-2.5 rounded-md bg-muted/40 border border-border text-xs flex justify-between items-center">
            <span className="text-muted-foreground">User ID:</span>
            <span className="font-mono text-[11px] text-foreground">
              {user.id}
            </span>
          </div>
        </div>

        <DialogFooter className="pt-2 gap-2 sm:gap-0">
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={onClose}
            disabled={toggleMutation.isPending}
            className="h-8 text-xs"
          >
            Cancel
          </Button>
          <Button
            type="button"
            size="sm"
            onClick={handleConfirm}
            disabled={isSelf || toggleMutation.isPending}
            className={`h-8 text-xs gap-1.5 text-white ${
              isDeactivating
                ? 'bg-destructive hover:bg-destructive/90'
                : 'bg-emerald-600 hover:bg-emerald-700'
            }`}
          >
            {toggleMutation.isPending ? (
              <>
                <Loader2 className="size-3.5 animate-spin" />
                Updating...
              </>
            ) : isDeactivating ? (
              'Deactivate Account'
            ) : (
              'Reactivate Account'
            )}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

