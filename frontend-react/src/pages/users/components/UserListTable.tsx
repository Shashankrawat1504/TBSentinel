import React from 'react'
import { format } from 'date-fns'
import {
  MoreVertical,
  Shield,
  Stethoscope,
  Microscope,
  KeyRound,
  UserX,
  UserCheck,
  Edit2,
  XCircle,
} from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { useAuthStore } from '@/store/authStore'
import type { User, UserRole } from '@/types'

interface UserListTableProps {
  users: User[]
  onEdit: (user: User) => void
  onResetPassword: (user: User) => void
  onToggleStatus: (user: User) => void
}

const getRoleConfig = (role: UserRole) => {
  switch (role) {
    case 'admin':
      return {
        label: 'Admin',
        icon: Shield,
        className: 'bg-purple-500/10 text-purple-600 border-purple-500/20',
      }
    case 'clinician':
      return {
        label: 'Clinician',
        icon: Stethoscope,
        className: 'bg-cyan-500/10 text-cyan-600 border-cyan-500/20',
      }
    case 'researcher':
      return {
        label: 'Researcher',
        icon: Microscope,
        className: 'bg-amber-500/10 text-amber-600 border-amber-500/20',
      }
  }
}

export const UserListTable: React.FC<UserListTableProps> = ({
  users,
  onEdit,
  onResetPassword,
  onToggleStatus,
}) => {
  const { user: currentUser } = useAuthStore()

  return (
    <div className="overflow-x-auto rounded-lg border border-border bg-card">
      <table className="w-full text-left border-collapse text-xs">
        <thead>
          <tr className="border-b border-border bg-muted/40 text-muted-foreground font-medium">
            <th className="py-3 px-4 font-medium">User Profile</th>
            <th className="py-3 px-4 font-medium">Role</th>
            <th className="py-3 px-4 font-medium">Status</th>
            <th className="py-3 px-4 font-medium">Created</th>
            <th className="py-3 px-4 font-medium text-right">Actions</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {users.map((u) => {
            const roleConfig = getRoleConfig(u.role)
            const RoleIcon = roleConfig.icon
            const isSelf = currentUser?.id === u.id

            // Initials
            const initials = u.full_name
              ? u.full_name
                  .split(' ')
                  .map((n) => n[0])
                  .join('')
                  .toUpperCase()
                  .slice(0, 2)
              : u.username.slice(0, 2).toUpperCase()

            return (
              <tr
                key={u.id}
                className="hover:bg-muted/30 transition-colors group"
              >
                {/* User Profile */}
                <td className="py-3 px-4">
                  <div className="flex items-center gap-3">
                    <div className="size-8 rounded-full bg-muted flex items-center justify-center font-bold text-xs text-foreground/80 border border-border shrink-0">
                      {initials}
                    </div>
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className="font-medium text-foreground truncate block">
                          {u.full_name || u.username}
                        </span>
                        {isSelf && (
                          <Badge
                            variant="secondary"
                            className="text-[10px] h-4 px-1.5 font-normal bg-cyan-600/10 text-cyan-600 border border-cyan-600/20"
                          >
                            You
                          </Badge>
                        )}
                      </div>
                      <div className="flex items-center gap-2 text-muted-foreground text-[11px]">
                        <span className="font-mono">@{u.username}</span>
                        <span>•</span>
                        <span className="truncate">{u.email}</span>
                      </div>
                    </div>
                  </div>
                </td>

                {/* Role */}
                <td className="py-3 px-4">
                  <Badge
                    variant="outline"
                    className={`gap-1 font-normal text-[11px] ${roleConfig.className}`}
                  >
                    <RoleIcon className="size-3" />
                    {roleConfig.label}
                  </Badge>
                </td>

                {/* Status */}
                <td className="py-3 px-4">
                  {u.is_active ? (
                    <div className="inline-flex items-center gap-1.5 text-emerald-600 font-medium text-[11px]">
                      <span className="relative flex size-2">
                        <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                        <span className="relative inline-flex rounded-full size-2 bg-emerald-500"></span>
                      </span>
                      Active
                    </div>
                  ) : (
                    <div className="inline-flex items-center gap-1.5 text-muted-foreground font-medium text-[11px]">
                      <XCircle className="size-3 text-destructive" />
                      Suspended
                    </div>
                  )}
                </td>

                {/* Created Date */}
                <td className="py-3 px-4 text-muted-foreground font-mono text-[11px]">
                  {format(new Date(u.created_at), 'MMM d, yyyy')}
                </td>

                {/* Actions Dropdown */}
                <td className="py-3 px-4 text-right">
                  <DropdownMenu>
                    <DropdownMenuTrigger asChild>
                      <Button
                        variant="ghost"
                        size="sm"
                        className="size-7 p-0 hover:bg-muted text-muted-foreground hover:text-foreground"
                      >
                        <MoreVertical className="size-4" />
                        <span className="sr-only">Open menu</span>
                      </Button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end" className="w-48 text-xs">
                      <DropdownMenuLabel className="text-[11px] font-mono text-muted-foreground">
                        Actions (@{u.username})
                      </DropdownMenuLabel>
                      <DropdownMenuSeparator />

                      <DropdownMenuItem
                        onClick={() => onEdit(u)}
                        className="gap-2 cursor-pointer"
                      >
                        <Edit2 className="size-3.5 text-blue-600" />
                        Edit Details & Role
                      </DropdownMenuItem>

                      <DropdownMenuItem
                        onClick={() => onResetPassword(u)}
                        className="gap-2 cursor-pointer"
                      >
                        <KeyRound className="size-3.5 text-amber-600" />
                        Reset Password
                      </DropdownMenuItem>

                      <DropdownMenuSeparator />

                      <DropdownMenuItem
                        onClick={() => onToggleStatus(u)}
                        disabled={isSelf && u.is_active}
                        className={`gap-2 cursor-pointer ${
                          u.is_active
                            ? 'text-destructive focus:text-destructive'
                            : 'text-emerald-600 focus:text-emerald-600'
                        }`}
                      >
                        {u.is_active ? (
                          <>
                            <UserX className="size-3.5" />
                            Deactivate Account
                          </>
                        ) : (
                          <>
                            <UserCheck className="size-3.5" />
                            Reactivate Account
                          </>
                        )}
                      </DropdownMenuItem>
                    </DropdownMenuContent>
                  </DropdownMenu>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
