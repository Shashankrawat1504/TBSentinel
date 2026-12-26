import React, { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Users,
  Shield,
  UserPlus,
  Search,
  RefreshCw,
  Stethoscope,
  Microscope,
  CheckCircle2,
  AlertCircle,
  X,
  Filter,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent } from '@/components/ui/card'
import { usersApi } from '@/api/users'
import { UserListTable } from './components/UserListTable'
import { CreateUserModal } from './components/CreateUserModal'
import { EditUserModal } from './components/EditUserModal'
import { ResetPasswordModal } from './components/ResetPasswordModal'
import { ConfirmStatusModal } from './components/ConfirmStatusModal'
import type { User } from '@/types'

export const UsersPage: React.FC = () => {
  // Modal states
  const [isCreateOpen, setIsCreateOpen] = useState(false)
  const [selectedUserForEdit, setSelectedUserForEdit] = useState<User | null>(null)
  const [selectedUserForPassword, setSelectedUserForPassword] = useState<User | null>(null)
  const [selectedUserForStatus, setSelectedUserForStatus] = useState<User | null>(null)

  // Filters
  const [searchTerm, setSearchTerm] = useState('')
  const [roleFilter, setRoleFilter] = useState<string>('all')
  const [statusFilter, setStatusFilter] = useState<string>('all')

  // Query users
  const {
    data: users = [],
    isLoading,
    isError,
    error,
    refetch,
    isFetching,
  } = useQuery({
    queryKey: ['users'],
    queryFn: usersApi.getUsers,
  })

  // Filtered users calculation
  const filteredUsers = useMemo(() => {
    return users.filter((u) => {
      // Search term
      if (searchTerm) {
        const term = searchTerm.toLowerCase()
        const matchesUsername = u.username.toLowerCase().includes(term)
        const matchesEmail = u.email.toLowerCase().includes(term)
        const matchesName = u.full_name?.toLowerCase().includes(term)
        if (!matchesUsername && !matchesEmail && !matchesName) return false
      }

      // Role filter
      if (roleFilter !== 'all' && u.role !== roleFilter) {
        return false
      }

      // Status filter
      if (statusFilter === 'active' && !u.is_active) return false
      if (statusFilter === 'suspended' && u.is_active) return false

      return true
    })
  }, [users, searchTerm, roleFilter, statusFilter])

  // Aggregate Metrics
  const stats = useMemo(() => {
    const total = users.length
    const clinicians = users.filter((u) => u.role === 'clinician').length
    const researchers = users.filter((u) => u.role === 'researcher').length
    const admins = users.filter((u) => u.role === 'admin').length
    const active = users.filter((u) => u.is_active).length
    return { total, clinicians, researchers, admins, active }
  }, [users])

  return (
    <div className="space-y-6 max-w-6xl pb-12">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <div className="size-8 rounded-lg bg-cyan-600/10 text-cyan-600 flex items-center justify-center">
              <Users className="size-4" />
            </div>
            <h2 className="text-2xl font-bold tracking-tight text-foreground">
              User & Access Management
            </h2>
            <Badge variant="outline" className="text-xs bg-purple-500/10 text-purple-600 border-purple-500/20">
              <Shield className="size-3 mr-1" />
              Admin Only
            </Badge>
          </div>
          <p className="text-sm text-muted-foreground mt-1">
            Provision clinician and researcher accounts, manage RBAC permissions, and control institutional access.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => refetch()}
            disabled={isFetching}
            className="h-8 text-xs gap-1.5"
          >
            <RefreshCw className={`size-3.5 ${isFetching ? 'animate-spin text-cyan-600' : ''}`} />
            Refresh
          </Button>

          <Button
            size="sm"
            onClick={() => setIsCreateOpen(true)}
            className="h-8 text-xs bg-cyan-600 hover:bg-cyan-700 text-white gap-1.5"
          >
            <UserPlus className="size-3.5" />
            Provision User
          </Button>
        </div>
      </div>

      {/* Aggregate Metric Cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <Card className="bg-card">
          <CardContent className="p-4 flex items-center justify-between">
            <div>
              <p className="text-[11px] font-medium text-muted-foreground uppercase tracking-wider">
                Total Users
              </p>
              <h3 className="text-2xl font-bold text-foreground mt-0.5">
                {isLoading ? '-' : stats.total}
              </h3>
              <p className="text-[10px] text-emerald-600 font-medium flex items-center gap-1 mt-1">
                <CheckCircle2 className="size-2.5" />
                {stats.active} active accounts
              </p>
            </div>
            <div className="size-9 rounded-lg bg-muted flex items-center justify-center text-muted-foreground">
              <Users className="size-4" />
            </div>
          </CardContent>
        </Card>

        <Card className="bg-card">
          <CardContent className="p-4 flex items-center justify-between">
            <div>
              <p className="text-[11px] font-medium text-muted-foreground uppercase tracking-wider">
                Clinicians
              </p>
              <h3 className="text-2xl font-bold text-cyan-600 mt-0.5">
                {isLoading ? '-' : stats.clinicians}
              </h3>
              <p className="text-[10px] text-muted-foreground mt-1">
                Screening & notes
              </p>
            </div>
            <div className="size-9 rounded-lg bg-cyan-600/10 text-cyan-600 flex items-center justify-center">
              <Stethoscope className="size-4" />
            </div>
          </CardContent>
        </Card>

        <Card className="bg-card">
          <CardContent className="p-4 flex items-center justify-between">
            <div>
              <p className="text-[11px] font-medium text-muted-foreground uppercase tracking-wider">
                Researchers
              </p>
              <h3 className="text-2xl font-bold text-amber-600 mt-0.5">
                {isLoading ? '-' : stats.researchers}
              </h3>
              <p className="text-[10px] text-muted-foreground mt-1">
                Institution analytics
              </p>
            </div>
            <div className="size-9 rounded-lg bg-amber-600/10 text-amber-600 flex items-center justify-center">
              <Microscope className="size-4" />
            </div>
          </CardContent>
        </Card>

        <Card className="bg-card">
          <CardContent className="p-4 flex items-center justify-between">
            <div>
              <p className="text-[11px] font-medium text-muted-foreground uppercase tracking-wider">
                Administrators
              </p>
              <h3 className="text-2xl font-bold text-purple-600 mt-0.5">
                {isLoading ? '-' : stats.admins}
              </h3>
              <p className="text-[10px] text-muted-foreground mt-1">
                Security & RBAC
              </p>
            </div>
            <div className="size-9 rounded-lg bg-purple-600/10 text-purple-600 flex items-center justify-center">
              <Shield className="size-4" />
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Filter and Search Bar */}
      <Card className="bg-card">
        <CardContent className="p-3">
          <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3">
            {/* Search */}
            <div className="relative flex-1">
              <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 size-3.5 text-muted-foreground" />
              <Input
                placeholder="Filter by name, username, or email..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="pl-8 pr-8 h-8 text-xs"
              />
              {searchTerm && (
                <button
                  type="button"
                  onClick={() => setSearchTerm('')}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                >
                  <X className="size-3.5" />
                </button>
              )}
            </div>

            {/* Role Filter */}
            <div className="flex items-center gap-2">
              <div className="flex items-center gap-1 text-muted-foreground text-xs shrink-0">
                <Filter className="size-3.5" />
                <span>Role:</span>
              </div>
              <select
                value={roleFilter}
                onChange={(e) => setRoleFilter(e.target.value)}
                className="h-8 px-2.5 rounded-md border border-input bg-background text-xs text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              >
                <option value="all">All Roles</option>
                <option value="clinician">Clinicians</option>
                <option value="researcher">Researchers</option>
                <option value="admin">Administrators</option>
              </select>

              {/* Status Filter */}
              <select
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
                className="h-8 px-2.5 rounded-md border border-input bg-background text-xs text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              >
                <option value="all">All Statuses</option>
                <option value="active">Active Only</option>
                <option value="suspended">Suspended Only</option>
              </select>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Main Table / State View */}
      {isLoading ? (
        <Card className="bg-card">
          <CardContent className="p-12 flex flex-col items-center justify-center space-y-3">
            <RefreshCw className="size-6 text-cyan-600 animate-spin" />
            <p className="text-xs text-muted-foreground font-mono">
              Loading user registry...
            </p>
          </CardContent>
        </Card>
      ) : isError ? (
        <Card className="bg-destructive/10 border border-destructive/20">
          <CardContent className="p-6 flex flex-col items-center justify-center text-center space-y-3">
            <AlertCircle className="size-6 text-destructive" />
            <div>
              <h4 className="text-sm font-semibold text-destructive">
                Failed to load user accounts
              </h4>
              <p className="text-xs text-muted-foreground mt-1">
                {(error as any)?.message || 'An unexpected error occurred while communicating with the API.'}
              </p>
            </div>
            <Button
              variant="outline"
              size="sm"
              onClick={() => refetch()}
              className="h-8 text-xs gap-1.5"
            >
              <RefreshCw className="size-3.5" />
              Try Again
            </Button>
          </CardContent>
        </Card>
      ) : filteredUsers.length === 0 ? (
        <Card className="bg-card border-dashed">
          <CardContent className="p-12 flex flex-col items-center justify-center text-center space-y-3">
            <div className="size-10 rounded-full bg-muted flex items-center justify-center text-muted-foreground">
              <Users className="size-5" />
            </div>
            <div>
              <h4 className="text-sm font-semibold text-foreground">
                No users found
              </h4>
              <p className="text-xs text-muted-foreground mt-1">
                {searchTerm || roleFilter !== 'all' || statusFilter !== 'all'
                  ? 'No users match your active filter criteria. Try clearing search filters.'
                  : 'No user accounts have been provisioned in the database yet.'}
              </p>
            </div>
            {(searchTerm || roleFilter !== 'all' || statusFilter !== 'all') && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  setSearchTerm('')
                  setRoleFilter('all')
                  setStatusFilter('all')
                }}
                className="h-8 text-xs"
              >
                Clear Filters
              </Button>
            )}
          </CardContent>
        </Card>
      ) : (
        <UserListTable
          users={filteredUsers}
          onEdit={(u) => setSelectedUserForEdit(u)}
          onResetPassword={(u) => setSelectedUserForPassword(u)}
          onToggleStatus={(u) => setSelectedUserForStatus(u)}
        />
      )}

      {/* Modals */}
      <CreateUserModal
        isOpen={isCreateOpen}
        onClose={() => setIsCreateOpen(false)}
      />

      <EditUserModal
        user={selectedUserForEdit}
        isOpen={!!selectedUserForEdit}
        onClose={() => setSelectedUserForEdit(null)}
      />

      <ResetPasswordModal
        user={selectedUserForPassword}
        isOpen={!!selectedUserForPassword}
        onClose={() => setSelectedUserForPassword(null)}
      />

      <ConfirmStatusModal
        user={selectedUserForStatus}
        isOpen={!!selectedUserForStatus}
        onClose={() => setSelectedUserForStatus(null)}
      />
    </div>
  )
}
