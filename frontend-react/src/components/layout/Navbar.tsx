import React from 'react'
import { LogOut, User as UserIcon, Shield } from 'lucide-react'
import { useAuthStore } from '@/store/authStore'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { Avatar, AvatarFallback } from '@/components/ui/avatar'

export const Navbar: React.FC = () => {
  const { user, logout } = useAuthStore()

  const getInitials = (name?: string | null, username?: string) => {
    if (name) {
      return name
        .split(' ')
        .map((p) => p[0])
        .join('')
        .toUpperCase()
        .slice(0, 2)
    }
    return (username || 'U').slice(0, 2).toUpperCase()
  }

  const roleVariant = (role?: string) => {
    switch (role) {
      case 'admin':
        return 'destructive'
      case 'researcher':
        return 'warning'
      case 'clinician':
      default:
        return 'info'
    }
  }

  return (
    <header className="h-16 border-b border-border bg-background/80 backdrop-blur sticky top-0 z-20 px-8 flex items-center justify-between">
      <div className="flex items-center gap-3">
        <h1 className="text-lg font-semibold tracking-tight text-foreground">
          Chest X-Ray Clinical Screening
        </h1>
        <Badge variant="outline" className="text-xs text-muted-foreground border-border">
          v2.0-Alpha
        </Badge>
      </div>

      <div className="flex items-center gap-4">
        {user && (
          <Badge variant={roleVariant(user.role)} className="capitalize text-xs font-medium">
            <Shield className="size-3 mr-1" />
            {user.role}
          </Badge>
        )}

        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button variant="ghost" className="relative size-9 rounded-full ring-1 ring-border">
              <Avatar className="size-9">
                <AvatarFallback className="bg-primary/10 text-primary text-xs font-semibold">
                  {getInitials(user?.full_name, user?.username)}
                </AvatarFallback>
              </Avatar>
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent className="w-56" align="end" forceMount>
            <DropdownMenuLabel className="font-normal">
              <div className="flex flex-col space-y-1">
                <p className="text-sm font-semibold leading-none text-foreground">
                  {user?.full_name || user?.username}
                </p>
                <p className="text-xs leading-none text-muted-foreground">
                  {user?.email}
                </p>
              </div>
            </DropdownMenuLabel>
            <DropdownMenuSeparator />
            <DropdownMenuItem className="text-xs text-muted-foreground cursor-default">
              <UserIcon className="mr-2 size-4" />
              <span>Username: @{user?.username}</span>
            </DropdownMenuItem>
            <DropdownMenuSeparator />
            <DropdownMenuItem
              onClick={logout}
              className="text-destructive focus:bg-destructive/10 focus:text-destructive cursor-pointer"
            >
              <LogOut className="mr-2 size-4" />
              <span>Log out</span>
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    </header>
  )
}

