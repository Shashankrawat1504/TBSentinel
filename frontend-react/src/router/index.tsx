import { createBrowserRouter, Navigate } from 'react-router-dom'
import { MainLayout } from '@/components/layout/MainLayout'
import { ProtectedRoute } from '@/router/ProtectedRoute'
import { LoginPage } from '@/pages/auth/LoginPage'
import { ForceChangePasswordPage } from '@/pages/auth/ForceChangePasswordPage'
import { DashboardPage } from '@/pages/dashboard/DashboardPage'
import { NewAssessmentPage } from '@/pages/assessments/NewAssessmentPage'
import { HistoryPage } from '@/pages/history/HistoryPage'
import { UsersPage } from '@/pages/users/UsersPage'
import { FederatedLearningPage } from '@/pages/federation/FederatedLearningPage'

export const router = createBrowserRouter([
  {
    path: '/login',
    element: <LoginPage />,
  },
  {
    element: <ProtectedRoute />,
    children: [
      {
        path: '/force-change-password',
        element: <ForceChangePasswordPage />,
      },
      {
        element: <MainLayout />,
        children: [
          {
            path: '/',
            element: <DashboardPage />,
          },
          {
            path: '/assessments/new',
            element: <NewAssessmentPage />,
          },
          {
            path: '/history',
            element: <HistoryPage />,
          },
          {
            element: <ProtectedRoute allowedRoles={['admin', 'researcher']} />,
            children: [
              {
                path: '/federation',
                element: <FederatedLearningPage />,
              },
            ],
          },
          {
            element: <ProtectedRoute allowedRoles={['admin']} />,
            children: [
              {
                path: '/users',
                element: <UsersPage />,
              },
            ],
          },
        ],
      },
    ],
  },
  {
    path: '*',
    element: <Navigate to="/" replace />,
  },
])

