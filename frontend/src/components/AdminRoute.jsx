import { Navigate } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';
import LoadingSpinner from './LoadingSpinner';

// Strona tylko dla administratora; zwykły użytkownik wraca na stan powietrza.
function AdminRoute({ children }) {
  const { token, user, loading } = useAuth();

  if (loading || (token && !user)) return <LoadingSpinner />;
  if (!token) return <Navigate to="/login" replace />;
  if (!user?.is_admin) return <Navigate to="/dashboard" replace />;
  return children;
}

export default AdminRoute;
