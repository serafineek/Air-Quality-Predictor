import { Routes, Route, Navigate } from 'react-router-dom';
import { ToastContainer } from 'react-toastify';
import 'react-toastify/dist/ReactToastify.css';
import Login from './pages/Login';
import Register from './pages/Register';
import Dashboard from './pages/Dashboard';
import Profile from './pages/Profile';
import Models from './pages/Models';
import Analysis from './pages/Analysis';
import History from './pages/History';
import Csv from './pages/Csv';
import Correlations from './pages/Correlations';
import Statistics from './pages/Statistics';
import Navbar from './components/Navbar';
import Footer from './components/Footer';
import ProtectedRoute from './components/ProtectedRoute';
import AdminRoute from './components/AdminRoute';
import { useAuth } from './context/AuthContext';
import { useTheme } from './context/ThemeContext';
import './App.css';

function App() {
  const { token, loading } = useAuth();
  const { theme } = useTheme();

  if (loading) {
    return null;
  }

  return (
    <div className="app">
      <Navbar />
      <main className="main-content">
        <Routes>
          <Route
            path="/"
            element={<Navigate to="/dashboard" replace />}
          />
          <Route
            path="/login"
            element={token ? <Navigate to="/dashboard" replace /> : <Login />}
          />
          <Route
            path="/register"
            element={token ? <Navigate to="/dashboard" replace /> : <Register />}
          />
          <Route
            path="/dashboard"
            element={<Dashboard />}
          />
          <Route
            path="/profile"
            element={
              <ProtectedRoute>
                <Profile />
              </ProtectedRoute>
            }
          />
          <Route
            path="/csv"
            element={
              <AdminRoute>
                <Csv />
              </AdminRoute>
            }
          />
          <Route
            path="/history"
            element={
              <AdminRoute>
                <History />
              </AdminRoute>
            }
          />
          <Route
            path="/correlations"
            element={
              <AdminRoute>
                <Correlations />
              </AdminRoute>
            }
          />
          <Route
            path="/models"
            element={
              <AdminRoute>
                <Models />
              </AdminRoute>
            }
          />
          <Route
            path="/analysis"
            element={
              <AdminRoute>
                <Analysis />
              </AdminRoute>
            }
          />
          <Route
            path="/statistics"
            element={
              <ProtectedRoute>
                <Statistics />
              </ProtectedRoute>
            }
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
      <Footer />
      <ToastContainer
        position="top-right"
        autoClose={4000}
        hideProgressBar={false}
        newestOnTop
        closeOnClick
        rtl={false}
        pauseOnFocusLoss
        draggable
        pauseOnHover
        theme={theme === 'dark' ? 'dark' : 'light'}
      />
    </div>
  );
}

export default App;
