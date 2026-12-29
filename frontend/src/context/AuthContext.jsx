import { createContext, useContext, useState, useEffect, useCallback } from 'react';
import api from '../api/axios';

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [token, setToken] = useState(null);
  const [loading, setLoading] = useState(true);

  // On mount, restore session from localStorage and listen for 401 invalidation
  useEffect(() => {
    const onUnauthorized = () => {
      setToken(null);
      setUser(null);
    };
    window.addEventListener('airq:unauthorized', onUnauthorized);

    const storedToken = localStorage.getItem('token');
    const storedUser = localStorage.getItem('user');
    let parsedUser = null;
    if (storedToken && storedUser) {
      try {
        parsedUser = JSON.parse(storedUser);
      } catch {
        localStorage.removeItem('user');
        localStorage.removeItem('token');
      }
    }
    if (storedToken && parsedUser) {
      setToken(storedToken);
      setUser(parsedUser);
      // Rola lub weryfikacja mogły się zmienić od ostatniego logowania, więc odświeżamy profil.
      api
        .get('/user/profile')
        .then((res) => {
          setUser((prev) => {
            const merged = { ...prev, ...res.data };
            localStorage.setItem('user', JSON.stringify(merged));
            return merged;
          });
        })
        .catch(() => {});
    }
    setLoading(false);
    return () => window.removeEventListener('airq:unauthorized', onUnauthorized);
  }, []);

  const login = useCallback(async (email, password) => {
    const response = await api.post('/auth/login', { email, password });

    const { access_token, user: userData } = response.data;
    localStorage.setItem('token', access_token);
    localStorage.setItem('user', JSON.stringify(userData));
    setToken(access_token);
    setUser(userData);
    return response.data;
  }, []);

  const register = useCallback(async (username, email, password) => {
    const response = await api.post('/auth/register', {
      username,
      email,
      password,
    });
    const { access_token, user: userData } = response.data || {};
    if (access_token && userData) {
      localStorage.setItem('token', access_token);
      localStorage.setItem('user', JSON.stringify(userData));
      setToken(access_token);
      setUser(userData);
    }
    return response.data;
  }, []);

  const logout = useCallback(() => {
    // Best-effort unieważnienie token_version na serwerze, potem czyszczenie lokalnej sesji.
    if (localStorage.getItem('token')) {
      api.post('/auth/logout').catch(() => {});
    }
    localStorage.removeItem('token');
    localStorage.removeItem('user');
    setToken(null);
    setUser(null);
  }, []);

  const setAccessToken = useCallback((nextToken) => {
    if (!nextToken) return;
    localStorage.setItem('token', nextToken);
    setToken(nextToken);
  }, []);

  const updateUser = useCallback((updatedUserData) => {
    setUser((prev) => {
      const merged = { ...prev, ...updatedUserData };
      localStorage.setItem('user', JSON.stringify(merged));
      return merged;
    });
  }, []);

  const value = {
    user,
    token,
    loading,
    login,
    register,
    logout,
    updateUser,
    setAccessToken,
  };

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
}

export default AuthContext;
