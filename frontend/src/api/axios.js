import axios from 'axios';

const API_URL = import.meta.env.VITE_API_URL || '/api';

const api = axios.create({
  baseURL: API_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor – attach JWT token
api.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem('token');
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    // Pliki (FormData) wysyłamy jako multipart: przeglądarka sama dopisuje granicę.
    // Domyślny nagłówek JSON zepsułby to i serwer zgłosiłby "Field required".
    if (typeof FormData !== 'undefined' && config.data instanceof FormData) {
      config.headers.setContentType(undefined);
    }
    return config;
  },
  (error) => Promise.reject(error)
);

const PUBLIC_PATHS = new Set(['/', '/dashboard', '/login', '/register', '/verify-email']);

// Response interceptor – handle 401
api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response && error.response.status === 401) {
      localStorage.removeItem('token');
      localStorage.removeItem('user');
      window.dispatchEvent(new Event('airq:unauthorized'));
      const path = window.location.pathname;
      if (!PUBLIC_PATHS.has(path)) {
        window.location.href = '/login';
      }
    }
    return Promise.reject(error);
  }
);

export default api;
