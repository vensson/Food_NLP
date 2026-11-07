import axios from 'axios';

const api = axios.create({
  baseURL: 'http://localhost:8000/api',
});

api.interceptors.request.use((config) => {
  const token = localStorage.getItem('smartfood_token');
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  let sessionKey = localStorage.getItem('smartfood_session_key');
  if (!sessionKey) {
    sessionKey = 'sess_' + Math.random().toString(36).substring(2, 12);
    localStorage.setItem('smartfood_session_key', sessionKey);
  }
  config.headers['X-Session-Key'] = sessionKey;
  return config;
});

export default api;

