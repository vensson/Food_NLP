import React, { createContext, useContext, useState, useEffect } from 'react';
import api from '../api/client';
import { CartState } from '../types';

interface AuthContextType {
  user: any;
  token: string | null;
  cart: CartState;
  login: (token: string, user: any) => void;
  logout: () => void;
  refreshCart: () => Promise<void>;
  addToCart: (foodId: number, quantity?: number) => Promise<void>;
  removeFromCart: (foodId: number) => Promise<void>;
}

const AuthContext = createContext<AuthContextType | null>(null);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [token, setToken] = useState<string | null>(localStorage.getItem('smartfood_token'));
  const [user, setUser] = useState<any>(() => {
    const saved = localStorage.getItem('smartfood_user');
    return saved ? JSON.parse(saved) : null;
  });
  const [cart, setCart] = useState<CartState>({ items: [], total_amount: 0, total_items: 0 });

  const refreshCart = async () => {
    try {
      const res = await api.get('/cart');
      setCart(res.data);
    } catch (err) {
      console.error(err);
    }
  };

  useEffect(() => {
    refreshCart();
  }, [token]);

  const login = (tok: string, u: any) => {
    localStorage.setItem('smartfood_token', tok);
    localStorage.setItem('smartfood_user', JSON.stringify(u));
    setToken(tok);
    setUser(u);
  };

  const logout = () => {
    localStorage.removeItem('smartfood_token');
    localStorage.removeItem('smartfood_user');
    setToken(null);
    setUser(null);
  };

  const addToCart = async (foodId: number, quantity: number = 1) => {
    const res = await api.post('/cart/items', { food_id: foodId, quantity });
    setCart(res.data);
  };

  const removeFromCart = async (foodId: number) => {
    const res = await api.delete(`/cart/items/${foodId}`);
    setCart(res.data);
  };

  return (
    <AuthContext.Provider value={{ user, token, cart, login, logout, refreshCart, addToCart, removeFromCart }}>
      {children}
    </AuthContext.Provider>
  );
};

export const useAuth = () => {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used within AuthProvider');
  return ctx;
};

