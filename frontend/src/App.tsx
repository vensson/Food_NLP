import React from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { AuthProvider } from './context/AuthContext';
import { Navbar } from './components/Navbar';
import { HomePage } from './pages/customer/HomePage';
import { MenuPage } from './pages/customer/MenuPage';
import { FoodDetailPage } from './pages/customer/FoodDetailPage';
import { ChatPage } from './pages/customer/ChatPage';
import { CartPage } from './pages/customer/CartPage';
import { AccountPage } from './pages/customer/AccountPage';
import { AdminDashboard } from './pages/admin/AdminDashboard';

export const App: React.FC = () => {
  return (
    <AuthProvider>
      <BrowserRouter>
        <div className="min-h-screen flex flex-col bg-[#fafaf9]">
          <Navbar />
          <main className="flex-1">
            <Routes>
              <Route path="/" element={<HomePage />} />
              <Route path="/menu" element={<MenuPage />} />
              <Route path="/menu/:id" element={<FoodDetailPage />} />
              <Route path="/chat" element={<ChatPage />} />
              <Route path="/cart" element={<CartPage />} />
              <Route path="/account" element={<AccountPage />} />
              <Route path="/admin" element={<AdminDashboard />} />
            </Routes>
          </main>
          <footer className="bg-white border-t border-gray-100 py-6 text-center text-xs text-gray-400">
            SmartFood AI — Hệ thống Chatbot tư vấn ẩm thực thông minh ứng dụng NLP © 2026
          </footer>
        </div>
      </BrowserRouter>
    </AuthProvider>
  );
};

export default App;

