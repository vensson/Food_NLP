import React from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Utensils, MessageSquare, ShoppingCart, User as UserIcon, Shield, LogOut } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export const Navbar: React.FC = () => {
  const { user, cart, logout } = useAuth();
  const navigate = useNavigate();

  return (
    <header className="sticky top-0 z-50 bg-white/95 backdrop-blur-md border-b border-orange-100 shadow-sm">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <Link to="/" className="flex items-center gap-2.5">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-orange-600 to-amber-500 flex items-center justify-center text-white shadow-md shadow-orange-500/20">
            <Utensils className="w-5 h-5" />
          </div>
          <div>
            <span className="font-bold text-xl tracking-tight text-gray-900">
              Smart<span className="text-orange-600">Food</span> <span className="text-xs bg-orange-100 text-orange-700 px-1.5 py-0.5 rounded font-semibold ml-1">AI</span>
            </span>
          </div>
        </Link>

        <nav className="hidden md:flex items-center gap-8 text-sm font-medium text-gray-600">
          <Link to="/" className="hover:text-orange-600 transition-colors">Trang chủ</Link>
          <Link to="/menu" className="hover:text-orange-600 transition-colors">Thực đơn</Link>
          <Link to="/chat" className="flex items-center gap-1.5 text-orange-600 font-semibold bg-orange-50 px-3 py-1.5 rounded-full hover:bg-orange-100 transition-all">
            <MessageSquare className="w-4 h-4" /> AI Chatbot
          </Link>
          {user?.role === 'ADMIN' && (
            <Link to="/admin" className="flex items-center gap-1 text-purple-700 bg-purple-50 px-2.5 py-1 rounded-md font-semibold hover:bg-purple-100">
              <Shield className="w-4 h-4" /> Quản trị
            </Link>
          )}
        </nav>

        <div className="flex items-center gap-3">
          <Link to="/cart" className="relative p-2 rounded-xl text-gray-700 hover:bg-orange-50 transition-colors">
            <ShoppingCart className="w-5 h-5" />
            {cart.total_items > 0 && (
              <span className="absolute top-1 right-1 w-5 h-5 bg-orange-600 text-white text-xs font-bold rounded-full flex items-center justify-center">
                {cart.total_items}
              </span>
            )}
          </Link>

          {user ? (
            <div className="flex items-center gap-3">
              <Link to="/account" className="flex items-center gap-2 text-sm font-medium text-gray-700 hover:text-orange-600">
                <UserIcon className="w-4 h-4" />
                <span className="hidden sm:inline">{user.full_name}</span>
              </Link>
              <button onClick={() => { logout(); navigate('/'); }} className="p-2 text-gray-400 hover:text-red-600">
                <LogOut className="w-4 h-4" />
              </button>
            </div>
          ) : (
            <Link to="/account" className="text-sm font-semibold text-white bg-orange-600 hover:bg-orange-700 px-4 py-2 rounded-xl shadow-sm transition-colors">
              Đăng nhập
            </Link>
          )}
        </div>
      </div>
    </header>
  );
};

